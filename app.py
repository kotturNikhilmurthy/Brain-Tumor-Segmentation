import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import timm
import base64
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from io import BytesIO
from pathlib import Path
import os

# ----------------------------------------------------------------------
# 1. Model Definition (HybridDenseSwin)
#    (Include all required classes: PyramidConv2d, AttentionGate,
#     BottleneckRefiner, AttDecoderBlock, HybridDenseSwin)
# ----------------------------------------------------------------------
class PyramidConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        num_scales = 4
        self.hidden_dim = out_channels // num_scales
        self.conv1 = nn.Conv2d(in_channels, self.hidden_dim, 3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, self.hidden_dim, 5, padding=2)
        self.conv3 = nn.Conv2d(in_channels, self.hidden_dim, 7, padding=3)
        self.conv4 = nn.Conv2d(in_channels, self.hidden_dim, 9, padding=4)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.fusion = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x):
        c1 = self.conv1(x)
        c2 = self.conv2(x)
        c3 = self.conv3(x)
        c4 = self.conv4(x)
        out = torch.cat([c1, c2, c3, c4], dim=1)
        out = self.fusion(out)
        return self.relu(self.bn(out))

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class BottleneckRefiner(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x) + x

class AttDecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels):
        super().__init__()
        self.att = AttentionGate(F_g=in_channels, F_l=skip_channels, F_int=out_channels//2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, skip):
        x = self.up(x)
        att_skip = self.att(x, skip)
        x = torch.cat([x, att_skip], dim=1)
        return self.conv(x)

class HybridDenseSwin(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        # DenseNet121 encoder
        densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        self.dn_enc0 = nn.Sequential(densenet.features.conv0, densenet.features.norm0, densenet.features.relu0)
        self.dn_pool0 = densenet.features.pool0
        self.dn_enc1 = densenet.features.denseblock1
        self.dn_trans1 = densenet.features.transition1
        self.dn_enc2 = densenet.features.denseblock2
        self.dn_trans2 = densenet.features.transition2
        self.dn_enc3 = densenet.features.denseblock3
        self.dn_trans3 = densenet.features.transition3
        self.dn_enc4 = densenet.features.denseblock4
        self.dn_norm5 = densenet.features.norm5

        # Swin Transformer encoder (tiny)
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, features_only=True)
        self.adapt_swin0 = nn.Conv2d(96, 128, 1)
        self.adapt_swin1 = nn.Conv2d(192, 256, 1)
        self.adapt_swin2 = nn.Conv2d(384, 512, 1)
        self.adapt_swin3 = nn.Conv2d(768, 1024, 1)

        # Bridge and refiner
        self.bridge = PyramidConv2d(1024 + 768, 512)
        self.refiner = BottleneckRefiner(dim=512)

        # Decoder
        self.up4 = AttDecoderBlock(512, 512, skip_channels=1024+512)
        self.up3 = AttDecoderBlock(512, 256, skip_channels=512+256)
        self.up2 = AttDecoderBlock(256, 128, skip_channels=256+128)
        self.up1 = AttDecoderBlock(128, 64, skip_channels=64)

        # Heads
        self.ds_head1 = nn.Conv2d(512, num_classes, kernel_size=1)
        self.ds_head2 = nn.Conv2d(256, num_classes, kernel_size=1)
        self.final_head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # DenseNet forward
        d0 = self.dn_enc0(x)
        d0_p = self.dn_pool0(d0)
        d1 = self.dn_enc1(d0_p)
        d1_t = self.dn_trans1(d1)
        d2 = self.dn_enc2(d1_t)
        d2_t = self.dn_trans2(d2)
        d3 = self.dn_enc3(d2_t)
        d3_t = self.dn_trans3(d3)
        d4 = self.dn_enc4(d3_t)
        d4 = self.dn_norm5(d4)

        # Swin forward
        swin_feats = self.swin(x)
        s0 = swin_feats[0].permute(0,3,1,2)
        s1 = swin_feats[1].permute(0,3,1,2)
        s2 = swin_feats[2].permute(0,3,1,2)
        s3_raw = swin_feats[3].permute(0,3,1,2)

        # Adapt channels
        s0 = self.adapt_swin0(s0)
        s1 = self.adapt_swin1(s1)
        s2 = self.adapt_swin2(s2)
        s3 = self.adapt_swin3(s3_raw)

        # Bridge and refine
        bottleneck = torch.cat([d4, s3_raw], dim=1)
        bridge_out = self.bridge(bottleneck)
        refined = self.refiner(bridge_out)

        # Decoder
        skip4 = torch.cat([d3, s2], dim=1)
        x = self.up4(refined, skip4)
        skip3 = torch.cat([d2, s1], dim=1)
        x = self.up3(x, skip3)
        skip2 = torch.cat([d1, s0], dim=1)
        x = self.up2(x, skip2)
        x = self.up1(x, d0)

        # Final upsampling
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        final = self.final_head(x)

        if self.training:
            return final, None, None
        else:
            return final

# ----------------------------------------------------------------------
# 2. Helper functions for preprocessing and inference
# ----------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None


class SegmentRequest(BaseModel):
    image: str


class SegmentResponse(BaseModel):
    mask: str
    overlay: str
    confidence: float
    tumorArea: float

def get_val_transform(img_size=224):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def load_model(model_path="best_model.pth"):
    global model
    model = HybridDenseSwin(num_classes=1).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    print(f"Model loaded from {model_path}")

def overlay_mask(image, mask):
    # image: numpy (H,W,3) in 0-255, mask: binary (H,W) 0/1
    overlay = image.copy()
    overlay[mask == 1] = [255, 0, 0]   # red overlay
    blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
    return blended


def encode_png_base64(image: np.ndarray) -> str:
    success, encoded = cv2.imencode('.png', image)
    if not success:
        raise ValueError('Failed to encode image as PNG')
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('utf-8')}"


def decode_base64_image(image_base64: str) -> np.ndarray:
    payload = image_base64.split(',', 1)[1] if ',' in image_base64 else image_base64
    try:
        raw = base64.b64decode(payload)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('Invalid image payload')
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as exc:
        raise ValueError('Invalid base64 image payload') from exc


def infer_mask_data(image: np.ndarray):
    if model is None:
        load_model()

    h, w = image.shape[:2]
    transform = get_val_transform(224)
    transformed = transform(image=image)
    input_tensor = transformed['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy()

    mask = (prob > 0.5).astype(np.uint8)
    mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    tumor_area = float(mask_resized.mean())
    confidence = float(prob[prob > 0.5].mean()) if np.any(prob > 0.5) else 0.0

    # Post-processing noise reduction: if the area is less than 0.2%, zero it out.
    if tumor_area < 0.002:
        mask_resized = np.zeros_like(mask_resized)
        tumor_area = 0.0
        confidence = 0.0

    mask_img = (mask_resized * 255).astype(np.uint8)
    overlay_img = overlay_mask(image, mask_resized)

    return mask_img, overlay_img, confidence, tumor_area

def predict(image):
    mask_img, overlay_img, _, _ = infer_mask_data(image)
    return mask_img, overlay_img

# ----------------------------------------------------------------------
# 3. Gradio UI with three sections
# ----------------------------------------------------------------------
# Custom CSS and JS for 3D background and smooth scrolling
custom_css = """
body {
    margin: 0;
    overflow-x: hidden;
    font-family: 'Inter', 'Poppins', sans-serif;
    background: linear-gradient(135deg, #0b2b3b 0%, #1a4c6e 100%);
    color: white;
}
#bg-canvas {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    z-index: -1;
    opacity: 0.3;
    pointer-events: none;
}
.glass-card {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(12px);
    border-radius: 24px;
    padding: 1.5rem;
    margin: 1rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    border: 1px solid rgba(255,255,255,0.2);
}
.section {
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 2rem;
    scroll-margin-top: 0;
}
h1 {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #fff, #64b5f6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 1rem;
}
button {
    background: linear-gradient(135deg, #00b4d8, #0077b6);
    border: none;
    padding: 0.75rem 2rem;
    border-radius: 40px;
    font-weight: bold;
    cursor: pointer;
    transition: transform 0.2s;
}
button:hover {
    transform: scale(1.05);
}
"""

# JavaScript for smooth scrolling and Three.js background
js_code = """
document.addEventListener('DOMContentLoaded', function() {
    // Smooth scroll for the button
    const btn = document.getElementById('scroll-btn');
    if (btn) {
        btn.addEventListener('click', function(e) {
            const target = document.getElementById('analysis-section');
            if (target) {
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    }
});

// Three.js background
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
camera.position.set(5, 5, 10);
camera.lookAt(0, 0, 0);

const renderer = new THREE.WebGLRenderer({ alpha: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 0);
document.body.appendChild(renderer.domElement);
renderer.domElement.id = 'bg-canvas';
renderer.domElement.style.position = 'fixed';
renderer.domElement.style.top = '0';
renderer.domElement.style.left = '0';
renderer.domElement.style.zIndex = '-1';
renderer.domElement.style.pointerEvents = 'none';

// Create a neural network graph: nodes and lines
const nodeGeometry = new THREE.SphereGeometry(0.1, 8, 8);
const nodeMaterial = new THREE.MeshStandardMaterial({ color: 0x00b4d8, emissive: 0x004466 });
const nodes = [];
const positions = [
    [-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, -1],
    [-1, 1, 1], [1, 1, 1], [1, -1, 1], [-1, -1, 1],
    [0, 2, 0], [0, -2, 0], [2, 0, 0], [-2, 0, 0]
];
for (let i = 0; i < positions.length; i++) {
    const pos = positions[i];
    const node = new THREE.Mesh(nodeGeometry, nodeMaterial);
    node.position.set(pos[0], pos[1], pos[2]);
    scene.add(node);
    nodes.push(node);
}

// Lines between random pairs
const lineMaterial = new THREE.LineBasicMaterial({ color: 0x88aaff });
for (let i = 0; i < nodes.length; i++) {
    for (let j = i+1; j < nodes.length; j++) {
        if (Math.random() < 0.3) { // probability of connection
            const points = [nodes[i].position.clone(), nodes[j].position.clone()];
            const geometry = new THREE.BufferGeometry().setFromPoints(points);
            const line = new THREE.Line(geometry, lineMaterial);
            scene.add(line);
        }
    }
}

// Add lights
const ambientLight = new THREE.AmbientLight(0x404040);
scene.add(ambientLight);
const dirLight = new THREE.DirectionalLight(0xffffff, 0.5);
dirLight.position.set(1, 2, 1);
scene.add(dirLight);
const backLight = new THREE.PointLight(0x2266aa, 0.3);
backLight.position.set(-2, 1, -3);
scene.add(backLight);

// Animation
function animate() {
    requestAnimationFrame(animate);
    scene.rotation.y += 0.002;
    scene.rotation.x += 0.001;
    renderer.render(scene, camera);
}
animate();

window.addEventListener('resize', onWindowResize, false);
function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}
"""

def create_ui():
    # Load model at startup
    load_model("best_model.pth")

    with gr.Blocks(css=custom_css, title="BrainTumorSeg AI") as demo:
        # Inject JS
        gr.HTML(f"<script src='https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js'></script>")
        gr.HTML(f"<script>{js_code}</script>")

        # Section 1: Landing
        with gr.Row(elem_classes="section"):
            with gr.Column(scale=1, elem_classes="glass-card"):
                gr.HTML("<h1 style='text-align: center;'>🧠 BrainTumorSeg AI</h1>")
                gr.HTML("<p style='text-align: center; font-size: 1.2rem;'>AI‑powered brain tumor segmentation using hybrid CNN‑Transformer architecture</p>")
                gr.HTML("<div style='display: flex; justify-content: center; margin-top: 2rem;'>")
                btn_scroll = gr.Button("Start Analysis →", elem_id="scroll-btn")
                gr.HTML("</div>")
                gr.HTML("<p style='text-align: center; margin-top: 3rem; font-size: 0.8rem;'>v1.0 Research Preview</p>")

        # Section 2: Analysis
        with gr.Row(elem_classes="section", elem_id="analysis-section"):
            with gr.Column(scale=1, elem_classes="glass-card"):
                gr.HTML("<h2 style='text-align: center;'>Image Analysis</h2>")
                gr.HTML("<p style='text-align: center;'>Upload a T1/T2 weighted MRI scan for AI‑powered tumor segmentation.</p>")
                with gr.Row():
                    input_img = gr.Image(type="numpy", label="Upload MRI Scan", interactive=True)
                with gr.Row():
                    with gr.Column():
                        output_original = gr.Image(label="Original", type="numpy")
                    with gr.Column():
                        output_mask = gr.Image(label="Predicted Mask", type="numpy")
                    with gr.Column():
                        output_overlay = gr.Image(label="Overlay", type="numpy")
                with gr.Row():
                    dice_text = gr.HTML("<div style='text-align: center; font-size: 1.2rem;'>Dice Score: --</div>")
                    iou_text = gr.HTML("<div style='text-align: center; font-size: 1.2rem;'>IoU: --</div>")
                # Define prediction function that updates outputs
                def inference(image):
                    if image is None:
                        return None, None, None, "Dice Score: --", "IoU: --"
                    mask, overlay = predict(image)
                    # Dummy dice/IoU for demonstration (actual dice would require GT)
                    # Since we don't have GT, we cannot compute real dice. So we'll show placeholder.
                    # In a real deployment, you might have a test set with GT to compute metrics, but here we only show the prediction.
                    dice_val = "Dice Score: N/A (no ground truth)"
                    iou_val = "IoU: N/A"
                    return image, mask, overlay, dice_val, iou_val
                input_img.change(fn=inference, inputs=input_img, outputs=[output_original, output_mask, output_overlay, dice_text, iou_text])

        # Section 3: Performance
        with gr.Row(elem_classes="section"):
            with gr.Column(scale=1, elem_classes="glass-card"):
                gr.HTML("<h2 style='text-align: center;'>Performance</h2>")
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<div class='metric-card'><h3>Best Validation Dice</h3><p>89.2%</p></div>")
                    with gr.Column():
                        gr.HTML("<div class='metric-card'><h3>Test Dice</h3><p>84.1%</p></div>")
                    with gr.Column():
                        gr.HTML("<div class='metric-card'><h3>Test IoU</h3><p>76.3%</p></div>")
                gr.HTML("<h3 style='margin-top: 2rem;'>Training Curves</h3>")
                # Assuming we have saved plots in results/ folder
                loss_plot = gr.Image("results/loss_curve.png", label="Training Loss")
                metrics_plot = gr.Image("results/metrics_curve.png", label="Validation Metrics")
                gr.HTML("<h3 style='margin-top: 2rem;'>Explainable AI</h3>")
                gr.HTML("<p>Our model uses attention‑gated skip connections that highlight relevant regions during decoding, improving boundary delineation and interpretability.</p>")
                gr.HTML("<h3>Dataset & Architecture</h3>")
                gr.HTML("<p>Model: HybridDenseSwin (DenseNet121 + Swin Transformer)<br>Dataset: BRISC 2025 brain tumor segmentation</p>")

        # Footer
        gr.HTML("""
        <footer style="text-align: center; padding: 2rem; background: rgba(0,0,0,0.3); margin-top: 2rem;">
            <p>© 2026 BrainTumorSeg AI · All rights reserved</p>
        </footer>
        """)
    return demo


api = FastAPI(title='BrainTumorSeg AI API', version='1.0.0')
api.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@api.get('/api/health')
def health() -> dict:
    return {'status': 'ok'}


@api.post('/api/segment', response_model=SegmentResponse)
def segment(req: SegmentRequest) -> SegmentResponse:
    try:
        image = decode_base64_image(req.image)
        mask_img, overlay_img, confidence, tumor_area = infer_mask_data(image)
        return SegmentResponse(
            mask=encode_png_base64(mask_img),
            overlay=encode_png_base64(overlay_img),
            confidence=confidence,
            tumorArea=tumor_area,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Segmentation failed: {exc}') from exc

demo = create_ui()
app = gr.mount_gradio_app(api, demo, path='/gradio')

import os
from fastapi.staticfiles import StaticFiles
if os.path.exists("dist"):
    app.mount("/", StaticFiles(directory="dist", html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=8000)