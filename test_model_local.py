from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

import app as backend_app

WEIGHTS_PATH = "best_model.pth"
SAVE_DIR = "test_outputs"
PRESENCE_THRESHOLD = 0.002  # 0.2%
TUMOR_CLASSES = ["glioma", "meningioma", "pituitary"]
NO_TUMOR_CLASS = "no_tumor"

# Classification cache
CLASS_DATA_DIR: Path | None = None
CLASS_PROTOTYPES: dict[str, np.ndarray] | None = None
CLASSIFIER_BACKBONE: nn.Module | None = None
CLASSIFIER_TRANSFORM = None
MODEL_LOADED = False


def load_rgb_image(image_path: Path) -> np.ndarray:
    return np.array(Image.open(image_path).convert("RGB"))


def create_highlighted_overlay(original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    highlighted = original.copy()
    mask_bin = (mask > 0).astype(np.uint8)

    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        cv2.putText(
            highlighted,
            "No Tumor Region Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return highlighted

    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(highlighted, [largest], -1, (255, 0, 0), 2)
    x, y, w, h = cv2.boundingRect(largest)
    cv2.rectangle(highlighted, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(
        highlighted,
        "Tumor Region",
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return highlighted


def save_outputs(
    save_dir: Path,
    original: np.ndarray,
    mask: np.ndarray,
    overlay: np.ndarray,
    highlighted: np.ndarray,
) -> tuple[Path, Path, Path, Path]:
    save_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    orig_path = save_dir / f"original_{stamp}.png"
    mask_path = save_dir / f"mask_{stamp}.png"
    overlay_path = save_dir / f"overlay_{stamp}.png"
    highlighted_path = save_dir / f"highlighted_{stamp}.png"

    cv2.imwrite(str(orig_path), cv2.cvtColor(original, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(highlighted_path), cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))

    return orig_path, mask_path, overlay_path, highlighted_path


def show_preview(original: np.ndarray, mask: np.ndarray, overlay: np.ndarray, highlighted: np.ndarray) -> None:
    plt.figure(figsize=(17, 4))

    plt.subplot(1, 4, 1)
    plt.title("Original")
    plt.imshow(original)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Predicted Mask")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Overlay")
    plt.imshow(overlay)
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Tumor Highlight")
    plt.imshow(highlighted)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _has_expected_class_dirs(root: Path) -> bool:
    required = set(TUMOR_CLASSES + [NO_TUMOR_CLASS])
    existing = {p.name for p in root.iterdir() if p.is_dir()} if root.exists() else set()
    return required.issubset(existing)


def _load_classifier_backbone() -> tuple[nn.Module, object]:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    backbone = nn.Sequential(*list(model.children())[:-1])
    backbone.eval()
    transform = weights.transforms()
    return backbone, transform


def ensure_segmentation_model_loaded() -> None:
    global MODEL_LOADED
    if MODEL_LOADED:
        return
    print(f"Loading model from: {WEIGHTS_PATH}")
    backend_app.load_model(WEIGHTS_PATH)
    MODEL_LOADED = True


def _embed_image(image_path: Path) -> np.ndarray:
    global CLASSIFIER_BACKBONE, CLASSIFIER_TRANSFORM

    if CLASSIFIER_BACKBONE is None or CLASSIFIER_TRANSFORM is None:
        CLASSIFIER_BACKBONE, CLASSIFIER_TRANSFORM = _load_classifier_backbone()

    pil = Image.open(image_path).convert("RGB")
    x = CLASSIFIER_TRANSFORM(pil).unsqueeze(0)
    with torch.no_grad():
        vec = CLASSIFIER_BACKBONE(x).squeeze().cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(vec) + 1e-8
    return vec / norm


def build_class_prototypes(class_data_dir: Path, max_images_per_class: int = 150) -> dict[str, np.ndarray]:
    prototypes: dict[str, np.ndarray] = {}

    for class_name in TUMOR_CLASSES:
        class_dir = class_data_dir / class_name
        if not class_dir.exists() or not class_dir.is_dir():
            continue

        image_paths = [p for p in class_dir.rglob("*") if p.is_file() and _is_image_file(p)]
        image_paths = image_paths[:max_images_per_class]
        if not image_paths:
            continue

        embeds = []
        for path in image_paths:
            try:
                embeds.append(_embed_image(path))
            except Exception:
                continue

        if not embeds:
            continue

        proto = np.mean(np.stack(embeds, axis=0), axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-8)
        prototypes[class_name] = proto

    if len(prototypes) != len(TUMOR_CLASSES):
        missing = sorted(set(TUMOR_CLASSES) - set(prototypes.keys()))
        raise RuntimeError(
            "Could not build all tumor class prototypes. Missing classes: " + ", ".join(missing)
        )

    return prototypes


def classify_tumor_type(image_path: Path, tumor_present: bool) -> str:
    global CLASS_PROTOTYPES, CLASS_DATA_DIR

    if not tumor_present:
        return NO_TUMOR_CLASS

    if CLASS_DATA_DIR is None or CLASS_PROTOTYPES is None:
        return "tumor_present (class folder not set)"

    query = _embed_image(image_path)
    best_class = None
    best_score = -1.0
    for cls_name, proto in CLASS_PROTOTYPES.items():
        score = float(np.dot(query, proto))
        if score > best_score:
            best_score = score
            best_class = cls_name

    return best_class if best_class is not None else "tumor_present (type unavailable)"


def run_inference(image_path: Path) -> dict:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    print(f"Selected image: {image_path}")
    ensure_segmentation_model_loaded()

    image_rgb = load_rgb_image(image_path)
    mask, overlay, confidence, tumor_area = backend_app.infer_mask_data(image_rgb)
    highlighted = create_highlighted_overlay(image_rgb, mask)

    tumor_present = tumor_area >= PRESENCE_THRESHOLD
    tumor_type = classify_tumor_type(image_path, tumor_present)

    # Keep label space strict for downstream usage.
    if not tumor_present:
        tumor_type = NO_TUMOR_CLASS
    elif tumor_type not in TUMOR_CLASSES:
        tumor_type = "unclassified_tumor"

    verdict = "YES" if tumor_present else "NO"

    out_dir = Path(SAVE_DIR)
    orig_path, mask_path, overlay_path, highlighted_path = save_outputs(
        out_dir, image_rgb, mask, overlay, highlighted
    )

    print("Inference complete.")
    print(f"Tumor detected: {verdict}")
    print(f"Tumor type: {tumor_type}")
    print(f"Tumor area: {tumor_area * 100:.2f}%")
    print(f"Model confidence: {confidence * 100:.2f}%")
    print(f"Saved original: {orig_path}")
    print(f"Saved mask:     {mask_path}")
    print(f"Saved overlay:  {overlay_path}")
    print(f"Saved highlight:{highlighted_path}")

    show_preview(image_rgb, mask, overlay, highlighted)

    return {
        "verdict": verdict,
        "tumor_type": tumor_type,
        "tumor_area": tumor_area,
        "confidence": confidence,
        "orig_path": orig_path,
        "mask_path": mask_path,
        "overlay_path": overlay_path,
        "highlighted_path": highlighted_path,
    }


def launch_upload_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.title("Local Tumor Segmentation Tester")
    root.geometry("620x320")

    title = tk.Label(root, text="Brain Tumor Local Tester", font=("Segoe UI", 16, "bold"))
    title.pack(pady=(16, 8))

    hint = tk.Label(
        root,
        text="1) (Optional) Set class data folder containing glioma/meningioma/pituitary/no_tumor\n"
             "2) Upload MRI image from explorer and run model",
        font=("Segoe UI", 10),
        justify="center",
    )
    hint.pack(pady=6)

    class_dir_var = tk.StringVar(value="Class data folder: not set")
    class_dir_label = tk.Label(root, textvariable=class_dir_var, font=("Segoe UI", 9), wraplength=580, justify="left")
    class_dir_label.pack(pady=(8, 8))

    status_var = tk.StringVar(value="Status: waiting for setup")
    status_label = tk.Label(root, textvariable=status_var, font=("Segoe UI", 10))
    status_label.pack(pady=(4, 8))

    def on_set_class_folder() -> None:
        nonlocal class_dir_var
        global CLASS_DATA_DIR, CLASS_PROTOTYPES

        selected = filedialog.askdirectory(title="Select dataset root folder")
        if not selected:
            return

        root_dir = Path(selected)
        if not _has_expected_class_dirs(root_dir):
            messagebox.showerror(
                "Invalid Folder",
                "Selected folder must contain subfolders:\n"
                "glioma, meningioma, pituitary, no_tumor",
            )
            return

        status_var.set("Status: building class prototypes...")
        root.update_idletasks()

        try:
            CLASS_PROTOTYPES = build_class_prototypes(root_dir)
            CLASS_DATA_DIR = root_dir
            class_dir_var.set(f"Class data folder: {root_dir}")
            status_var.set("Status: class prototypes ready")
        except Exception as exc:
            CLASS_PROTOTYPES = None
            CLASS_DATA_DIR = None
            status_var.set("Status: failed to build class prototypes")
            messagebox.showerror("Prototype Build Failed", str(exc))

    def on_upload() -> None:
        image_file = filedialog.askopenfilename(
            title="Select MRI image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not image_file:
            status_var.set("Status: no image selected")
            return

        status_var.set(f"Status: selected {Path(image_file).name}, running model...")
        root.update_idletasks()

        try:
            result = run_inference(Path(image_file))
            status_var.set(
                f"Status: done | Tumor: {result['verdict']} | Type: {result['tumor_type']} | "
                f"Area: {result['tumor_area'] * 100:.2f}%"
            )
            messagebox.showinfo(
                "Inference Complete",
                f"Selected file:\n{image_file}\n\n"
                f"Tumor detected: {result['verdict']}\n"
                f"Tumor type: {result['tumor_type']}\n"
                f"Tumor area: {result['tumor_area'] * 100:.2f}%\n"
                f"Model confidence: {result['confidence'] * 100:.2f}%\n\n"
                f"Saved mask:\n{result['mask_path']}\n"
                f"Saved highlight:\n{result['highlighted_path']}",
            )
        except Exception as exc:
            status_var.set("Status: failed")
            messagebox.showerror("Inference Failed", str(exc))

    set_folder_btn = tk.Button(
        root,
        text="Set Class Data Folder",
        font=("Segoe UI", 11, "bold"),
        padx=14,
        pady=6,
        command=on_set_class_folder,
    )
    set_folder_btn.pack(pady=6)

    upload_btn = tk.Button(
        root,
        text="Upload MRI Image",
        font=("Segoe UI", 12, "bold"),
        padx=18,
        pady=8,
        command=on_upload,
    )
    upload_btn.pack(pady=8)

    root.mainloop()


def main() -> None:
    launch_upload_gui()


if __name__ == "__main__":
    main()
