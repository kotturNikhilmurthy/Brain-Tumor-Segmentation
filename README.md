# 🧠 BrainTumorSeg AI

AI-powered brain tumor segmentation using a hybrid CNN-Transformer architecture (**HybridDenseSwin**). This application provides a professional medical interface for analyzing MRI scans and visualizing segmentation results with high precision.

## Features

- **Hybrid Architecture**: Combines DenseNet121 for local feature extraction with Swin Transformer for global context modeling.
- **Attention-Gated Skip Connections**: Enhances segmentation accuracy by focusing on relevant tumor regions.
- **Analysis Tab**:
  - Drag-and-drop MRI scan upload.
  - Three-column visualization: Original Scan, Binary Mask, and Tumor Overlay.
  - Real-time metrics: Dice Similarity Coefficient and IoU Score.
- **Performance Tab**:
  - Detailed model performance metrics.
  - Explainable AI (XAI) insights into attention mechanisms.
  - Dataset and training configuration details.
- **Modern UI**: Glass-morphism design with a subtle 3D rotating neural network background (Three.js).

## Setup & Local Testing

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the App**:
   ```bash
   python app.py
   ```

3. **Model Weights**:
   Ensure `best_model.pth` is in the root directory. If not present, the app will run with initialized weights (for demo purposes).

## Deployment

This app is ready for **Hugging Face Spaces**. Simply upload all files and the space will build automatically using the Gradio SDK.

---
*Developed for Clinical Decision Support Research. © 2026 BrainTumorSeg AI.*
