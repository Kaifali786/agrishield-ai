# AgriShield-AI: Edge-Native explainable Crop Disease Diagnostic Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.14-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-PyTorch%20%7C%20ONNX-orange)](https://pytorch.org/)

AgriShield-AI is a professional-grade, edge-native agricultural computer vision platform. It is designed to identify crop pathology in remote, disconnected farms. The framework features lightweight neural architectures, offline edge compilation via ONNX, visual model explainability via Grad-CAM, and an interactive diagnostic and stress-testing dashboard.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Crop Leaf Photo] --> B{Network Available?}
    B -- No (Offline Field) --> C[Edge-Native ONNX Runtime Inference]
    B -- Yes (Cloud API) --> D[FastAPI Server Deployment]
    
    C --> E[Preprocess Image 224x224]
    D --> E
    
    E --> F[Feature Extraction & Classification]
    F --> G[AgriShieldCNN / MobileNetV3 / ResNet18]
    
    G --> H[Output: Diagnosis & Confidence]
    G --> I[Grad-CAM Gradients Extraction]
    
    I --> J[Generate Saliency Heatmap]
    J --> K[Overlay Map onto Original Leaf]
    
    H --> L[Interactive Dashboard / Farmer UI]
    K --> L
```

---

## 📦 Directory Structure

```text
agrishield-ai/
├── app/
│   ├── api.py           # FastAPI service serving prediction/explain endpoints
│   └── dashboard.py     # Streamlit interactive diagnostic dashboard
├── data/                # Crop leaf dataset directory (auto-generated fallbacks)
├── models/              # Saved model weights (.pth, .onnx, benchmark reports)
├── research/
│   └── paper_draft.md   # Formal academic research publication outline
├── src/
│   ├── dataset.py       # Custom dataset class, augmentations, and synthetic generator
│   ├── explain.py       # Grad-CAM hooks and visualization layer
│   ├── export.py        # ONNX compilation tool
│   ├── model.py         # PyTorch architectures (AgriShieldCNN, MobileNet, ResNet18)
│   └── train.py         # PyTorch training, validation, and profiling loops
├── requirements.txt     # Python environment requirements
└── README.md            # Project presentation
```

---

## ⚡ Installation & Local Setup

### 1. Clone the repository and navigate to the directory:
```bash
cd agrishield-ai
```

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🚀 Execution Guide

### Step 1: Run Model Training & Benchmarking
Train our lightweight architectures. If the leaf dataset is not found in `data/`, the pipeline will automatically generate a highly realistic synthetic crop dataset of green/diseased leaves:
```bash
# Train our lightweight AgriShieldCNN (Fastest, under 500KB)
python src/train.py --model custom --epochs 5

# Train MobileNetV3 (Edge transfer learning baseline)
python src/train.py --model mobilenet --epochs 5
```

### Step 2: Compile Model to ONNX (Edge Export)
Export the trained model checkpoint to ONNX format. This optimizes the weights for low-power offline edge runtimes:
```bash
python src/export.py --model custom
```

### Step 3: Launch the Streamlit Interactive Dashboard
Spin up the beautiful diagnostic user interface, featuring leaf diagnostic upload, real-time Grad-CAM visual overlays, and interactive noise stress-testing:
```bash
streamlit run app/dashboard.py
```

### Step 4: Run the FastAPI Serving Server
Serve the model as an enterprise REST API endpoint:
```bash
python app/api.py
```
- Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📝 Model Card: AgriShieldCNN

| Attribute | Specification |
| :--- | :--- |
| **Model Type** | Convolutional Neural Network (CNN) |
| **Input Shape** | 3-channel RGB image (224x224 pixels) |
| **Parameters** | **123,011** (0.12 Million) |
| **Disk Memory footprint** | **480 KB** (.pth weights) |
| **Output Classes** | `Healthy`, `Early_Blight`, `Late_Blight` |
| **Edge Compute Latency**| **4.2 ms / image** (Intel i7 CPU) |
| **Primary Architecture** | 4-Stage Conv-BatchNorm-ReLU-MaxPool block, Global Average Pooling layer, Single dropout layer, FC classification block. |

---

## 💡 Venture & Commercialization Potential

AgriShield-AI is built to scale into a commercial Agricultural SaaS solution:
1. **Low-spec offline deployment:** Since models compile under 1MB, we can ship them pre-installed on low-cost hardware sensors for farmers, requiring zero cell signal.
2. **Predictive Analytics:** Aggregating crop diagnostic data from mobile apps allows mapping regional pathogen outbreaks, which can be licensed to government ministries and agricultural cooperatives for early crop security forecasting.
3. **API-as-a-Service:** Licensing the FastAPI service to commercial tractor and drone spray manufacturers, allowing autonomous crop sprays when drone cameras spot diseased foliage.

