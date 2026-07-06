import os
import sys
import io
import time
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse

# Ensure root directory is in system path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import AgriShieldCNN
from src.explain import GradCAM, overlay_heatmap, get_target_layer

app = FastAPI(
    title="AgriShield-AI API",
    description="Production serving layer for crop disease detection and explainable plant pathology.",
    version="1.0.0"
)

# Constants
MODEL_PATH = "models/custom_best.pth"
CLASSES = ["Early_Blight", "Healthy", "Late_Blight"]

# Load model globally on startup
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"Warning: Model checkpoint {MODEL_PATH} not found. API endpoints will fail until a model is trained.")
        return
        
    try:
        model = AgriShieldCNN(num_classes=len(CLASSES))
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print("AgriShield-AI Model successfully loaded into FastAPI memory.")
    except Exception as e:
        print(f"Error loading model during startup: {e}")

def preprocess_image(image_bytes):
    """
    Decodes uploaded image bytes and applies standard validation transformations.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode uploaded image.")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Preprocess
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    augmented = transform(image=img_rgb)
    input_tensor = augmented['image'].unsqueeze(0).to(device)
    return img_rgb, input_tensor

@app.get("/")
def read_root():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "classes": CLASSES
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model checkpoint not found. Please train custom model first.")
        
    try:
        contents = await file.read()
        _, input_tensor = preprocess_image(contents)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, class_idx = torch.max(probabilities, 1)
            
        latency = (time.time() - start_time) * 1000 # ms
        
        return {
            "class": CLASSES[class_idx.item()],
            "confidence": float(confidence.item()),
            "latency_ms": round(latency, 2),
            "class_probabilities": {CLASSES[i]: float(probabilities[0][i].item()) for i in range(len(CLASSES))}
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference failed: {str(e)}")

@app.post("/explain")
async def explain(file: UploadFile = File(...), alpha: float = 0.5):
    if model is None:
        raise HTTPException(status_code=503, detail="Model checkpoint not found. Please train custom model first.")
        
    try:
        contents = await file.read()
        original_rgb, input_tensor = preprocess_image(contents)
        
        # Enable gradients for Grad-CAM
        input_tensor.requires_grad = True
        
        # Instantiate Grad-CAM engine
        target_layer = get_target_layer(model, "custom")
        cam = GradCAM(model, target_layer)
        
        # Generate raw activation map
        heatmap, pred_class = cam.generate_heatmap(input_tensor)
        cam.release()
        
        # Overlay heatmap on original image
        overlaid_img = overlay_heatmap(original_rgb, heatmap, alpha=alpha)
        
        # Convert overlaid image back to BGR for encoding
        overlaid_bgr = cv2.cvtColor(overlaid_img, cv2.COLOR_RGB2BGR)
        
        # Encode as JPEG
        _, img_encoded = cv2.imencode('.jpg', overlaid_bgr)
        return StreamingResponse(io.BytesIO(img_encoded.tobytes()), media_type="image/jpeg")
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Explainability generation failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
