import os
import sys
import numpy as np
import torch
import cv2

from model import AgriShieldCNN
from dataset import PlantLeafDataset, get_train_transforms, get_val_transforms, prepare_dataset
from explain import GradCAM, get_target_layer
import onnxruntime as ort

def run_tests():
    print("====================================================")
    # 1. Dataset verification
    print("Test 1: Dataset Pipeline and Synthetic Generation...")
    prepare_dataset("data", num_train=10, num_val=5)
    
    train_dataset = PlantLeafDataset("data/train", transform=get_train_transforms())
    assert len(train_dataset) >= 30, f"Expected at least 30 training samples, got {len(train_dataset)}"
    
    img, lbl = train_dataset[0]
    assert img.shape == (3, 224, 224), f"Expected image shape (3, 224, 224), got {img.shape}"
    assert isinstance(lbl, int), "Expected label to be an integer"
    print("[PASSED] Test 1.")
    
    # 2. PyTorch Model Verification
    print("\nTest 2: PyTorch Model Dimensions...")
    model = AgriShieldCNN(num_classes=3)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    assert output.shape == (2, 3), f"Expected output shape (2, 3), got {output.shape}"
    print("[PASSED] Test 2.")
    
    # 3. ONNX Model Verification
    print("\nTest 3: ONNX Inference Engine...")
    onnx_path = "models/custom_best.onnx"
    assert os.path.exists(onnx_path), "Expected custom_best.onnx to exist. Run export.py first."
    
    ort_session = ort.InferenceSession(onnx_path)
    input_name = ort_session.get_inputs()[0].name
    output_name = ort_session.get_outputs()[0].name
    
    dummy_input_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
    ort_outs = ort_session.run([output_name], {input_name: dummy_input_np})
    assert ort_outs[0].shape == (1, 3), f"Expected ONNX output shape (1, 3), got {ort_outs[0].shape}"
    print("[PASSED] Test 3.")
    
    # 4. Grad-CAM Verification
    print("\nTest 4: Explainable AI Hooks...")
    target_layer = get_target_layer(model, "custom")
    cam = GradCAM(model, target_layer)
    
    input_tensor = torch.randn(1, 3, 224, 224, requires_grad=True)
    heatmap, pred_class = cam.generate_heatmap(input_tensor, class_idx=0)
    cam.release()
    
    assert heatmap.shape == (28, 28), f"Expected heatmap dimensions 28x28, got {heatmap.shape}"
    assert np.max(heatmap) <= 1.0 and np.min(heatmap) >= 0.0, "Expected normalized heatmap"
    print("[PASSED] Test 4.")
    
    print("====================================================")
    print("SUCCESS: ALL TESTS PASSED! THE PIPELINE IS ROBUST.")
    print("====================================================")

if __name__ == "__main__":
    run_tests()
