import os
import argparse
import numpy as np
import torch
import onnx
import onnxruntime as ort

from model import AgriShieldCNN, get_resnet18, get_mobilenet_v3

def export_model_to_onnx(model_type="custom", checkpoint_path=None, output_path=None):
    """
    Exports a trained PyTorch model checkpoint to ONNX format.
    Validates structural integrity and runs inference comparison to ensure export equivalence.
    """
    if checkpoint_path is None:
        checkpoint_path = f"models/{model_type}_best.pth"
    if output_path is None:
        output_path = f"models/{model_type}_best.onnx"
        
    print(f"Loading PyTorch checkpoint from: {checkpoint_path}")
    
    # 1. Instantiate the model architecture
    if model_type == "custom":
        model = AgriShieldCNN()
    elif model_type == "resnet18":
        model = get_resnet18(pretrained=False)
    elif model_type == "mobilenet":
        model = get_mobilenet_v3(pretrained=False)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    # Load state dict
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found. Please train the model first.")
        
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 2. Define dummy input matching model expectations (Batch, Channels, Height, Width)
    dummy_input = torch.randn(1, 3, 224, 224, requires_grad=False)
    
    print(f"Exporting model to ONNX format: {output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14, # Modern opset
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} # Support dynamic batch sizes
    )
    print("ONNX export completed successfully.")
    
    # 3. Verify ONNX file structural integrity
    print("Verifying ONNX model structure...")
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("Structure verification PASSED.")
    
    # 4. Compare outputs of PyTorch and ONNX Runtime (Numerical Equivalence Test)
    print("Comparing PyTorch and ONNX Runtime predictions...")
    
    # PyTorch inference
    with torch.no_grad():
        pytorch_out = model(dummy_input).numpy()
        
    # ONNX Runtime inference
    ort_session = ort.InferenceSession(output_path)
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_outs = ort_session.run(None, ort_inputs)
    onnx_out = ort_outs[0]
    
    # Calculate discrepancies
    max_diff = np.max(np.abs(pytorch_out - onnx_out))
    print(f"Maximum discrepancy between PyTorch and ONNX: {max_diff:.6f}")
    
    try:
        np.testing.assert_allclose(pytorch_out, onnx_out, rtol=1e-03, atol=1e-05)
        print("Numerical Equivalence Test PASSED.")
    except AssertionError as e:
        print(f"Warning: Discrepancy exceeded strict thresholds ({e}). Double check outputs.")
        
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgriShield-AI Model ONNX Export Tool")
    parser.add_argument("--model", type=str, default="custom", choices=["custom", "resnet18", "mobilenet"],
                        help="Model architecture type")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to PyTorch checkpoint .pth")
    parser.add_argument("--output", type=str, default=None, help="Output path for ONNX file")
    
    args = parser.parse_args()
    
    try:
        export_model_to_onnx(args.model, args.checkpoint, args.output)
    except Exception as e:
        print(f"Export Error: {e}")
