import cv2
import numpy as np
import torch
import torch.nn as nn

class GradCAM:
    """
    Architecture-agnostic Grad-CAM (Gradient-weighted Class Activation Mapping).
    Visualizes which parts of a crop leaf image are driving the model's classification.
    Registers forward and backward hooks on the designated target convolutional layer.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register PyTorch Hooks
        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        # Use register_full_backward_hook to avoid deprecation warnings in newer PyTorch versions
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple; retrieve the gradient w.r.t the output activations
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        """
        Executes forward/backward passes and calculates the 2D visual heatmap.
        """
        self.model.eval()
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        # Backward pass w.r.t target class score
        score = output[0, class_idx]
        score.backward()
        
        # Extract gradients and activations
        gradients = self.gradients.cpu().data.numpy()[0]   # (Channels, H, W)
        activations = self.activations.cpu().data.numpy()[0] # (Channels, H, W)
        
        # Global average pool gradients to get importance weights
        weights = np.mean(gradients, axis=(1, 2)) # (Channels,)
        
        # Linearly combine feature maps according to their weights
        heatmap = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            heatmap += w * activations[i]
            
        # Rectified Linear Unit (ReLU) to filter out negative contribution features
        heatmap = np.maximum(heatmap, 0)
        
        # Normalize heatmap to [0, 1] range
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            
        return heatmap, class_idx

    def release(self):
        """
        Removes hooks from PyTorch model to free GPU/memory allocations.
        """
        self.forward_hook.remove()
        self.backward_hook.remove()

def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlays 2D normalized heatmap onto original RGB image using color mapping.
    Args:
        image: Original RGB image in uint8 format (shape: H, W, 3).
        heatmap: Normalized float32 heatmap (shape: H, W).
    """
    # Resize heatmap to match original image dimensions
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Scale heatmap to [0, 255] and convert to uint8
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay onto original image
    overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    return overlaid

def get_target_layer(model, model_type="custom"):
    """
    Helper to extract target final convolutional layer based on model type.
    """
    if model_type == "custom":
        # The last conv layer in features sequence (Conv2d is index 12 in AgriShieldCNN features)
        return model.features[12]
    elif model_type == "resnet18":
        # The last residual block layer of ResNet18
        return model.layer4[-1].conv2
    elif model_type == "mobilenet":
        # The final convolutional projection layer of MobileNetV3 small before pooling
        return model.features[12][0]
    else:
        raise ValueError(f"Unknown model type for Grad-CAM mapping: {model_type}")

if __name__ == "__main__":
    from model import AgriShieldCNN
    
    # Quick functional smoke test
    x = torch.randn(1, 3, 224, 224, requires_grad=True)
    model = AgriShieldCNN()
    
    target_layer = get_target_layer(model, "custom")
    cam = GradCAM(model, target_layer)
    
    heatmap, pred_class = cam.generate_heatmap(x, class_idx=0)
    cam.release()
    
    print(f"Heatmap dimensions: {heatmap.shape} (Expected: 14x14)")
    print(f"Grad-CAM hook execution test successful.")
