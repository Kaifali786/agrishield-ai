import torch
import torch.nn as nn
import torchvision.models as models

class AgriShieldCNN(nn.Module):
    """
    AgriShieldCNN: Custom lightweight CNN built from scratch.
    Designed for fast training on CPUs and edge devices with minimal parameters.
    Features:
    - 4 Convolutional layers with Batch Normalization and Max Pooling.
    - Global Average Pooling (GAP) to radically reduce dense layer parameters.
    - Dropout for regularization and preventing overfitting.
    """
    def __init__(self, num_classes=3):
        super(AgriShieldCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Layer 1: Input 224x224x3 -> Output 112x112x16
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Layer 2: Output 56x56x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Layer 3: Output 28x28x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Layer 4: Output 14x14x128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def get_resnet18(num_classes=3, pretrained=True):
    """
    ResNet-18 Benchmark Model.
    Exhibits strong baseline accuracy. First attempts pre-trained weights,
    falling back to standard random initialization on connection failures.
    """
    if pretrained:
        try:
            # Try loading pre-trained weights
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
            print("Loaded Pre-trained ResNet-18 weights.")
        except Exception as e:
            print(f"Warning: Failed to download pre-trained ResNet18 weights ({e}). Initializing randomly.")
            model = models.resnet18(weights=None)
    else:
        model = models.resnet18(weights=None)
        
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

def get_mobilenet_v3(num_classes=3, pretrained=True):
    """
    MobileNetV3 Small.
    Edge-optimized model utilizing depthwise separable convolutions and Squeeze-and-Excitation blocks.
    Ideal for real-time mobile application deployment.
    """
    if pretrained:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            model = models.mobilenet_v3_small(weights=weights)
            print("Loaded Pre-trained MobileNetV3-Small weights.")
        except Exception as e:
            print(f"Warning: Failed to download pre-trained MobileNetV3 weights ({e}). Initializing randomly.")
            model = models.mobilenet_v3_small(weights=None)
    else:
        model = models.mobilenet_v3_small(weights=None)
        
    # MobileNetV3 small classifier block configuration:
    # classifier = [Linear(576, 1024), Hardswish(), Dropout(0.2), Linear(1024, num_classes)]
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, num_classes)
    return model

if __name__ == "__main__":
    # Smoke test dimensions
    x = torch.randn(2, 3, 224, 224)
    custom_model = AgriShieldCNN()
    res_model = get_resnet18(pretrained=False)
    mobile_model = get_mobilenet_v3(pretrained=False)
    
    print(f"Custom Model Output Shape: {custom_model(x).shape}")
    print(f"ResNet-18 Output Shape: {res_model(x).shape}")
    print(f"MobileNetV3 Output Shape: {mobile_model(x).shape}")
