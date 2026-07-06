import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class PlantLeafDataset(Dataset):
    """
    Custom Dataset for Crop Leaf Images.
    Supports Albumentations augmentations and transparent conversion from NumPy arrays to PyTorch Tensors.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.image_paths = []
        self.labels = []
        
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, label

def get_train_transforms():
    """
    Returns production-grade training data augmentation pipeline.
    Simulates various field conditions (different rotations, lighting, and camera qualities).
    """
    return A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=45, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(8, 16), hole_width_range=(8, 16), p=0.3), # Simulates occluded leaves
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def get_val_transforms():
    """
    Standard normalization for validation/test sets.
    """
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def generate_synthetic_leaf_image(label_name):
    """
    Generates a highly realistic synthetic leaf image for training fallbacks.
    Simulates plant pathology visual characteristics:
    - Healthy: Clean green leaf with natural textures and veins.
    - Early Blight: Target-like concentric brown spots (Alternaria symptoms).
    - Late Blight: Large irregular dark water-soaked lesions with yellow halos.
    """
    # Create textured canvas (BGR)
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    
    # Background texture (simulating field soil/shadows)
    bg_color = np.random.randint(15, 30, size=3) # dark brownish background
    img[:, :] = bg_color
    
    # Leaf skeleton parameterization
    center = (128, 128)
    axes = (80, 50)
    angle = np.random.randint(-15, 15)
    
    # Draw leaf base (Green)
    leaf_mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.ellipse(leaf_mask, center, axes, angle, 0, 360, 255, -1)
    
    # Base leaf color with noise
    leaf_base_color = np.array([40, 110, 45], dtype=np.uint8) # BGR Green
    noise = np.random.randint(-10, 10, size=(256, 256, 3))
    
    for c in range(3):
        img[:, :, c] = np.where(leaf_mask == 255, 
                                np.clip(leaf_base_color[c] + noise[:, :, c], 0, 255), 
                                img[:, :, c])
        
    # Draw leaf veins
    vein_mask = np.zeros((256, 256), dtype=np.uint8)
    # Main vein (midrib)
    start_point = (128 - int(80 * np.cos(np.radians(angle))), 128 - int(80 * np.sin(np.radians(angle))))
    end_point = (128 + int(80 * np.cos(np.radians(angle))), 128 + int(80 * np.sin(np.radians(angle))))
    cv2.line(vein_mask, start_point, end_point, 255, 2)
    
    # Lateral veins
    num_lateral_veins = 5
    for i in range(num_lateral_veins):
        fraction = (i + 1) / (num_lateral_veins + 1)
        # Calculate point along the midrib
        mid_x = int(start_point[0] + fraction * (end_point[0] - start_point[0]))
        mid_y = int(start_point[1] + fraction * (end_point[1] - start_point[1]))
        
        # Draw veins to the sides
        offset_x = int(35 * np.cos(np.radians(angle + 90)))
        offset_y = int(35 * np.sin(np.radians(angle + 90)))
        cv2.line(vein_mask, (mid_x, mid_y), (mid_x + offset_x, mid_y + offset_y), 255, 1)
        cv2.line(vein_mask, (mid_x, mid_y), (mid_x - offset_x, mid_y - offset_y), 255, 1)
        
    # Blend veins with leaf body (lighter green-yellow)
    vein_color = np.array([80, 180, 100], dtype=np.uint8)
    for c in range(3):
        img[:, :, c] = np.where((leaf_mask == 255) & (vein_mask == 255), vein_color[c], img[:, :, c])
        
    # Inject pathology features
    if label_name == "Early_Blight":
        # Draw 2-3 concentric target spots
        for _ in range(np.random.randint(2, 4)):
            spot_center = (
                center[0] + np.random.randint(-40, 40),
                center[1] + np.random.randint(-25, 25)
            )
            # Ensure the spot is inside the leaf
            if leaf_mask[spot_center[1], spot_center[0]] == 255:
                # Draw concentric rings
                radii = [12, 9, 6, 3]
                colors = [
                    [15, 45, 60],   # Light brown outer ring
                    [10, 30, 45],   # Darker brown ring
                    [15, 45, 60],   # Alternating shade
                    [5, 15, 25]     # Very dark brown center
                ]
                for r, col in zip(radii, colors):
                    cv2.circle(img, spot_center, r, col, -1)
                    
    elif label_name == "Late_Blight":
        # Draw large irregular lesions with yellow halo
        for _ in range(np.random.randint(1, 3)):
            spot_center = (
                center[0] + np.random.randint(-35, 35),
                center[1] + np.random.randint(-20, 20)
            )
            if leaf_mask[spot_center[1], spot_center[0]] == 255:
                # Irregular shape via drawing intersecting circles
                # Outer yellow halo (chlorosis)
                cv2.circle(img, spot_center, 18, [35, 180, 210], -1) # BGR Yellow-Green
                # Water-soaked lesion body (dark brown-gray)
                cv2.circle(img, spot_center, 14, [25, 55, 65], -1)
                cv2.circle(img, (spot_center[0]+5, spot_center[1]-3), 10, [20, 40, 50], -1)
                # Necrotic center (almost black)
                cv2.circle(img, spot_center, 6, [10, 20, 25], -1)
                
    elif label_name == "Healthy":
        # Keep clean, maybe add very minor random weathering (dark-green speckles)
        for _ in range(np.random.randint(5, 10)):
            speckle_center = (
                center[0] + np.random.randint(-50, 50),
                center[1] + np.random.randint(-30, 30)
            )
            if leaf_mask[speckle_center[1], speckle_center[0]] == 255:
                cv2.circle(img, speckle_center, 1, [20, 70, 25], -1)

    # Blur slightly for realism
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img

def prepare_dataset(data_dir="data", num_train=120, num_val=30):
    """
    Creates directories and populates them with synthetic leaf samples if empty.
    Allows complete offline execution with standard dataset API.
    """
    classes = ["Healthy", "Early_Blight", "Late_Blight"]
    splits = {"train": num_train, "val": num_val}
    
    print("Initializing AgriShield-AI Dataset Pipeline...")
    
    dataset_created = False
    for split, count in splits.items():
        split_dir = os.path.join(data_dir, split)
        for cls in classes:
            class_dir = os.path.join(split_dir, cls)
            if not os.path.exists(class_dir):
                os.makedirs(class_dir, exist_ok=True)
                print(f"Generating {count} synthetic samples for {split}/{cls}...")
                for i in range(count):
                    img = generate_synthetic_leaf_image(cls)
                    filename = f"leaf_{i:04d}.png"
                    cv2.imwrite(os.path.join(class_dir, filename), img)
                dataset_created = True
                
    if dataset_created:
        print("AgriShield-AI Synthetic Fallback Dataset successfully created!")
    else:
        print("Dataset directory already exists and is populated.")

if __name__ == "__main__":
    # Test generation
    prepare_dataset(num_train=10, num_val=5)
