import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score

from dataset import PlantLeafDataset, get_train_transforms, get_val_transforms, prepare_dataset
from model import AgriShieldCNN, get_resnet18, get_mobilenet_v3

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    # Track inference latency
    start_time = time.time()
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    latency = (time.time() - start_time) / total * 1000 # ms per image
    val_loss = running_loss / total
    val_acc = correct / total
    val_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return val_loss, val_acc, val_f1, latency, all_labels, all_preds

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Ensure dataset exists
    prepare_dataset(args.data_dir, num_train=120, num_val=30)
    
    # 2. Setup Dataloaders
    train_dataset = PlantLeafDataset(os.path.join(args.data_dir, "train"), transform=get_train_transforms())
    val_dataset = PlantLeafDataset(os.path.join(args.data_dir, "val"), transform=get_val_transforms())
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    num_classes = len(train_dataset.classes)
    print(f"Dataset classes identified: {train_dataset.classes} ({num_classes} classes)")
    
    # 3. Initialize Model
    if args.model == "custom":
        model = AgriShieldCNN(num_classes=num_classes)
        model_name = "AgriShieldCNN"
    elif args.model == "resnet18":
        model = get_resnet18(num_classes=num_classes, pretrained=True)
        model_name = "ResNet18"
    elif args.model == "mobilenet":
        model = get_mobilenet_v3(num_classes=num_classes, pretrained=True)
        model_name = "MobileNetV3"
    else:
        raise ValueError(f"Unknown model name: {args.model}")
        
    model = model.to(device)
    
    # Benchmark parameter counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"--- Model Profiling ({model_name}) ---")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Model Size (approx): {total_params * 4 / (1024 * 1024):.2f} MB")
    print("--------------------------------------")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_f1 = 0.0
    os.makedirs("models", exist_ok=True)
    save_path = os.path.join("models", f"{args.model}_best.pth")
    
    # Metrics log for reporting
    metrics_history = []
    
    print(f"Starting training on {model_name} for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        start_epoch_time = time.time()
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1, val_lat, y_true, y_pred = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        epoch_time = time.time() - start_epoch_time
        print(f"Epoch [{epoch+1}/{args.epochs}] ({epoch_time:.1f}s) | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} Latency: {val_lat:.2f}ms/img")
        
        metrics_history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1
        })
        
        # Save best model based on F1-Score
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'classes': train_dataset.classes
            }, save_path)
            print(f"Saved new best model to {save_path} with F1: {val_f1:.4f}")
            
    print(f"\nTraining completed! Best Validation F1-Score: {best_f1:.4f}")
    
    # Perform final detailed verification
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    _, final_acc, final_f1, final_lat, y_true, y_pred = validate(model, val_loader, criterion, device)
    
    print("\n--- Final Model Evaluation Metrics ---")
    print(classification_report(y_true, y_pred, target_names=train_dataset.classes))
    print(f"Average Edge Latency: {final_lat:.2f} ms per image")
    
    # Save a text report summarizing performance
    report_path = os.path.join("models", f"{args.model}_benchmark_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Model Name: {model_name}\n")
        f.write(f"Total Params: {total_params:,}\n")
        f.write(f"Best Validation F1: {best_f1:.4f}\n")
        f.write(f"Final Validation Accuracy: {final_acc:.4f}\n")
        f.write(f"Average Batch Inference Latency: {final_lat:.2f} ms/image\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_true, y_pred, target_names=train_dataset.classes))
    print(f"Saved benchmark report to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgriShield-AI Training Pipeline")
    parser.add_argument("--model", type=str, default="custom", choices=["custom", "resnet18", "mobilenet"],
                        help="Model architecture: 'custom', 'resnet18', or 'mobilenet'")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory path to dataset")
    
    args = parser.parse_args()
    main(args)
