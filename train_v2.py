"""
train_v2.py - Improved Training Script for AI Detection Model

Key Improvements over v1:
1. Proper ImageNet normalization (matches inference)
2. Strong data augmentation (JPEG, noise, color jitter)
3. Advanced transfer learning (freeze/unfreeze strategy)
4. Label smoothing and regularization
5. F1-based model selection (not just accuracy)
6. Learning rate scheduling
7. Early stopping
8. Comprehensive logging

Usage:
    python train_v2.py --epochs 20 --batch-size 32
"""

import torch
import torch.nn as nn
from torchvision import datasets, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm
import os
import json
import argparse
from datetime import datetime

# Import custom augmentation
from utils.augmentation import get_train_transforms, get_val_transforms


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross entropy loss with label smoothing.
    Prevents overconfident predictions and improves generalization.
    """
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        n_classes = pred.size(1)
        log_probs = torch.nn.functional.log_softmax(pred, dim=1)
        
        # Create smoothed labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        
        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))


def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for imgs, labels in tqdm(loader, desc="Training"):
        imgs, labels = imgs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Collect predictions for metrics
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    accuracy = sum([p == l for p, l in zip(all_preds, all_labels)]) / len(all_labels)
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    return avg_loss, accuracy, f1


def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Validation"):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    accuracy = sum([p == l for p, l in zip(all_preds, all_labels)]) / len(all_labels)
    f1 = f1_score(all_labels, all_preds, average='binary')
    precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    
    return avg_loss, accuracy, f1, precision, recall


def main(args):
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")
    
    os.makedirs("model", exist_ok=True)
    
    # Transforms with proper augmentation
    train_transform = get_train_transforms(image_size=224)
    val_transform = get_val_transforms(image_size=224)
    
    print("📊 Loading dataset...")
    
    # Load full dataset
    full_dataset = datasets.ImageFolder(args.data_dir, transform=None)
    print(f"   Classes: {full_dataset.classes}")
    print(f"   Total images: {len(full_dataset)}")
    
    # Split dataset (80% train, 20% val)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Use manual split to apply different transforms
    indices = list(range(len(full_dataset)))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    # Create datasets with appropriate transforms
    train_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(args.data_dir, transform=val_transform)
    
    # Subset datasets
    train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(val_dataset, val_indices)
    
    print(f"   Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Model setup
    print("🏗️  Building model...")
    model = models.resnet18(pretrained=True)
    
    # Add dropout for regularization
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 2)
    )
    model = model.to(device)
    
    # Loss function
    if args.label_smoothing > 0:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
        print(f"   Using Label Smoothing (ε={args.label_smoothing})")
    else:
        criterion = nn.CrossEntropyLoss()
        print("   Using Cross Entropy Loss")
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_precision': [], 'val_recall': []
    }
    
    best_f1 = 0.0
    patience_counter = 0
    
    # ========== PHASE 1: Train only FC layer ==========
    print("\n" + "="*60)
    print("PHASE 1: Training classifier head only (frozen backbone)")
    print("="*60)
    
    # Freeze all layers except FC
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    
    for epoch in range(args.epochs_phase1):
        print(f"\n📍 Epoch {epoch+1}/{args.epochs_phase1}")
        
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1, val_prec, val_rec = validate(model, val_loader, criterion, device)
        
        print(f"   Train - Loss: {train_loss:.4f}, Acc: {train_acc:.3f}, F1: {train_f1:.3f}")
        print(f"   Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.3f}, F1: {val_f1:.3f}")
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_precision'].append(val_prec)
        history['val_recall'].append(val_rec)
    
    # ========== PHASE 2: Fine-tune last ResNet block ==========
    print("\n" + "="*60)
    print("PHASE 2: Fine-tuning last ResNet block + classifier")
    print("="*60)
    
    # Unfreeze layer4 (last ResNet block)
    for param in model.layer4.parameters():
        param.requires_grad = True
    
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr_finetune,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs_phase2,
        eta_min=1e-6
    )
    
    for epoch in range(args.epochs_phase2):
        print(f"\n📍 Epoch {args.epochs_phase1 + epoch + 1}/{args.epochs_phase1 + args.epochs_phase2}")
        
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1, val_prec, val_rec = validate(model, val_loader, criterion, device)
        
        print(f"   Train - Loss: {train_loss:.4f}, Acc: {train_acc:.3f}, F1: {train_f1:.3f}")
        print(f"   Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.3f}, F1: {val_f1:.3f}, Prec: {val_prec:.3f}, Rec: {val_rec:.3f}")
        print(f"   LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_precision'].append(val_prec)
        history['val_recall'].append(val_rec)
        
        # Save best model based on F1 score
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), args.model_save_path)
            print(f"   ✅ Best model saved! (F1: {best_f1:.3f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\n⏹️  Early stopping triggered (patience={args.patience})")
            break
        
        scheduler.step()
    
    # Save training history
    history_path = args.model_save_path.replace('.pth', '_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n✅ Training complete!")
    print(f"   Best validation F1: {best_f1:.3f}")
    print(f"   Model saved to: {args.model_save_path}")
    print(f"   History saved to: {history_path}")
    
    # Update model config
    try:
        with open('model_config.json', 'r') as f:
            config = json.load(f)
        
        config['models']['v2']['trained_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        config['models']['v2']['best_f1'] = float(best_f1)
        config['models']['v2']['best_accuracy'] = float(max(history['val_acc']))
        
        with open('model_config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"   Updated model_config.json")
    except Exception as e:
        print(f"   ⚠️  Could not update model_config.json: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AI Detection Model v2")
    
    # Data
    parser.add_argument('--data-dir', type=str, default='dataset/train',
                        help='Path to training data directory')
    
    # Training
    parser.add_argument('--epochs-phase1', type=int, default=5,
                        help='Epochs for phase 1 (head only)')
    parser.add_argument('--epochs-phase2', type=int, default=15,
                        help='Epochs for phase 2 (fine-tuning)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num-workers', type=int, default=2,
                        help='Number of data loading workers')
    
    # Optimization
    parser.add_argument('--lr-head', type=float, default=1e-3,
                        help='Learning rate for phase 1 (head training)')
    parser.add_argument('--lr-finetune', type=float, default=1e-4,
                        help='Learning rate for phase 2 (fine-tuning)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay (L2 regularization)')
    parser.add_argument('--label-smoothing', type=float, default=0.1,
                        help='Label smoothing factor (0 = disabled)')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=5,
                        help='Early stopping patience')
    
    # Output
    parser.add_argument('--model-save-path', type=str, default='model/ai_detector_model_v2.pth',
                        help='Path to save trained model')
    
    args = parser.parse_args()
    
    print("="*60)
    print("AI Detection Model v2 - Training")
    print("="*60)
    print(f"Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("="*60)
    
    main(args)
