"""
evaluate_v2.py - Enhanced Evaluation Script

Improvements over original evaluate.py:
1. Confusion matrix visualization
2. Per-class metrics (precision, recall, F1)
3. Confidence calibration analysis
4. Top misclassified images identification
5. Detailed JSON report
6. Support for multiple model versions

Usage:
    python evaluate_v2.py --model model/ai_detector_model_v2.pth
    python evaluate_v2.py --model v2  # Uses model_config.json
"""

import torch
import argparse
import os
import json
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np
from utils.image_utils import AIDetector
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"   Confusion matrix saved to: {save_path}")


def plot_confidence_histogram(confidences, predictions, labels, save_path):
    """Plot confidence distribution for correct vs incorrect predictions."""
    correct_conf = [c for c, p, l in zip(confidences, predictions, labels) if p == l]
    incorrect_conf = [c for c, p, l in zip(confidences, predictions, labels) if p != l]
    
    plt.figure(figsize=(10, 6))
    plt.hist(correct_conf, bins=20, alpha=0.7, label='Correct', color='green')
    plt.hist(incorrect_conf, bins=20, alpha=0.7, label='Incorrect', color='red')
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.title('Confidence Distribution')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"   Confidence histogram saved to: {save_path}")


def load_model_from_config(model_version):
    """Load model using model_config.json."""
    config_path = 'model_config.json'
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Model config not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    if model_version not in config['models']:
        raise ValueError(f"Model version '{model_version}' not found in config")
    
    model_info = config['models'][model_version]
    model_path = model_info['path']
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model: {model_version}")
    print(f"  Path: {model_path}")
    print(f"  Description: {model_info['description']}")
    
    return AIDetector(model_path), model_info


def main(args):
    print("="*60)
    print("AI Detection Model - Enhanced Evaluation")
    print("="*60)
    
    # Load model
    if args.model.startswith('v') and args.model[1:].isdigit():
        # Model version (e.g., 'v1', 'v2')
        detector, model_info = load_model_from_config(args.model)
        model_name = args.model
    else:
        # Direct path
        if not os.path.exists(args.model):
            raise FileNotFoundError(f"Model not found: {args.model}")
        detector = AIDetector(args.model)
        model_name = os.path.basename(args.model).replace('.pth', '')
        model_info = {'description': 'Direct model path'}
    
    # Enable/disable ensemble
    if args.ensemble:
        detector.enable_ensemble(True)
        print(f"Ensemble mode: {'ENABLED' if detector.ensemble_enabled else 'DISABLED (not available)'}")
    
    # CRITICAL FIX: Use ImageFolder to get EXACT same class ordering as training
    # This ensures class indices match between training and evaluation
    print(f"\nScanning dataset: {args.data_dir}")
    
    from torchvision import datasets
    from utils.augmentation import get_val_transforms
    
    # Load dataset using ImageFolder (same as training)
    val_transform = get_val_transforms(image_size=224)
    full_dataset = datasets.ImageFolder(args.data_dir, transform=val_transform)
    
    print(f"Classes detected (in order): {full_dataset.classes}")
    print(f"Class to index mapping: {full_dataset.class_to_idx}")
    print(f"Total images found: {len(full_dataset)}")
    
    # CRITICAL: Map class names to indices exactly as ImageFolder does
    # ImageFolder sorts alphabetically: ['Real', 'ai_generated'] or ['ai_generated', 'Real']
    # We need to know which index corresponds to which class
    class_to_idx = full_dataset.class_to_idx
    
    # Determine which index is AI and which is Real
    ai_idx = None
    real_idx = None
    for class_name, idx in class_to_idx.items():
        if 'ai' in class_name.lower():
            ai_idx = idx
        else:
            real_idx = idx
    
    print(f"\nClass index mapping:")
    print(f"  Real images → index {real_idx}")
    print(f"  AI images   → index {ai_idx}")
    
    # Use test split (same as training)
    if args.use_test_split:
        # Split using indices (same random_state as training)
        from torch.utils.data import Subset
        indices = list(range(len(full_dataset)))
        _, test_indices = train_test_split(
            indices,
            test_size=0.10,
            stratify=[full_dataset.targets[i] for i in indices],
            random_state=42
        )
        test_dataset = Subset(full_dataset, test_indices)
        print(f"Using test split (10%): {len(test_dataset)} images")
    else:
        test_dataset = full_dataset
    
    # Create data loader
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Evaluate using direct model inference (not AIDetector wrapper)
    print(f"\nEvaluating on {len(test_dataset)} images...")
    
    all_labels = []
    all_preds = []
    all_confidences = []
    all_probs_list = []
    
    detector.model.eval()
    device = detector.device
    
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader):
            imgs = imgs.to(device)
            
            # Get model outputs
            outputs = detector.model(imgs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidences, preds = torch.max(probs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
            all_probs_list.extend(probs.cpu().numpy())
    
    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_confidences = np.array(all_confidences)
    
    # Build misclassified list for detailed analysis
    misclassified = []
    if args.use_test_split:
        dataset_items = [(full_dataset.imgs[i][0], full_dataset.targets[i]) for i in test_indices]
    else:
        dataset_items = [(full_dataset.imgs[i][0], full_dataset.targets[i]) for i in range(len(full_dataset))]
    
    for idx, (path, true_label) in enumerate(dataset_items):
        pred_label = all_preds[idx]
        if pred_label != true_label:
            # Map indices back to class names
            true_class = full_dataset.classes[true_label]
            pred_class = full_dataset.classes[pred_label]
            
            misclassified.append({
                'path': path,
                'true_label': true_class,
                'pred_label': pred_class,
                'confidence': float(all_confidences[idx]),
                'probs': {
                    full_dataset.classes[i]: float(all_probs_list[idx][i])
                    for i in range(len(full_dataset.classes))
                }
            })
    
    # Calculate metrics
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0, pos_label=ai_idx)
    recall = recall_score(all_labels, all_preds, zero_division=0, pos_label=ai_idx)
    f1 = f1_score(all_labels, all_preds, zero_division=0, pos_label=ai_idx)
    
    print(f"\n📊 Overall Metrics:")
    print(f"   Accuracy:  {accuracy*100:.2f}%")
    print(f"   Precision: {precision*100:.2f}% (AI class)")
    print(f"   Recall:    {recall*100:.2f}% (AI class)")
    print(f"   F1 Score:  {f1*100:.2f}%")
    
    # Confusion matrix - use actual class names from dataset
    cm = confusion_matrix(all_labels, all_preds)
    class_names = full_dataset.classes  # Use actual class names
    
    print(f"\n📈 Confusion Matrix:")
    print(f"                Predicted")
    print(f"                {class_names[0]:<12} {class_names[1]}")
    print(f"   Actual {class_names[0]:<7} {cm[0][0]:4d}       {cm[0][1]:4d}")
    print(f"          {class_names[1]:<7} {cm[1][0]:4d}       {cm[1][1]:4d}")
    
    # Per-class metrics
    print(f"\n📋 Per-Class Metrics:")
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    for class_name in class_names:
        metrics = report[class_name]
        print(f"   {class_name}:")
        print(f"      Precision: {metrics['precision']*100:.2f}%")
        print(f"      Recall:    {metrics['recall']*100:.2f}%")
        print(f"      F1-Score:  {metrics['f1-score']*100:.2f}%")
        print(f"      Support:   {int(metrics['support'])}")
    
    # Misclassification analysis
    print(f"\n❌ Misclassified Images: {len(misclassified)} ({len(misclassified)/len(all_labels)*100:.1f}%)")
    
    # Sort by confidence (most confident mistakes first)
    misclassified_sorted = sorted(misclassified, key=lambda x: x['confidence'], reverse=True)
    
    print(f"\n   Top 10 Most Confident Mistakes:")
    for i, item in enumerate(misclassified_sorted[:10], 1):
        print(f"   {i}. {os.path.basename(item['path'])}")
        print(f"      True: {item['true_label']}, Predicted: {item['pred_label']}, Confidence: {item['confidence']:.3f}")
    
    # Save visualizations
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    cm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
    plot_confusion_matrix(cm, class_names, cm_path)
    
    conf_hist_path = os.path.join(output_dir, f'{model_name}_confidence_hist.png')
    plot_confidence_histogram(all_confidences, all_preds, all_labels, conf_hist_path)
    
    # Save detailed report
    report_data = {
        'model_name': model_name,
        'model_info': model_info,
        'ensemble_enabled': detector.ensemble_enabled,
        'dataset': {
            'path': args.data_dir,
            'total_images': len(all_labels),
            'test_split_used': args.use_test_split
        },
        'metrics': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        },
        'confusion_matrix': cm.tolist(),
        'per_class_metrics': {
            class_name: {
                'precision': report[class_name]['precision'],
                'recall': report[class_name]['recall'],
                'f1_score': report[class_name]['f1-score'],
                'support': int(report[class_name]['support'])
            }
            for class_name in class_names
        },
        'misclassified': {
            'count': len(misclassified),
            'percentage': len(misclassified) / len(all_labels) * 100,
            'top_10_confident_mistakes': [
                {
                    'filename': os.path.basename(item['path']),
                    'true_label': item['true_label'],
                    'predicted_label': item['pred_label'],
                    'confidence': item['confidence']
                }
                for item in misclassified_sorted[:10]
            ]
        }
    }
    
    report_path = os.path.join(output_dir, f'{model_name}_evaluation_report.json')
    with open(report_path, 'w') as f:
        json.dump(report_data, f, indent=2)
    
    print(f"\n📄 Detailed report saved to: {report_path}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AI Detection Model")
    
    parser.add_argument('--model', type=str, default='v1',
                        help='Model path or version (e.g., v1, v2, or path/to/model.pth)')
    parser.add_argument('--data-dir', type=str, default='dataset/train',
                        help='Path to dataset directory')
    parser.add_argument('--use-test-split', action='store_true', default=True,
                        help='Use 10%% test split (same as training)')
    parser.add_argument('--ensemble', action='store_true', default=False,
                        help='Enable ensemble mode if available')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                        help='Directory to save evaluation results')
    
    args = parser.parse_args()
    main(args)
