import torch
from torchvision import datasets
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
import os
from utils.image_utils import AIDetector

# ====== Paths ======
DATA_DIR = "dataset/train"   # Use train folder and split it (since dataset/test is duplicate)
# MODEL_PATH is handled by AIDetector internally

# ====== Setup Detector ======
print("Initializing AI Detector with Ensemble...")
detector = AIDetector("model/ai_detector_model.pth")
detector.enable_ensemble(True) # Force enable the ensemble
if detector.ensemble_enabled:
    print("✅ Ensemble Mode ENABLED")
else:
    print("⚠️ Ensemble Mode DISABLED (using base ResNet only)")

# ====== Evaluation ======
all_labels = []
all_preds = []
# Also track class-specific performance
class_correct = {0: 0, 1: 0}
class_total = {0: 0, 1: 0}

# Verify test set structure
# Assuming datasets.ImageFolder logic: ai_generated=0, real=1 (alphabetical)
# BUT we want 0=Real, 1=AI for metrics ideally? Or just match prediction strings?
# AIDetector predicts: "ai_generated" or "real".
# ImageFolder classes: ['ai_generated', 'real'] -> 0, 1.

# Correct Logic:
# Removed legacy code

# --- REWRITE LOOP TO USE PATHS ---
image_paths = []
true_labels = [] 

for class_name in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, class_name)
    if not os.path.isdir(class_dir): continue
    
    # Label: 1 if AI, 0 if Real
    label = 1 if "ai" in class_name.lower() else 0
    
    for fname in sorted(os.listdir(class_dir)):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            image_paths.append(os.path.join(class_dir, fname))
            true_labels.append(label)

print(f"Total available images: {len(image_paths)}")

# Split 90/10 to get the SAME test set as training
from sklearn.model_selection import train_test_split

_, X_test_paths, _, y_test_labels = train_test_split(
    image_paths, true_labels, test_size=0.10, stratify=true_labels, random_state=42
)

image_paths = X_test_paths
true_labels = y_test_labels

print(f"Evaluating on {len(image_paths)} Hold-out Test images (TRUE unseen set)...")


for path, true_label in tqdm(zip(image_paths, true_labels), total=len(image_paths)):
    try:
        res = detector.predict_path(path)
        pred_str = res['prediction'] # 'ai_generated' or 'real'
        
        pred_label = 1 if pred_str == 'ai_generated' else 0
        
        all_labels.append(true_label)
        all_preds.append(pred_label)
        
    except Exception as e:
        print(f"Error predicting {path}: {e}")

# ====== Metrics ======
accuracy = accuracy_score(all_labels, all_preds) * 100
precision = precision_score(all_labels, all_preds, zero_division=0) * 100
recall = recall_score(all_labels, all_preds, zero_division=0) * 100
f1 = f1_score(all_labels, all_preds, zero_division=0) * 100

# ====== Display Results ======
print("\n📊 ENSEMBLE MODEL PERFORMANCE (on Test Dataset):")
print("===========================================")
print(f"✅ Accuracy :  {accuracy:.2f}%")
print(f"🎯 Precision:  {precision:.2f}% (Positive=AI)")
print(f"🔁 Recall   :  {recall:.2f}%")
print(f"🏁 F1-Score :  {f1:.2f}%")
print("===========================================\n")
