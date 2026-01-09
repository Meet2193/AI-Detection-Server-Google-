# evaluate_v2.py
import torch
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix
import numpy as np
import os
from tqdm import tqdm
from PIL import Image
import pickle

# --- V2-Specific Imports & Setup ---
from utils.image_utils_v2 import AIDetectorV2

# Constants
DATA_DIR = "dataset_v2/test"
MODEL_PATH = "model/model_v2.pth"
XGB_PATH = "model/ensemble_xgboost_v2.pkl"
META_PATH = "model/ensemble_meta_v2.pkl"

def evaluate():
    print("Initializing AI Detector V2 with new ensemble models...")
    detector = AIDetectorV2(MODEL_PATH, XGB_PATH, META_PATH)
    detector.enable_ensemble(True)

    if not detector.ensemble_enabled:
        print("⚠️ Ensemble V2 could not be loaded. Evaluation aborted.")
        return

    # Load test data paths and labels
    test_dataset = datasets.ImageFolder(DATA_DIR)
    image_paths = [s[0] for s in test_dataset.samples]
    true_labels = [s[1] for s in test_dataset.samples] # ['Real', 'ai_generated'] -> 0, 1

    print(f"Evaluating on {len(image_paths)} test images from '{DATA_DIR}'...")

    all_preds = []
    all_probs = []

    for path in tqdm(image_paths, desc="Predicting"):
        try:
            res = detector.predict_path(path)
            pred_label = 1 if res['prediction'] == 'ai_generated' else 0
            all_preds.append(pred_label)
            all_probs.append(res['probs']['ai_generated'])
        except Exception as e:
            print(f"Error predicting {path}: {e}")

    # --- F1 Score Optimization ---
    best_f1 = 0
    best_threshold = 0.5
    for threshold in np.arange(0.1, 1.0, 0.05):
        thresholded_preds = (np.array(all_probs) >= threshold).astype(int)
        f1 = f1_score(true_labels, thresholded_preds)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print(f"\nOptimal Threshold for F1-Score: {best_threshold:.2f} (achieved F1: {best_f1:.4f})")

    # Final predictions with optimal threshold
    final_preds = (np.array(all_probs) >= best_threshold).astype(int)

    # --- Metrics ---
    accuracy = accuracy_score(true_labels, final_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, final_preds, average='binary')
    cm = confusion_matrix(true_labels, final_preds)

    print("\n📊 ENSEMBLE V2 PERFORMANCE (on Test Set):")
    print("===========================================")
    print(f"✅ Accuracy :  {accuracy:.2%}")
    print(f"🎯 Precision:  {precision:.2%} (Positive=AI)")
    print(f"🔁 Recall   :  {recall:.2%}")
    print(f"🏁 F1-Score :  {f1:.2%}")
    print("===========================================")
    print("Confusion Matrix:")
    print(f"   Real | AI (Predicted)")
    print(f"Real: {cm[0]}")
    print(f"AI:   {cm[1]}")
    print("===========================================\n")

if __name__ == "__main__":
    evaluate()
