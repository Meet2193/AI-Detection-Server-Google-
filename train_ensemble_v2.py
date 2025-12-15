# train_ensemble_v2.py
import os
import torch
import torch.nn as nn
import numpy as np
import xgboost as xgb
import pickle
from tqdm import tqdm
from glob import glob
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from torchvision import datasets, models, transforms
from PIL import Image

# Custom Feature Extractor for Handcrafted features
from utils.feature_extractor import FeatureExtractor

# Initial Configuration
DATA_DIR = "dataset_v2/train"
MODEL_PATH = "model/model_v2.pth"
MODEL_SAVE_DIR = "model"
SEED = 42

# Set Random Seeds
np.random.seed(SEED)
torch.manual_seed(SEED)

def get_efficientnet_embedding_and_prob(model, transform, img_pil, device):
    """
    Runs the image through EfficientNet-B0 and returns:
    1. Embedding (1280-dim vector from avgpool)
    2. Probability of 'ai_generated' class
    """
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.features(img_tensor)
        embedding = model.avgpool(features)
        embedding = torch.flatten(embedding, 1)
        logits = model.classifier(embedding)
        probs = torch.nn.functional.softmax(logits, dim=1)

    return embedding.cpu().numpy().flatten(), probs.cpu().numpy().flatten()

def collect_data(model, transform, device):
    print("Initializing Feature Extraction for V2 model...")
    feature_extractor = FeatureExtractor()

    temp_ds = datasets.ImageFolder(DATA_DIR)
    print(f"Classes detected: {temp_ds.classes}")
    # ImageFolder gives: ['Real', 'ai_generated'] -> Real=0, ai_generated=1

    image_paths = []
    labels = []

    for class_idx, class_name in enumerate(temp_ds.classes):
        class_dir = os.path.join(DATA_DIR, class_name)
        target_label = 1 if "ai" in class_name.lower() else 0
        print(f"Mapping class '{class_name}' to label {target_label}")

        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                image_paths.append(os.path.join(class_dir, fname))
                labels.append(target_label)

    X_deep = []
    X_hand = []
    y = []
    base_model_probs = []

    print(f"Found {len(image_paths)} images. Extracting features...")

    for path, label in tqdm(zip(image_paths, labels), total=len(image_paths)):
        try:
            img_pil = Image.open(path).convert("RGB")

            emb, probs = get_efficientnet_embedding_and_prob(model, transform, img_pil, device)
            hand = feature_extractor.extract_handcrafted_features(path)

            X_deep.append(emb)
            X_hand.append(hand)
            y.append(label)
            base_model_probs.append(probs[1]) # Prob of 'ai_generated'

        except Exception as e:
            print(f"Skipping {path}: {e}")

    return np.array(X_deep), np.array(X_hand), np.array(y), np.array(base_model_probs)

def train_ensemble():
    # --- V2 Model Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    # Use validation transform for consistency
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    X_deep, X_hand, y, base_probs = collect_data(model, transform, device)

    X_full = np.hstack([X_deep, X_hand])

    # Split: Train+Val (90%), Test (10% Locked Hold-out)
    X_train_val, X_test, y_train_val, y_test, r_train_val, r_test = train_test_split(
        X_full, y, base_probs, test_size=0.10, stratify=y, random_state=SEED
    )

    # --- XGBoost Training with 5-Fold CV ---
    params = {'objective': 'binary:logistic', 'eval_metric': 'logloss', 'seed': SEED}
    final_xgb = xgb.XGBClassifier(**params)
    final_xgb.fit(X_train_val, y_train_val)

    # --- Meta Learner (Stacking) ---
    # For simplicity, we'll train the meta-learner on the same data.
    # A more robust approach would use OOF predictions from XGBoost.
    xgb_preds = final_xgb.predict_proba(X_train_val)[:, 1]
    X_meta_train = np.vstack([r_train_val, xgb_preds]).T

    meta_clf = LogisticRegression()
    meta_clf.fit(X_meta_train, y_train_val)

    # --- Evaluation on Test Set ---
    xgb_test_preds = final_xgb.predict_proba(X_test)[:, 1]
    X_meta_test = np.vstack([r_test, xgb_test_preds]).T
    final_probs = meta_clf.predict_proba(X_meta_test)[:, 1]
    final_preds = (final_probs > 0.5).astype(int)

    test_acc = accuracy_score(y_test, final_preds)
    test_roc_auc = roc_auc_score(y_test, final_probs)

    print("\n--- V2 ENSEMBLE TEST RESULTS ---")
    print(f"Accuracy: {test_acc:.2%}")
    print(f"ROC AUC: {test_roc_auc:.4f}")
    print(classification_report(y_test, final_preds, target_names=['Real', 'ai_generated']))

    # --- Save V2 Models ---
    xgb_save_path = os.path.join(MODEL_SAVE_DIR, "ensemble_xgboost_v2.pkl")
    meta_save_path = os.path.join(MODEL_SAVE_DIR, "ensemble_meta_v2.pkl")

    with open(xgb_save_path, 'wb') as f:
        pickle.dump(final_xgb, f)
    with open(meta_save_path, 'wb') as f:
        pickle.dump(meta_clf, f)

    print(f"V2 Ensemble models saved: {xgb_save_path}, {meta_save_path}")

if __name__ == "__main__":
    train_ensemble()
