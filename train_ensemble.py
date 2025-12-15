import os
import torch
import torch.nn as nn
import numpy as np
import xgboost as xgb
import cv2
import pickle
from tqdm import tqdm
from glob import glob
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

# Imports from existing codebase
from utils.image_utils import AIDetector
from utils.feature_extractor import FeatureExtractor

# Initial Configuration
DATA_DIR = "dataset/train"
MODEL_SAVE_DIR = "model"
SEED = 42

# Set Random Seeds
np.random.seed(SEED)
torch.manual_seed(SEED)

def get_resnet_embedding_and_prob(detector, img_tensor):
    """
    Runs the image through ResNet18 and returns:
    1. Embedding (512-dim vector from avgpool)
    2. Probability of 'AI' class
    """
    model = detector.model
    device = detector.device
    
    img_tensor = img_tensor.to(device)
    
    with torch.no_grad():
        # We need to replicate the ResNet forward pass to intercept the embedding
        # ResNet18 structure:
        x = model.conv1(img_tensor)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)

        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)

        x = model.avgpool(x)
        embedding = torch.flatten(x, 1) # 512-dim
        
        logits = model.fc(embedding)
        probs = torch.nn.functional.softmax(logits, dim=1)
        
    # Assuming index 1 is AI (check AIDetector.classes)
    # AIDetector classes: ['real', 'ai_generated'] (alphabetical logic usually, but let's verify)
    # The default ImageFolder classes are sorted alphabetically. AI_generated vs real.
    # 'ai' vs 'real' -> 'ai' is index 0?
    # Let's check dataset folder names for certainty. 
    # But usually standard is 1=Positive.
    
    return embedding.cpu().numpy().flatten(), probs.cpu().numpy().flatten()

def collect_data():
    print("Initializing Feature Extraction...")
    
    # Load existing detector
    detector = AIDetector("model/ai_detector_model.pth")
    feature_extractor = FeatureExtractor()
    
    # Verify classes
    # If using ImageFolder logic:
    temp_ds = datasets.ImageFolder(DATA_DIR)
    print(f"Classes detected: {temp_ds.classes}")
    # 'ai' likely 0, 'real' likely 1 if folders are named 'ai' and 'real'. 
    # But we want 'ai' to be consistent. 
    # Let's collect data and we will map class index to name manually.
    
    image_paths = []
    labels = []
    
    for class_idx, class_name in enumerate(temp_ds.classes):
        class_dir = os.path.join(DATA_DIR, class_name)
        
        # Explicitly map: ai_generated -> 1, real -> 0
        target_label = 1 if "ai" in class_name.lower() else 0
        print(f"Mapping class '{class_name}' to label {target_label}")

        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                image_paths.append(os.path.join(class_dir, fname))
                labels.append(target_label)
                
    X_deep = []
    X_hand = []
    y = []
    resnet_probs = [] # score for class 1
    
    print(f"Found {len(image_paths)} images. extracting features...")
    
    for path, label in tqdm(zip(image_paths, labels), total=len(image_paths)):
        try:
            # 1. Image Load & Preprocess for ResNet
            # AIDetector.predict_path uses PIL
            from PIL import Image
            img_pil = Image.open(path).convert("RGB")
            # Transform
            img_tensor = detector.transform(img_pil).unsqueeze(0)
            
            # 2. Get Deep Features + Prob
            emb, probs = get_resnet_embedding_and_prob(detector, img_tensor)
            
            # 3. Get Handcrafted Features
            hand = feature_extractor.extract_handcrafted_features(path)
            
            X_deep.append(emb)
            X_hand.append(hand)
            y.append(label)
            resnet_probs.append(probs[1]) # Save prob[1] assuming binary
            
        except Exception as e:
            print(f"Skipping {path}: {e}")
            
    return np.array(X_deep), np.array(X_hand), np.array(y), np.array(resnet_probs), temp_ds.classes

def train_ensemble():
    X_deep, X_hand, y, resnet_probs, classes = collect_data()
    
    # Fuse features
    # X_full = [Deep (512) + Handcrafted (~30)]
    X_full = np.hstack([X_deep, X_hand])
    
    print(f"Feature Vector Shape: {X_full.shape}")
    
    # Split: Train+Val (90%), Test (10% Locked Hold-out)
    X_train_val, X_test, y_train_val, y_test, r_train_val, r_test = train_test_split(
        X_full, y, resnet_probs, test_size=0.10, stratify=y, random_state=SEED
    )
    
    print(f"Train samples: {len(y_train_val)}, Test samples: {len(y_test)}")
    
    # 5-Fold CV for XGBoost validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    xgb_preds_oof = np.zeros(len(y_train_val))
    
    # XGBoost Hyperparams (Lightweight)
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 4,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'n_jobs': -1,
        'use_label_encoder': False,
        'seed': SEED
    }
    
    accuracies = []
    aucs = []
    
    print("Starting 5-Fold CV for XGBoost...")
    
    for train_ix, val_ix in skf.split(X_train_val, y_train_val):
        X_t, X_v = X_train_val[train_ix], X_train_val[val_ix]
        y_t, y_v = y_train_val[train_ix], y_train_val[val_ix]
        
        clf = xgb.XGBClassifier(**params)
        clf.fit(X_t, y_t)
        
        preds = clf.predict_proba(X_v)[:, 1]
        xgb_preds_oof[val_ix] = preds
        
        acc = accuracy_score(y_v, (preds > 0.5).astype(int))
        auc = roc_auc_score(y_v, preds)
        accuracies.append(acc)
        aucs.append(auc)
        
    print(f"CV Average Accuracy: {np.mean(accuracies):.2%}")
    print(f"CV Average AUC: {np.mean(aucs):.4f}")
    
    # --- Final Training on All Train Data ---
    final_xgb = xgb.XGBClassifier(**params)
    final_xgb.fit(X_train_val, y_train_val)
    
    # Get XGB predictions on Test set
    xgb_test_preds = final_xgb.predict_proba(X_test)[:, 1]
    
    # --- Meta Learner (Stacking) ---
    # Input: [ResNet_Prob, XGB_Prob]
    # Train Meta Learner on OOF predictions to avoid bias
    # X_meta_train = Stack of (ResNet_Prob_Train_Val, XGB_Prob_OOF)
    
    X_meta_train = np.vstack([r_train_val, xgb_preds_oof]).T
    meta_clf = LogisticRegression()
    meta_clf.fit(X_meta_train, y_train_val)
    
    # Evaluate Ensemble on Locked Test Set
    X_meta_test = np.vstack([r_test, xgb_test_preds]).T
    final_probs = meta_clf.predict_proba(X_meta_test)[:, 1]
    final_preds = (final_probs > 0.5).astype(int)
    
    test_acc = accuracy_score(y_test, final_preds)
    test_auc = roc_auc_score(y_test, final_probs)
    
    print("\n-------------------------------------------")
    print(f"FINAL ENSEMBLE TEST RESULTS (Held-out 10%)")
    print(f"Accuracy: {test_acc:.2%}")
    print(f"AUC:      {test_auc:.4f}")
    print("-------------------------------------------")
    print(classification_report(y_test, final_preds, target_names=classes))
    
    # Save Models
    xgb_save_path = os.path.join(MODEL_SAVE_DIR, "ensemble_xgboost.model")
    meta_save_path = os.path.join(MODEL_SAVE_DIR, "ensemble_meta.pkl")
    
    final_xgb.save_model(xgb_save_path)
    with open(meta_save_path, 'wb') as f:
        pickle.dump(meta_clf, f)
        
    print(f"Models saved: {xgb_save_path}, {meta_save_path}")

if __name__ == "__main__":
    train_ensemble()
