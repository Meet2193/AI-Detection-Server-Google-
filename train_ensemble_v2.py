# train_ensemble_v2.py
import os
import torch
import torch.nn as nn
import numpy as np
import xgboost as xgb
import pickle
import copy
from tqdm import tqdm
from glob import glob
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image

# Custom Feature Extractor for Handcrafted features
from utils.feature_extractor import FeatureExtractor

# --- Configuration ---
BASE_DATA_DIR = "dataset_v2"
MODEL_PATH = "model/model_v2.pth"
MODEL_SAVE_DIR = "model"
SEED = 42

# Set Random Seeds
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- Base Model Training (Logic from train_v2.py) ---
def train_base_model_if_needed(model_path, data_dir):
    """
    Trains the base EfficientNet-B0 model if it doesn't exist.
    """
    if os.path.exists(model_path):
        print(f"✅ Base model '{model_path}' already exists. Skipping training.")
        return

    print(f"⚠️ Base model not found. Starting training for '{model_path}'...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in ['train', 'val']}
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=32, shuffle=True, num_workers=2) for x in ['train', 'val']}

    model = models.efficientnet_b0(pretrained=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(image_datasets['train'].classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.1, verbose=True)

    EPOCHS = 2
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(EPOCHS):
        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            running_loss, running_corrects = 0.0, 0

            for inputs, labels in tqdm(dataloaders[phase], desc=f"Epoch {epoch+1}/{EPOCHS} [{phase}]"):
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val':
                scheduler.step(epoch_loss)
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_wts)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"✅ Base model trained and saved to '{model_path}'")


# --- Ensemble Feature Extraction and Training ---

def get_efficientnet_embedding_and_prob(model, transform, img_pil, device):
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

    image_paths = glob(os.path.join(BASE_DATA_DIR, "train", "**", "*.jpg"), recursive=True)
    labels = [1 if "ai_generated" in p else 0 for p in image_paths]

    X_deep, X_hand, y, base_model_probs = [], [], [], []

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

def main():
    # Step 1: Train the base model if it doesn't exist
    train_base_model_if_needed(MODEL_PATH, BASE_DATA_DIR)

    # Step 2: Proceed with ensemble training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    X_deep, X_hand, y, base_probs = collect_data(model, transform, device)

    X_full = np.hstack([X_deep, X_hand])

    X_train_val, X_test, y_train_val, y_test, r_train_val, r_test = train_test_split(
        X_full, y, base_probs, test_size=0.10, stratify=y, random_state=SEED
    )

    params = {'objective': 'binary:logistic', 'eval_metric': 'logloss', 'seed': SEED}
    final_xgb = xgb.XGBClassifier(**params)
    final_xgb.fit(X_train_val, y_train_val)

    xgb_preds = final_xgb.predict_proba(X_train_val)[:, 1]
    X_meta_train = np.vstack([r_train_val, xgb_preds]).T

    meta_clf = LogisticRegression()
    meta_clf.fit(X_meta_train, y_train_val)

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

    xgb_save_path = os.path.join(MODEL_SAVE_DIR, "ensemble_xgboost_v2.pkl")
    meta_save_path = os.path.join(MODEL_SAVE_DIR, "ensemble_meta_v2.pkl")

    with open(xgb_save_path, 'wb') as f:
        pickle.dump(final_xgb, f)
    with open(meta_save_path, 'wb') as f:
        pickle.dump(meta_clf, f)

    print(f"V2 Ensemble models saved: {xgb_save_path}, {meta_save_path}")

if __name__ == "__main__":
    main()
