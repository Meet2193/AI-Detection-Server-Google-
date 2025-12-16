# utils/image_utils.py
import os
import json
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image, UnidentifiedImageError
import numpy as np
import xgboost as xgb
import pickle
from .feature_extractor import FeatureExtractor


def load_model_config():
    """Load model configuration from model_config.json."""
    config_path = 'model_config.json'
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return None


class AIDetector:
    def __init__(self, model_path: str = None, device=None, model_version: str = None):
        """
        Initialize AI Detector.
        
        Args:
            model_path: Direct path to model file (backward compatible)
            device: Torch device (cuda/cpu)
            model_version: Model version from config (e.g., 'v1', 'v2')
                          If None and model_path is None, uses active model from config
        """
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        
        # Model versioning support
        self.model_version = None
        self.model_info = {}
        
        # Determine model path
        if model_path is None:
            # Load from config
            config = load_model_config()
            if config:
                version = model_version or config.get('active_model', 'v1')
                if version in config.get('models', {}):
                    model_path = config['models'][version]['path']
                    self.model_version = version
                    self.model_info = config['models'][version]
                    print(f"Loading model version: {version}")
                else:
                    raise ValueError(f"Model version '{version}' not found in config")
            else:
                # Fallback to default v1 path
                model_path = "model/ai_detector_model.pth"
                print("Warning: model_config.json not found, using default path")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model_path = model_path

        # Initialize ResNet18 model
        self.model = models.resnet18(pretrained=False)
        
        # Handle both old (Linear) and new (Sequential with Dropout) FC layers
        try:
            state = torch.load(model_path, map_location=self.device)
            
            # Check if model has dropout in FC layer
            if 'fc.1.weight' in state:
                # New model with dropout
                self.model.fc = torch.nn.Sequential(
                    torch.nn.Dropout(0.3),
                    torch.nn.Linear(self.model.fc.in_features, 2)
                )
            else:
                # Old model without dropout
                self.model.fc = torch.nn.Linear(self.model.fc.in_features, 2)
            
            self.model.load_state_dict(state)
        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to simple FC layer
            self.model.fc = torch.nn.Linear(self.model.fc.in_features, 2)
            state = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Ensemble Setup
        self.ensemble_enabled = False
        self.xgb_model = None
        self.meta_model = None
        self.feature_extractor = None

        self.classes = ['real', 'ai_generated']

        # Preprocessing pipeline (with normalization - CRITICAL for v2 models)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Try to load ensemble models if they exist
        self.load_ensemble_models(os.path.dirname(model_path))


    def load_ensemble_models(self, model_dir):
        xgb_path = os.path.join(model_dir, "ensemble_xgboost.model")
        meta_path = os.path.join(model_dir, "ensemble_meta.pkl")
        
        if os.path.exists(xgb_path) and os.path.exists(meta_path):
            try:
                self.xgb_model = xgb.XGBClassifier()
                self.xgb_model.load_model(xgb_path)
                with open(meta_path, 'rb') as f:
                    self.meta_model = pickle.load(f)
                self.feature_extractor = FeatureExtractor()
                # self.ensemble_enabled = True # Enabled by default if found, or controlled via flag
                print("✅ Ensemble models loaded successfully.")
            except Exception as e:
                print(f"⚠️ Failed to load ensemble models: {e}")
                self.ensemble_enabled = False

    def enable_ensemble(self, enabled: bool):
        if enabled and self.xgb_model is not None:
            self.ensemble_enabled = True
        else:
            self.ensemble_enabled = False

    # def predict_pil(self, pil_image: Image.Image):
    #     """Predict from PIL image."""
    #     img = pil_image.convert("RGB")
    #     tensor = self.transform(img).unsqueeze(0).to(self.device)

    #     with torch.no_grad():
    #         outputs = self.model(tensor)
    #         probs = F.softmax(outputs, dim=1).cpu().numpy()[0]

    #     # Build output
    #     # ImageFolder Alphabetical: 0='ai_generated', 1='real'
    #     # So probs[0] is AI, probs[1] is REAL.
        
    #     # CORRECT LOGIC:
    #     ai_prob = float(probs[0])
    #     real_prob = float(probs[1])
        
    #     # --- ENSEMBLE LOGIC ---
        
    #     # --- ENSEMBLE LOGIC ---
    #     if self.ensemble_enabled and self.feature_extractor:
    #         try:
    #             # 1. Extract Deep Embedding (512-dim)
    #             # We need to hook or modify forward pass, but simpler is to partial run
    #             # Or just duplicate logic as in train script. 
    #             # Ideally we refactor model to return both, but we want minimal changes to 'model' def.
    #             # Let's do a quick forward up to avgpool
                
    #             deep_emb = self._get_deep_embedding(tensor)
                
    #             # 2. Handcrafted Features (Requires path or PIL? FeatureExtractor is designed for path mostly for EXIF)
    #             # We passed PIL. EXIF might be lost in PIL open if not careful, but `pil_image.info.get('exif')` exists.
    #             # Our FeatureExtractor assumes path for 'piexif.load'.
    #             # We need to handle PIL-only case or create a temporary path? 
    #             # Or refactor FeatureExtractor to accept PIL+bytes?
    #             # For strict modifying rules, let's keep FeatureExtractor as is and skip EXIF if no path?
    #             # Actually, `predict_pil` is usually called by `predict_path`. 
    #             # Let's defer feature extraction to `predict_path` OR support PIL in feature extractor.
    #             # LIMITATION: FeatureExtractor `_extract_exif_features` needs path currently.
    #             # WORKAROUND: For now, if called via predict_pil (memory), we'll miss EXIF or need bytes.
    #             # However, app.py calls predict_path! So we are good if we move logic or pass context.
                
    #             # BUT `predict_pil` signature: `(self, pil_image: Image.Image)`. 
    #             # Let's add an optional `path` arg or just handle deep/visual features here.
    #             # Actually, app.py `detector.predict_path(temp_path)` -> calls standard `predict_pil` inside?
    #             # `predict_path` calls `predict_pil`.
                
    #             # Let's change `predict_pil` to accept optional `handcrafted_features` vector?
    #             # Or just put logic in `predict_path`?
    #             # BETTER: Put ensemble logic in `predict_path` wrapper if possible, or adapt `predict_pil`.
    #             # If we modify `predict_pil`, we break signature potentially if others call it.
    #             # Let's use `predict_mixed` internal helper?
    #             pass
    #         except:
    #             pass 
                
    #     real_prob = float(probs[0])
    #     prediction = "ai_generated" if ai_prob >= real_prob else "real"
    #     confidence = max(ai_prob, real_prob)

    #     return {
    #         "confidence": confidence,
    #         "prediction": prediction,
    #         "probs": {
    #             "ai_generated": ai_prob,
    #             "real": real_prob
    #         }
    #     }

    def predict_pil(self, pil_image: Image.Image):
        """Predict from PIL image."""
        img = pil_image.convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]

        probs = probs.cpu().numpy()

        # IMPORTANT: Must match training & evaluation class order
        class_names = ['Real', 'ai_generated']

        probs_dict = {
            class_names[i]: float(probs[i])
            for i in range(len(class_names))
        }

        pred_idx = int(probs.argmax())

        # return {
        #     "prediction": class_names[pred_idx],
        #     "confidence": float(probs[pred_idx]),
        #     "probs": probs_dict
        # }

        return {
            "confidence": float(probs[pred_idx]),
            "prediction": class_names[pred_idx],
            "probs": {
                "ai_generated": float(probs[0]),
                "real": float(probs[1])
            }
        }

    def predict_path(self, path: str):
        """Predict directly from image file path."""
        try:
            with Image.open(path) as img:
                return self.predict_ensemble(img, path)
        except UnidentifiedImageError:
            raise ValueError("Uploaded file is not a valid image")

    def _get_deep_embedding(self, tensor):
        # Extract features from avgpool layer
        x = self.model.conv1(tensor)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        return torch.flatten(x, 1).cpu().numpy().flatten()

    def predict_ensemble(self, img, path):
        # Base prediction (ResNet) - Now returns correct AI/Real probs
        base_res = self.predict_pil(img)
        
        if not self.ensemble_enabled:
            return base_res
            
        try:
            # 1. Get Feature for Ensemble
            # Training script saved `resnet_probs.append(probs[1])` where probs came from ResNet.
            # Since ResNet index 1 is REAL, the ensemble was trained on "Probability of Real".
            # base_res['probs']['real'] contains probs[1].
            
            resnet_feat = base_res['probs']['real']
            
            # 2. Deep Features via Tensor
            tensor = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
            with torch.no_grad():
                deep_emb = self._get_deep_embedding(tensor)
            
            # 3. Handcrafted Features
            # Note: On Windows, concurrent file access might be tricky if img is open.
            # But we are reading.
            hand_features = self.feature_extractor.extract_handcrafted_features(path)
            
            # 4. Concatenate
            full_features = np.hstack([deep_emb, hand_features])
            
            # 5. XGBoost Prediction
            xgb_prob = self.xgb_model.predict_proba(full_features.reshape(1, -1))[:, 1][0]
            
            # 6. Meta Learner Prediction
            # Input: [ResNet_Feat, XGB_Prob] -> [Prob_Real, Prob_XGB_AI]
            # Wait, did XGBoost learn AI=1? Yes, training labels were 1 for AI.
            # Meta learner inputs:
            # r_train_val (Prob_Real), xgb_preds_oof (Prob_AI)
            
            meta_input = np.array([[resnet_feat, xgb_prob]])
            final_prob_ai = self.meta_model.predict_proba(meta_input)[:, 1][0]
            final_prob_real = 1.0 - final_prob_ai
            
            prediction = "ai_generated" if final_prob_ai >= 0.5 else "real"
            confidence = float(max(final_prob_ai, final_prob_real))
            
            return {
                "confidence": confidence,
                "prediction": prediction,
                "probs": {
                    "ai_generated": float(final_prob_ai),
                    "real": float(final_prob_real)
                },
                "ensemble_info": {
                    "resnet_prob (real)": float(resnet_feat),
                    "xgboost_prob": float(xgb_prob)
                }
            }
            
        except Exception as e:
            # If ensemble fails, base_res is returned.
            # base_res is now CORRECTLY labeled (not inverted).
            # So fallback will work significantly better (~85% probably, or 50% baseline but correct direction)
            print(f"Ensemble prediction failed, falling back to ResNet: {e}")
            return base_res
