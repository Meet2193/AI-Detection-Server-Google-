# utils/image_utils_v2.py
import os
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image, UnidentifiedImageError
import numpy as np
import xgboost as xgb
import pickle
from .feature_extractor import FeatureExtractor

class AIDetectorV2:
    def __init__(self, model_path: str, xgb_model_path: str, meta_model_path: str, device=None):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        # Initialize EfficientNet-B0 model
        self.model = models.efficientnet_b0(pretrained=False)
        self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, 2)

        # Ensemble Setup
        self.ensemble_enabled = False
        self.xgb_model = None
        self.meta_model = None
        self.feature_extractor = None

        # Load trained model weights safely
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.classes = ['Real', 'ai_generated'] # Based on dataset_v2 ImageFolder

        # Preprocessing pipeline (same as validation transform in training)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Load V2 ensemble models
        self.load_ensemble_models(xgb_model_path, meta_model_path)

    def load_ensemble_models(self, xgb_path, meta_path):
        if os.path.exists(xgb_path) and os.path.exists(meta_path):
            try:
                with open(xgb_path, 'rb') as f:
                    self.xgb_model = pickle.load(f)
                with open(meta_path, 'rb') as f:
                    self.meta_model = pickle.load(f)

                self.feature_extractor = FeatureExtractor()
                print("✅ V2 Ensemble models loaded successfully.")
            except Exception as e:
                print(f"⚠️ Failed to load V2 ensemble models: {e}")
                self.ensemble_enabled = False
        else:
            print("⚠️ Ensemble model files not found.")

    def enable_ensemble(self, enabled: bool):
        if enabled and self.xgb_model is not None and self.meta_model is not None:
            self.ensemble_enabled = True
        else:
            self.ensemble_enabled = False

    def _get_effnet_embedding(self, tensor):
        # Extract features from avgpool layer of EfficientNet
        with torch.no_grad():
            features = self.model.features(tensor)
            embedding = self.model.avgpool(features)
            return torch.flatten(embedding, 1).cpu().numpy().flatten()

    def predict_pil(self, pil_image: Image.Image):
        """Predict from PIL image using the base EfficientNet model."""
        img = pil_image.convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1).cpu().numpy()[0]

        # Class order: ['Real', 'ai_generated'] -> probs[0]=Real, probs[1]=AI
        real_prob = float(probs[0])
        ai_prob = float(probs[1])

        prediction = "ai_generated" if ai_prob >= real_prob else "Real"
        confidence = max(ai_prob, real_prob)

        return {
            "confidence": confidence,
            "prediction": prediction,
            "probs": {
                "ai_generated": ai_prob,
                "Real": real_prob
            }
        }

    def predict_path(self, path: str):
        """Predict directly from image file path, using ensemble if enabled."""
        try:
            with Image.open(path) as img:
                return self.predict_ensemble(img, path)
        except UnidentifiedImageError:
            raise ValueError("Uploaded file is not a valid image")

    def predict_ensemble(self, img, path):
        # Get base prediction from EfficientNet
        tensor = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            base_outputs = self.model(tensor)
            base_probs = F.softmax(base_outputs, dim=1).cpu().numpy()[0]

        # Base model probability for 'ai_generated' (class index 1)
        base_ai_prob = float(base_probs[1])

        base_res = {
            "prediction": "ai_generated" if base_ai_prob >= 0.5 else "Real",
            "confidence": max(base_ai_prob, 1.0 - base_ai_prob),
            "probs": {"ai_generated": base_ai_prob, "Real": 1.0 - base_ai_prob}
        }

        if not self.ensemble_enabled:
            return base_res

        try:
            # 1. Deep Features from EfficientNet
            deep_emb = self._get_effnet_embedding(tensor)

            # 2. Handcrafted Features
            hand_features = self.feature_extractor.extract_handcrafted_features(path)

            # 3. Concatenate for XGBoost
            full_features = np.hstack([deep_emb, hand_features])

            # 4. XGBoost Prediction
            xgb_prob = self.xgb_model.predict_proba(full_features.reshape(1, -1))[:, 1][0]

            # 5. Meta Learner Prediction
            meta_input = np.array([[base_ai_prob, xgb_prob]])
            final_prob_ai = self.meta_model.predict_proba(meta_input)[:, 1][0]
            final_prob_real = 1.0 - final_prob_ai

            prediction = "ai_generated" if final_prob_ai >= 0.5 else "Real"
            confidence = float(max(final_prob_ai, final_prob_real))

            return {
                "confidence": confidence,
                "prediction": prediction,
                "probs": {
                    "ai_generated": float(final_prob_ai),
                    "Real": float(final_prob_real)
                },
                "ensemble_info": {
                    "base_model_prob (ai)": float(base_ai_prob),
                    "xgboost_prob (ai)": float(xgb_prob)
                }
            }

        except Exception as e:
            print(f"Ensemble V2 prediction failed, falling back to base model: {e}")
            return base_res
