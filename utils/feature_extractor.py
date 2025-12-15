import cv2
import numpy as np
import piexif
from PIL import Image
import os
from scipy.fftpack import dct

class FeatureExtractor:
    def __init__(self):
        pass

    def extract_handcrafted_features(self, image_path):
        """
        Extracts a combined vector of handcrafted features:
        - DCT coefficients statistics
        - Color statistics (YCbCr, HSV)
        - Residual noise statistics
        - EXIF metadata presence
        """
        features = []
        
        try:
            # Open with PIL for generic info & EXIF
            img_pil = Image.open(image_path)
            img_pil = img_pil.convert('RGB')
            
            # 1. EXIF Metadata analysis
            exif_feat = self._extract_exif_features(image_path)
            features.extend(exif_feat)

            # Convert to numpy/cv2 format for signal processing
            img_cv = np.array(img_pil) 
            img_cv = img_cv[:, :, ::-1].copy() # RGB to BGR for cv2
            
            # 2. Color Statistics
            color_feat = self._extract_color_stats(img_cv)
            features.extend(color_feat)
            
            # 3. Frequency Analysis (DCT)
            img_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            dct_feat = self._extract_dct_features(img_gray)
            features.extend(dct_feat)
            
            # 4. Noise Artifacts
            noise_feat = self._extract_noise_features(img_cv)
            features.extend(noise_feat)
            
        except Exception as e:
            print(f"Error extracting features for {image_path}: {e}")
            # Return zeros if failure (should ideally handle better in prod)
            # Length estimate: EXIF(5) + Color(18) + DCT(4) + Noise(4) = ~31 dims
            # We'll fail safely or re-raise depending on pipeline. 
            # For now re-raise so training script knows.
            raise e

        return np.array(features, dtype=np.float32)

    def _extract_exif_features(self, image_path):
        # Basic EXIF presence checks
        try:
            # piexif.load expects filename or bytes
            exif_dict = piexif.load(image_path)
            # Check for common tags (Software, Make, Model)
            has_0th = 1 if exif_dict.get("0th") else 0
            has_exif = 1 if exif_dict.get("Exif") else 0
            has_gps = 1 if exif_dict.get("GPS") else 0
            
            # Software tag often reveals editing or generation
            # Tag 305 is 'Software' in 0th IFD
            software_tag = exif_dict.get("0th", {}).get(305, b"").decode('utf-8', 'ignore').lower()
            known_gen_tools = ['adobe', 'gimp', 'photoshop', 'stable', 'midjourney', 'dall-e']
            is_edited = 1 if any(t in software_tag for t in known_gen_tools) else 0
            
            return [has_0th, has_exif, has_gps, is_edited]
        except:
            return [0, 0, 0, 0]

    def _extract_color_stats(self, img_bgr):
        # YCbCr stats
        img_ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        
        # HSV stats
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        
        feat = []
        # Mean, Std, Skew for each channel
        # 3 channels YCbCr + 3 channels HSV = 6 channels
        
        for img in [img_ycbcr, img_hsv]:
            for i in range(3):
                channel = img[:,:,i].flatten()
                feat.append(np.mean(channel))
                feat.append(np.std(channel))
                # Simple skewness approx or just mean/std is often enough for simple models
                # Let's stick to mean/std/max/min to be robust
                # feat.append(stats.skew(channel)) # requires scipy.stats, let's keep dependencies low if possible
                # But we have scipy for dct? Yes.
                
        return feat

    def _extract_dct_features(self, img_gray):
        # Resize to fixed small size for DCT stability
        img_small = cv2.resize(img_gray, (32, 32)) 
        img_float = np.float32(img_small) / 255.0
        
        # 2D DCT
        dct_coeffs = cv2.dct(img_float)
        
        # Extract stats from specific frequency bands
        # Top-left is low freq, Bottom-right is high freq
        # We can take simply log variance of rows/cols or zigzag
        
        flat = dct_coeffs.flatten()
        # Sort by magnitude (ignoring DC component) to see energy distribution
        flat_abs = np.abs(flat)
        flat_abs[0] = 0 # zero out DC
        
        mean_energy = np.mean(flat_abs)
        var_energy = np.var(flat_abs)
        max_energy = np.max(flat_abs)
        
        # Ratio of high freq energy
        high_freq_energy = np.sum(flat_abs[512:]) # latter half
        total_energy = np.sum(flat_abs) + 1e-9
        ratio = high_freq_energy / total_energy
        
        return [mean_energy, var_energy, max_energy, ratio]

    def _extract_noise_features(self, img_bgr):
        # Simple residual noise analysis
        # Blur the image and subtract from original to estimate noise
        blurred = cv2.GaussianBlur(img_bgr, (3, 3), 0)
        residual = cv2.absdiff(img_bgr, blurred)
        gray_res = cv2.cvtColor(residual, cv2.COLOR_BGR2GRAY)
        
        mean_noise = np.mean(gray_res)
        std_noise = np.std(gray_res)
        max_noise = np.max(gray_res)
        
        return [mean_noise, std_noise, max_noise]
