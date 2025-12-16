# utils/augmentation.py
"""
Data augmentation utilities for AI-generated image detection.
Includes JPEG compression artifacts and noise injection to improve robustness.
"""

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
from PIL import Image
import io
import random
import numpy as np


class JPEGCompression:
    """Apply JPEG compression with random quality to simulate real-world artifacts."""
    
    def __init__(self, quality_range=(75, 100)):
        self.quality_range = quality_range
    
    def __call__(self, img):
        """
        Args:
            img: PIL Image
        Returns:
            PIL Image with JPEG compression applied
        """
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')


class GaussianNoise:
    """Add Gaussian noise to image to improve robustness."""
    
    def __init__(self, mean=0.0, std=0.02):
        self.mean = mean
        self.std = std
    
    def __call__(self, tensor):
        """
        Args:
            tensor: Torch tensor (C, H, W) in range [0, 1]
        Returns:
            Noisy tensor
        """
        if random.random() < 0.5:  # Apply 50% of the time
            noise = torch.randn_like(tensor) * self.std + self.mean
            return torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor


class RandomBlur:
    """Apply random Gaussian blur."""
    
    def __init__(self, kernel_size=5, sigma_range=(0.1, 2.0)):
        self.kernel_size = kernel_size
        self.sigma_range = sigma_range
    
    def __call__(self, img):
        """
        Args:
            img: PIL Image
        Returns:
            Blurred PIL Image
        """
        if random.random() < 0.3:  # Apply 30% of the time
            sigma = random.uniform(*self.sigma_range)
            return F.gaussian_blur(img, self.kernel_size, sigma)
        return img


def get_train_transforms(image_size=224):
    """
    Get training transforms with strong augmentation.
    
    Args:
        image_size: Target image size (default: 224 for ResNet)
    
    Returns:
        torchvision.transforms.Compose object
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        
        # Geometric augmentations
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        
        # Color augmentations
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        
        # JPEG compression artifacts (critical for AI detection)
        JPEGCompression(quality_range=(75, 100)),
        
        # Random blur
        RandomBlur(kernel_size=5, sigma_range=(0.1, 2.0)),
        
        # Convert to tensor
        transforms.ToTensor(),
        
        # Add Gaussian noise
        GaussianNoise(mean=0.0, std=0.02),
        
        # Normalize with ImageNet statistics (CRITICAL: must match inference)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_val_transforms(image_size=224):
    """
    Get validation/test transforms with minimal augmentation.
    
    Args:
        image_size: Target image size (default: 224 for ResNet)
    
    Returns:
        torchvision.transforms.Compose object
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        
        # Normalize with ImageNet statistics (CRITICAL: must match training)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_inference_transforms(image_size=224):
    """
    Get inference transforms (same as validation).
    
    Args:
        image_size: Target image size (default: 224 for ResNet)
    
    Returns:
        torchvision.transforms.Compose object
    """
    return get_val_transforms(image_size)
