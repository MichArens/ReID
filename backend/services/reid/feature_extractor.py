"""
Feature Extractor - OSNet-AIN model for ReID embeddings
"""
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import torchreid
import logging

from services.reid.constants import DEVICE

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extracts ReID features using OSNet-AIN model."""
    
    def __init__(self):
        self.device = DEVICE
        logger.info(f"Loading OSNet-AIN on {self.device}...")
        
        self.model = torchreid.models.build_model(
            name='osnet_ain_x1_0',
            num_classes=1000,
            pretrained=True
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.preprocess = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.preprocess_erasing = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=1.0, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),
        ])
    
    def get_embedding(self, img_array: np.ndarray, use_erasing: bool = False) -> np.ndarray:
        """
        Extract normalized ReID feature vector.
        
        Args:
            img_array: BGR image array (OpenCV format)
            use_erasing: Whether to apply random erasing augmentation
            
        Returns:
            Normalized 512-dimensional feature vector
        """
        pil_img = Image.fromarray(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB))
        pipeline = self.preprocess_erasing if use_erasing else self.preprocess
        tensor = pipeline(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            feature = self.model(tensor)
        return F.normalize(feature, p=2, dim=1).cpu().numpy()[0]

