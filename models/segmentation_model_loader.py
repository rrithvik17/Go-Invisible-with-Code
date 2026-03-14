import torch
from torchvision import models, transforms
import mediapipe as mp
import os

class SegmentationModelLoader:
    """
    Handles loading and configuration of segmentation models.
    Supports MediaPipe (lightweight/fast) and DeepLabV3 (high accuracy).
    """
    def __init__(self, model_type="mediapipe"):
        self.model_type = model_type
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_mediapipe(self, model_selection=1):
        """Loads MediaPipe Selfie Segmentation."""
        mp_selfie = mp.solutions.selfie_segmentation
        return mp_selfie.SelfieSegmentation(model_selection=model_selection)

    def load_deeplabv3(self):
        """Loads DeepLabV3 with ResNet50 backbone from Torchvision."""
        # Using pretrained model for high-quality human segmentation
        model = models.segmentation.deeplabv3_resnet50(pretrained=True).eval().to(self.device)
        
        # Standard COCO normalization
        preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        return model, preprocess, self.device
