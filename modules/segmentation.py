import cv2
import numpy as np
import torch
from models.segmentation_model_loader import SegmentationModelLoader
from utils.image_utils import smooth_mask

class SegmentationHandler:
    """
    Manages the segmentation process using selected models.
    Supports real-time background removal and mask generation.
    """
    def __init__(self, model_type="mediapipe", confidence=0.5):
        self.model_type = model_type
        self.confidence = confidence
        self.loader = SegmentationModelLoader(model_type)
        
        if model_type == "mediapipe":
            self.segmentor = self.loader.load_mediapipe()
        elif model_type == "deeplabv3":
            self.model, self.preprocess, self.device = self.loader.load_deeplabv3()

    def get_mask(self, frame):
        """
        Processes a frame and returns a binary segmentation mask.
        Optimized for MediaPipe Selfie Segmentation.
        """
        if self.model_type == "mediapipe":
            # Direct processing with RGB conversion
            results = self.segmentor.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.segmentation_mask is not None:
                # Vectorized thresholding
                mask = (results.segmentation_mask > self.confidence).astype(np.uint8) * 255
                return mask
        
        elif self.model_type == "deeplabv3":
            input_tensor = self.preprocess(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(input_tensor)['out'][0]
            output_predictions = output.argmax(0).byte().cpu().numpy()
            mask = (output_predictions == 15).astype(np.uint8) * 255
            return cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        
        return None

    def smooth_mask(self, mask, iterations=1):
        """
        Lightweight mask smoothing using Gaussian blur.
        """
        if mask is None:
            return None
        return cv2.GaussianBlur(mask, (5, 5), 0)
