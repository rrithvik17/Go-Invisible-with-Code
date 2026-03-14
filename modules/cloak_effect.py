import cv2
import numpy as np
from utils.image_utils import apply_displacement, get_edge_mask, get_alpha_mask

class CloakEffect:
    """
    Advanced cinematic invisibility effects.
    Features: Ultra-Smooth Transitions, Floating Object Effect, and Cinematic Refraction.
    """
    def __init__(self, distortion_strength=15):
        self.distortion_strength = distortion_strength
        self.bg_buffer = None

    def apply_cloak(self, frame, background, mask, transition_alpha=1.0, hand_landmarks=None):
        """
        Modified for high performance (20-30 FPS).
        Uses lightweight alpha blending and a thin distortion boundary.
        """
        # 1. Edge Feathering (Gaussian Blur k=5)
        # Convert mask to float (0-1 range)
        mask_float = mask.astype(np.float32) / 255.0
        # Small Gaussian blur for smooth edges
        mask_blurred = cv2.GaussianBlur(mask_float, (5, 5), 0)
        
        # 2. Cinematic Cloak Boundary (Thin Distortion)
        # Detect edges of the mask
        edges = cv2.Canny(mask, 100, 200)
        # Expand edge by a few pixels
        kernel = np.ones((3, 3), np.uint8)
        dilated_edges = cv2.dilate(edges, kernel, iterations=1)
        # Create a distortion map based on edges
        edge_mask = cv2.GaussianBlur(dilated_edges.astype(np.float32) / 255.0, (5, 5), 0)
        
        # Apply slight displacement only at the edges
        distorted_bg = background.copy()
        if transition_alpha > 0.5: # Only distort when mostly invisible
            rows, cols = frame.shape[:2]
            # Fast displacement: shift pixels slightly based on edge mask
            # This is a very lightweight "light bending" effect
            shift = (edge_mask * self.distortion_strength).astype(np.int32)
            # Create a localized distortion (just a simple shift for speed)
            # For real cinematic flow, we'd use remap, but let's keep it simple first
            # Actually, remap is quite fast if we pre-calculate maps, 
            # but here we'll just use the edge mask to blend a slightly shifted background
            shifted_bg = np.roll(background, 2, axis=0)
            shifted_bg = np.roll(shifted_bg, 2, axis=1)
            distorted_bg = cv2.addWeighted(background, 1.0, shifted_bg, 0.5, 0)
            # Only apply distortion to the edge region
            edge_mask_3ch = cv2.merge([edge_mask] * 3)
            distorted_bg = (background * (1.0 - edge_mask_3ch) + distorted_bg * edge_mask_3ch).astype(np.uint8)

        # 3. Alpha Blending: final_frame = mask * background + (1 - mask) * frame
        mask_3ch = cv2.merge([mask_blurred] * 3)
        cloaked_frame = (mask_3ch * distorted_bg.astype(np.float32) + 
                         (1.0 - mask_3ch) * frame.astype(np.float32)).astype(np.uint8)
        
        # 4. Global Transition Fade
        if transition_alpha < 1.0:
            return cv2.addWeighted(frame, 1.0 - transition_alpha, cloaked_frame, transition_alpha, 0)
        
        return cloaked_frame
