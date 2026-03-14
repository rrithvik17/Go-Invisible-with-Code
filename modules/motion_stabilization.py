import cv2
import numpy as np

class MotionStabilizer:
    """
    Uses Optical Flow to compensate for person's motion between frames.
    Warps the previous mask to match the current frame's position.
    """
    def __init__(self):
        self.prev_gray = None
        self.prev_mask = None

    def reset(self):
        """Resets the internal state."""
        self.prev_gray = None
        self.prev_mask = None

    def stabilize(self, current_frame, current_mask):
        """
        Blends the current mask with a motion-compensated version of the previous mask.
        """
        gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_mask = current_mask
            return current_mask, None

        # Calculate Dense Optical Flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None, 
            pyr_scale=0.5, levels=3, winsize=15, 
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        # Warp previous mask using flow
        h, w = gray.shape
        
        # Simpler warping using remap
        map_x, map_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (map_x + flow[..., 0]).astype(np.float32)
        map_y = (map_y + flow[..., 1]).astype(np.float32)
        
        warped_prev_mask = cv2.remap(self.prev_mask, map_x, map_y, cv2.INTER_LINEAR)

        # Combine current mask with warped previous mask
        stabilized = cv2.bitwise_or(current_mask, warped_prev_mask)

        # Update state
        self.prev_gray = gray
        self.prev_mask = stabilized
        
        return stabilized, flow
