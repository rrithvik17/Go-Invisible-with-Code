import numpy as np
import cv2
from collections import deque

class MaskStabilizer:
    """
    Lightweight mask stabilization using EMA.
    Uses only the current and previous mask for maximum performance.
    """
    def __init__(self, alpha=0.7):
        """
        alpha: Smoothing factor (0.7 * current + 0.3 * previous).
        """
        self.alpha = alpha
        self.prev_mask = None

    def update(self, current_mask):
        """
        Updates and returns the stabilized mask using lightweight EMA.
        stable_mask = 0.7 * current_mask + 0.3 * previous_mask
        """
        if current_mask is None:
            return self.prev_mask

        if self.prev_mask is None or self.prev_mask.shape != current_mask.shape:
            self.prev_mask = current_mask.astype(np.float32)
            return current_mask

        # Lightweight EMA calculation: 0.7 * current + 0.3 * prev
        # vectorized operation is very fast
        cv2.addWeighted(current_mask.astype(np.float32), self.alpha, 
                        self.prev_mask, (1.0 - self.alpha), 0, self.prev_mask)

        return self.prev_mask.astype(np.uint8)

    def reset(self):
        """Resets the internal state."""
        self.prev_mask = None
