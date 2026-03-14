import cv2
import numpy as np

def smooth_mask(mask, kernel_size=5, iterations=2):
    """
    Applies morphological operations and blurring to clean up binary masks.
    """
    if mask is None:
        return None
        
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    # Remove small noise and fill small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    
    # Smooth edges
    mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    return mask

def get_edge_mask(mask, canny_low=100, canny_high=200, dilate_iter=1):
    """
    Generates a dilated edge mask from a segmentation mask.
    """
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        
    edges = cv2.Canny(mask, canny_low, canny_high)
    kernel = np.ones((5, 5), np.uint8)
    dilated_edges = cv2.dilate(edges, kernel, iterations=dilate_iter)
    
    # Return as 1-channel for standard mask usage
    return dilated_edges

def apply_displacement(frame, magnitude, strength=10.0):
    """
    Warps a frame based on a displacement magnitude map.
    """
    rows, cols = frame.shape[:2]
    map_x, map_y = np.meshgrid(np.arange(cols), np.arange(rows))
    map_x = map_x.astype(np.float32)
    map_y = map_y.astype(np.float32)

    # Normalize magnitude and apply distortion
    norm_mag = cv2.normalize(magnitude, None, 0, strength, cv2.NORM_MINMAX)
    
    map_x += norm_mag.astype(np.float32) * np.sin(map_x / 10.0)
    map_y += norm_mag.astype(np.float32) * np.cos(map_y / 10.0)

    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)

def morphological_refinement(mask, kernel_size=5):
    """
    Applies closing, dilation, and erosion to fill holes and refine silhouette.
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    # Fill holes inside the person
    refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Slightly expand to ensure full coverage
    refined = cv2.dilate(refined, kernel, iterations=1)
    # Smooth back
    refined = cv2.erode(refined, kernel, iterations=1)
    
    return refined

def feather_mask(mask, blur_size=15):
    """
    Creates a soft feathered edge for the mask to improve alpha blending.
    """
    if blur_size % 2 == 0:
        blur_size += 1
    
    feathered = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    return feathered

def get_alpha_mask(mask, blur_size=15):
    """
    Converts a binary mask to a subpixel smoothed float alpha mask (0-1).
    """
    mask_float = mask.astype(np.float32) / 255.0
    if blur_size > 0:
        if blur_size % 2 == 0: blur_size += 1
        mask_float = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
    return mask_float
