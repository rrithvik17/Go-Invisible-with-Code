import cv2
import numpy as np
import config
import time
from modules.camera import Camera
from modules.segmentation import SegmentationHandler
from modules.gesture_control import GestureController
from modules.cloak_effect import CloakEffect
from modules.mask_stabilizer import MaskStabilizer
from modules.motion_stabilization import MotionStabilizer
from utils.performance import PerformanceMonitor
from utils.image_utils import morphological_refinement

def main():
    """
    Main application loop optimized for 20-30 FPS.
    """
    # Initialize components
    cam = Camera(config.CAMERA_INDEX, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
    segmentor = SegmentationHandler(config.SEGMENTATION_MODEL, config.SEGMENTATION_CONFIDENCE)
    gestures = GestureController(config.GESTURE_CONFIDENCE)
    effect = CloakEffect(config.DISTORTION_STRENGTH)
    
    mask_stabilizer = MaskStabilizer(alpha=0.7)
    motion_stabilizer = MotionStabilizer()
    perf = PerformanceMonitor()

    # State variables
    cloak_enabled = False
    last_toggle_time = 0
    transition_alpha = 0.0
    transition_speed = 0.08 # Faster transition for better feel
    frame_count = 0
    
    # 1. Background Capture (Median of 30 frames)
    if not cam.capture_background(num_frames=config.BACKGROUND_CALIBRATION_FRAMES):
        print("Failed to capture background. Exiting.")
        return

    print(f"--- Controls ---")
    print(f"Show Open Palm: Toggle Invisibility Cloak")
    print(f"Press 'Q' to Quit")

    while True:
        frame = cam.get_frame()
        if frame is None:
            break
        
        frame_count += 1
        
        # 2. Gesture Toggle Logic (with Cooldown)
        # We don't need to run hand detection every frame if performance is critical,
        # but MediaPipe Hands is relatively fast.
        current_gesture, hand_landmarks = gestures.get_gesture(frame)
        if current_gesture == config.TOGGLE_CLOAK_GESTURE:
            if time.time() - last_toggle_time > config.GESTURE_COOLDOWN:
                cloak_enabled = not cloak_enabled
                last_toggle_time = time.time()
                print(f"Cloak {'ACTIVE' if cloak_enabled else 'INACTIVE'}")

        # 3. Processing Pipeline
        output_frame = frame.copy()
        
        # Handle Fade In/Out
        if cloak_enabled:
            transition_alpha = min(1.0, transition_alpha + transition_speed)
        else:
            transition_alpha = max(0.0, transition_alpha - transition_speed)

        if transition_alpha > 0:
            # A. Lightweight Segmentation
            raw_mask = segmentor.get_mask(frame)
            
            # B. Periodic Motion Stabilization (Every 5 frames)
            if frame_count % config.OPTICAL_FLOW_INTERVAL == 0:
                stable_mask, _ = motion_stabilizer.stabilize(frame, raw_mask)
            else:
                stable_mask = raw_mask
            
            # C. Lightweight EMA Stability
            refined_mask = mask_stabilizer.update(stable_mask)
            
            # D. Apply Cinematic Cloak Effect
            output_frame = effect.apply_cloak(frame, cam.background_frame, refined_mask, 
                                             transition_alpha=transition_alpha)

        # 4. Feedback & UI
        perf.update()
        perf.display_fps(output_frame)
        
        status_color = (0, 255, 0) if cloak_enabled else (0, 0, 255)
        cv2.putText(output_frame, f"CLOAK: {'ON' if cloak_enabled else 'OFF'}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        if time.time() - last_toggle_time < 0.8:
            cv2.putText(output_frame, "TOGGLED", (cam.width // 2 - 50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # 5. Display
        cv2.imshow("AI Invisibility Cloak - Cinematic Mode", output_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
