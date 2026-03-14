import cv2
import time
import numpy as np

class Camera:
    def __init__(self, camera_index=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.background_frame = None

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return cv2.flip(frame, 1)

    def capture_background(self, num_frames=40):
        """
        Captures multiple frames to generate a clean, noise-free background using median filtering.
        Increased frame count for cinematic stability.
        """
        print(f"Capturing background model ({num_frames} frames). Please stay out of frame...")
        frames = []
        count = 0
        while count < num_frames:
            frame = self.get_frame()
            if frame is not None:
                frames.append(frame)
                count += 1
                # Visual feedback
                cv2.putText(frame, f"Calibrating: {int((count/num_frames)*100)}%", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow("Background Capture", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        if len(frames) >= num_frames // 2:
            # Median-based background modeling to ignore lighting noise and small fluctuations
            self.background_frame = np.median(frames, axis=0).astype(np.uint8)
            print("Background model created successfully.")
            cv2.destroyWindow("Background Capture")
            return True
        return False

    def release(self):
        self.cap.release()
