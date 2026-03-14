import cv2
import time

class PerformanceMonitor:
    def __init__(self, window_size=10):
        self.prev_time = time.time()
        self.fps_buffer = []
        self.window_size = window_size
        self.fps = 0

    def update(self):
        current_time = time.time()
        time_diff = current_time - self.prev_time
        if time_diff > 0:
            current_fps = 1.0 / time_diff
            self.fps_buffer.append(current_fps)
            if len(self.fps_buffer) > self.window_size:
                self.fps_buffer.pop(0)
            self.fps = sum(self.fps_buffer) / len(self.fps_buffer)
        self.prev_time = current_time
        return self.fps

    def display_fps(self, frame):
        cv2.putText(frame, f"FPS: {int(self.fps)}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame
