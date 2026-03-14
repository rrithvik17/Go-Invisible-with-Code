import cv2
import mediapipe as mp

class GestureController:
    """
    Handles hand gesture recognition.
    Optimized for a single-hand palm toggle mechanism.
    """
    def __init__(self, confidence=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=confidence,
            min_tracking_confidence=confidence
        )
        self.mp_draw = mp.solutions.drawing_utils

    def get_gesture(self, frame):
        """
        Processes the frame and returns (gesture_name, multi_hand_landmarks).
        Specifically looks for an open palm.
        """
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        if not results.multi_hand_landmarks:
            return None, None

        landmarks = results.multi_hand_landmarks[0].landmark
        
        # Logic for Open Palm detection
        # All finger tips (8, 12, 16, 20) are above their respective PIP joints (6, 10, 14, 18)
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        
        up_count = 0
        for tip, pip in zip(finger_tips, finger_pips):
            if landmarks[tip].y < landmarks[pip].y:
                up_count += 1
                
        # Thumb: Tip (4) is higher than base (2)
        if landmarks[4].y < landmarks[2].y:
            up_count += 1

        if up_count >= 4:
            return "Palm", results.multi_hand_landmarks
            
        return "Unknown", results.multi_hand_landmarks

    def draw_landmarks(self, frame, results):
        if results and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        return frame
