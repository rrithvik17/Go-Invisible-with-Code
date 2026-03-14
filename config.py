import os

# Camera Settings
CAMERA_INDEX = 0
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
FPS = 30
BACKGROUND_CALIBRATION_FRAMES = 30

# Segmentation Settings
# Options: "mediapipe", "deeplabv3"
SEGMENTATION_MODEL = "mediapipe"
SEGMENTATION_CONFIDENCE = 0.5

# Gesture Control Settings
GESTURE_CONFIDENCE = 0.7
TOGGLE_CLOAK_GESTURE = "Palm"
GESTURE_COOLDOWN = 1.0

# Effect Settings
DISTORTION_STRENGTH = 15
BLUR_KERNEL_SIZE = (21, 21)
SMOOTHING_ITERATIONS = 5
OPTICAL_FLOW_INTERVAL = 5

# Output Settings
OUTPUT_DIR = "outputs"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_PATH = os.path.join(BASE_DIR, OUTPUT_DIR)

if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)
