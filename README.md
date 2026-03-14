# AI-Powered Optical Invisibility System

A real-time computer vision application that makes a person appear invisible using AI segmentation, optical distortion effects (Predator-style), and a cinematic "Floating Object" feature.

## 🚀 Features

- **AI Human Segmentation**: Real-time silhouette isolation using MediaPipe or DeepLabV3.
- **Floating Object Effect**: Objects held by the invisible person remain visible, creating a classic movie-style "floating" illusion.
- **Cinematic Polish**: Soft-feathered edges, refractive shimmer, and noise-based distortion for a premium look.
- **Ultra-Smooth Transitions**: Professional 25-frame fade in/out when toggling the cloak.
- **One-Hand Toggle**: Simply show an open palm to core the invisibility field.

## 🛠️ Project Architecture

```text
ai_invisibility_cloak/
├── main.py              # Application entry point
├── config.py            # Global configuration
├── requirements.txt     # Dependencies
├── modules/
│   ├── camera.py        # Webcam & background capture logic
│   ├── segmentation.py  # AI Segmentation handler
│   ├── cloak_effect.py  # Invisibility & distortion + Floating Object logic
│   ├── mask_stabilizer.py # 10-frame temporal stabilization
│   ├── motion_stabilization.py # Optical Flow compensation
│   └── gesture_control.py # Palm toggle recognition
├── models/
│   └── segmentation_model_loader.py # AI model management
├── utils/
│   ├── image_utils.py   # Refinement & alpha-mask helpers
│   └── performance.py   # High-FPS monitoring
└── README.md
```

## 🧠 How the Invisibility Algorithm Works

1.  **Dynamic Background Modeling**: On startup, the system captures 50 frames to build a stable median background, minimizing sensor noise.
2.  **AI Detection & Hand Protection**: Identifies the person but selectively excludes detected hand landmarks from the invisibility mask. This allows objects in the hands to remain visible (the "Floating Object" effect).
3.  **Ultra-Smooth Transitions**: The cloak fades in and out over ~25 frames, producing a professional movie-style disappearance.
4.  **10-Frame Weighted Stability**: Uses a deep temporal buffer of the last 10 masks to achieve rock-solid stability during motion.
5.  **Motion Consistent Blending**: Uses Dense Optical Flow to shift the cloak region in real-time, compensating for movement lag.
6.  **Subpixel Refraction & Feathering**: Gaussian-blurred float masks provide soft, continuous alpha values for seamless blending.

## 🖐️ Gesture Controls

- 👋 **Open Palm**: Toggle invisibility cloak (Transitions over 0.8 seconds).

## 📦 Installation

1. Clone or download the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python main.py
   ```

## 📋 Requirements

- Python 3.8+
- Webcam
- MediaPipe
- OpenCV
- NumPy
- PyTorch (Optional, for DeepLabV3 mode)

---

### Stability Enhancements Summary
- **Flicker Solution**: Solved using temporal smoothing (EMA) and optical flow mask warping.
- **Edge Breakage**: Solved using morphological refinement and Gaussian feathering.
- **Floating Objects**: Solved using hand-centric mask expansion.
