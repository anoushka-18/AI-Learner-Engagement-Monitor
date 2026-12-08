# AI-Based Learner Engagement Monitoring System

An AI-powered learner engagement monitoring system combining computer vision, image and video processing (IVP), machine learning, and agentic AI to analyse learner behaviour in real time and generate adaptive learning interventions.

---

## 1. Project Overview

Online and self-paced learning environments lack the visual feedback cues that instructors rely on in physical classrooms to tell whether a student is focused, bored, confused, or frustrated. This project implements an end-to-end real-time monitoring pipeline that processes live webcam or recorded video frames through classical Image & Video Processing (IVP) techniques and MediaPipe Face Mesh landmark analysis, predicts four ordinal cognitive/affective states using Random Forest classifiers, and feeds those predictions into a stateful Agentic AI decision engine that triggers context-aware learning interventions.

The system provides two interfaces:
- **Live Web Dashboard** (`dashboard.py` + `ui.html`): Streams the annotated webcam feed over MJPEG alongside real-time engagement scores, cognitive progress bars, EAR/MAR/head-pose telemetry, engagement trend history, an explainable Agentic AI decision panel, and a live event log.
- **Desktop OpenCV Pipeline** (`main.py`): Runs the full IVP → ML → Agentic AI loop with an OpenCV HUD window for webcam, recorded video, or headless synthetic demo mode.

---

## 2. Problem Statement

Remote learners frequently disengage, experience cognitive overload, or lose focus without timely support. Manual monitoring does not scale across asynchronous or large online classrooms, while naive frame-level classifiers produce noisy alerts without temporal context or structured intervention policies. There is a need for an interpretable, lightweight, CPU-runnable system that extracts meaningful visual cues from video, models learner affective states, tracks temporal state history, and escalates interventions responsibly.

---

## 3. Objectives

- Build a real-time **Image & Video Processing (IVP)** pipeline implementing luminance histogram equalization, color-space conversion, facial ROI localization, 3D head-pose estimation, Sobel gradient edge density, HOG texture descriptors, and Farneback dense optical flow.
- Extract geometric facial descriptors (**EAR**, **MAR**, **gaze ratio**, and **pitch/yaw/roll**) using **MediaPipe Face Mesh** with refined iris landmarks.
- Predict four DAiSEE-style ordinal learner states — **Engagement**, **Boredom**, **Confusion**, and **Frustration** (each on a `0–3` scale) — using multi-output **Random Forest** classifiers.
- Implement a transparent **Agentic AI** layer with short-term rolling memory, long-term session tracking, cooldown-controlled reasoning rules, and modular intervention tools.
- Provide an intuitive live web dashboard and CLI workflow that runs smoothly on standard Windows laptops without requiring a dedicated GPU.

---

## 4. Key Features

- **Real-time Facial Landmark & Iris Tracking**: 478-landmark MediaPipe Face Mesh (`refine_landmarks=True`) with live bounding-box and keypoint overlay.
- **9-Feature IVP Extraction Vector**: Combines geometric cues (`ear`, `mar`, `gaze`, `pitch`, `yaw`, `roll`) with classical visual descriptors (`edge_density`, `hog_energy`, `optical_flow_mag`).
- **4-State Affective Classification**: Independent Random Forest models for `engagement`, `boredom`, `confusion`, and `frustration` with probability-derived smooth `0–100%` dashboard metrics and model confidence.
- **Stateful Agentic AI Loop**: Explicit Perception → Memory → Reasoning → Action architecture with 5 escalation tiers (`NONE`, `NUDGE`, `BREAK_SUGGESTION`, `CONTENT_ADJUST`, `INSTRUCTOR_ALERT`) and cooldown gating to avoid alert fatigue.
- **Live Browser Dashboard**: Built-in multi-threaded Python HTTP server streaming MJPEG video (`/video_feed`) and live JSON state (`/api/state`) with zero external web framework dependencies.
- **Flexible Input Modes**: Supports live laptop webcam (including Windows DirectShow fallback), recorded video files, and a synthetic `--source demo` mode that runs without a camera.
- **DAiSEE Dataset Compatible**: Includes feature extraction scripts for the official DAiSEE video corpus plus a pre-trained synthetic fallback model so the system works out of the box.

---

## 5. Technologies Used

| Category | Tools / Libraries |
|---|---|
| Language | Python 3.12 (Windows) |
| Computer Vision & Video Processing | OpenCV (`opencv-python`), MediaPipe Face Mesh (`mediapipe`) |
| Texture & Classical IVP | scikit-image (`skimage.feature.hog`), NumPy |
| Machine Learning | scikit-learn (`RandomForestClassifier`, `StandardScaler`), pandas, joblib |
| Agentic AI Layer | Custom Python state machine (`collections.deque`, `dataclasses`, `IntEnum`) |
| Web Dashboard | Python `http.server.ThreadingHTTPServer`, MJPEG streaming, HTML5/CSS3/JavaScript |

---

## 6. System Architecture

```mermaid
flowchart LR
    A["Video Source\n(Webcam / Video / Demo)"] --> B["Module 1: IVPProcessor\nivp_processor.py"]
    B -->|"9-dim Feature Vector\n+ Annotated Frame"| C["Module 2: EngagementModel\nml_inference.py"]
    C -->|"4 Ordinal Predictions (0-3)\n+ Class Probabilities"| D["Module 3: EngagementAgent\nagentic_ai.py"]
    D -->|"Perceive -> Memory -> Reason -> Act"| E["Interventions & Logging\n(Nudge / Break / Difficulty / Alert)"]
    B -->|"/video_feed (MJPEG)"| F["Web Dashboard\ndashboard.py + ui.html"]
    C -->|"/api/state (JSON)"| F
    D -->|"/api/state (JSON)"| F
```

---

## 7. Image and Video Processing Methodology

Implemented in [`ivp_processor.py`](ivp_processor.py):

1. **Color Space Processing & Luminance Enhancement**: Converts each BGR frame to `YCrCb`, applies histogram equalization (`cv2.equalizeHist`) strictly to the luminance (`Y`) channel to normalize lighting without distorting colors, converts back to BGR/RGB, and derives a grayscale frame.
2. **Dense Optical Flow (Motion Estimation)**: Computes Farneback dense optical flow (`cv2.calcOpticalFlowFarneback`) between consecutive grayscale frames and averages flow vector magnitudes (`cv2.cartToPolar`) as `optical_flow_mag`.
3. **Facial Landmark Detection**: Runs MediaPipe Face Mesh (`refine_landmarks=True`) to extract eye, iris, mouth, nose tip, and chin coordinates.
4. **Geometric Behavioural Descriptors**:
   - **Eye Aspect Ratio (EAR)**: Ratio of vertical to horizontal eye distances averaged across both eyes (tracks eye openness / drowsiness).
   - **Mouth Aspect Ratio (MAR)**: Ratio of vertical to horizontal mouth landmark distances (tracks yawning / speech / expression changes).
   - **Gaze Ratio**: Normalized horizontal position of the iris centroid between inner and outer eye corners averaged across both eyes.
   - **Head Pose Estimation (`pitch`, `yaw`, `roll`)**: Estimates 3D head orientation from 6 canonical facial landmarks via `cv2.solvePnP` (`SOLVEPNP_ITERATIVE`) and Rodrigues rotation decomposition (`cv2.Rodrigues`).
5. **Facial ROI & Classical Texture/Edge Features**:
   - Crops the grayscale face region of interest (ROI) from landmark extrema.
   - **Sobel Edge Density**: Computes horizontal and vertical 3×3 Sobel gradients (`cv2.Sobel`) and returns mean gradient magnitude (`cv2.magnitude`).
   - **HOG Energy**: Resizes the face ROI to `64×64` and computes Histogram of Oriented Gradients (`orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`), taking the mean descriptor energy.
6. **Morphological Cleanup Utility**: Provides an elliptical 5×5 morphological opening + closing helper (`morph_clean`) via `cv2.morphologyEx`.

---

## 8. Machine Learning Methodology

Implemented in [`ml_inference.py`](ml_inference.py):

- **Input Features (9 dimensions)**: `ear`, `mar`, `gaze`, `pitch`, `yaw`, `roll`, `edge_density`, `hog_energy`, `optical_flow_mag`.
- **Preprocessing**: Feature standardization using a single fitted `StandardScaler` (`models/scaler.joblib`).
- **Target Outputs (DAiSEE 0–3 ordinal scale)**:
  - `engagement` (`0`: very low, `1`: low, `2`: high, `3`: very high)
  - `boredom` (`0–3`)
  - `confusion` (`0–3`)
  - `frustration` (`0–3`)
- **Model Architecture**: Four independent `RandomForestClassifier` models (`n_estimators=200`, `max_depth=8`, `class_weight="balanced"`, `random_state=42`), serialized with `joblib` in `models/`.
- **Dashboard Probability Smoothing**: In `dashboard.py`, class probability vectors from `predict_proba()` are converted into expected ordinal scores scaled to `0–100%`, and mean maximum class probability is surfaced as **AI Confidence**, while the exact discrete `0–3` ordinal class is displayed underneath each metric.

---

## 9. Agentic AI Functionality

Implemented in [`agentic_ai.py`](agentic_ai.py), structured around four explicit agent components:

- **Perception (`PerceptEvent`)**: Ingests each timestep's 4-state ML prediction and `face_present` flag with a timestamp.
- **Memory (`AgentMemory`)**: Maintains a rolling short-term buffer (`deque(maxlen=60)`), consecutive `no_face_streak`, consecutive low-engagement streak, and long-term session action history (`action_log`).
- **Reasoning & Planning (`ReasoningEngine`)**: Evaluates prioritized, explainable rules with cooldown suppression (`cooldown_seconds=15.0` in `main.py` and `dashboard.py`, default `20.0` in `agentic_ai.py`):

| Priority | Trigger Condition | Action Tool | Escalation Level |
|---|---|---|---|
| 1 | `no_face_streak >= 15` consecutive frames | `alert_instructor` | `INSTRUCTOR_ALERT` (4) |
| 2 | Rolling mean `frustration >= 2.0` (cooldown-gated) | `adjust_content_difficulty (simplify)` | `CONTENT_ADJUST` (3) |
| 3 | Rolling mean `confusion >= 2.0` (cooldown-gated) | `adjust_content_difficulty (add_explanation)` | `CONTENT_ADJUST` (3) |
| 4 | `engagement <= 1` for ≥ 10 consecutive frames (cooldown-gated) | `suggest_break` | `BREAK_SUGGESTION` (2) |
| 5 | Instantaneous `engagement <= 1` (cooldown-gated) | `nudge_learner` | `NUDGE` (1) |

- **Action / Tool Registry (`ToolRegistry`)**: Decoupled callable tools (`nudge_learner`, `suggest_break`, `adjust_content_difficulty`, `alert_instructor`, `log_event`) that can be wired to external LMS APIs, notifications, or UI alerts without modifying the reasoning policy.

---

## 10. Project Folder Structure

```text
AI-Learner-Engagement-Monitor/
│
├── agentic_ai.py            # Module 3: Perception, Memory, Reasoning, and Tool Registry agent
├── ivp_processor.py         # Module 1: Classical IVP + MediaPipe Face Mesh feature extractor
├── ml_inference.py          # Module 2: DAiSEE / synthetic dataset builder & Random Forest models
├── main.py                  # Desktop OpenCV runner (webcam / recorded video / demo mode)
├── dashboard.py             # Live web dashboard backend (MJPEG video stream + /api/state JSON)
├── ui.html                  # Real-time web dashboard frontend
├── daisee_features.csv      # 800-row synthetic DAiSEE-style feature dataset used for fallback training
│
├── models/                  # Pre-trained joblib artifacts (trained on synthetic fallback dataset)
│   ├── engagement.joblib
│   ├── boredom.joblib
│   ├── confusion.joblib
│   ├── frustration.joblib
│   └── scaler.joblib
│
├── screenshots/             # Actual screenshots from the running Windows application
│   ├── 01-live-webcam-face-landmarks.jpg
│   ├── 02-cognitive-indicators-agentic-engine.png
│   ├── 03-engagement-trend-models-event-log.png
│   └── 04-ai-recommendation-panel.png
│
├── requirements.txt         # Pinned Python dependencies
├── .gitignore               # Excludes venv, caches, secrets, IDE files, and raw datasets
└── README.md
```

---

## 11. Installation Instructions (Windows)

### Prerequisites
- **Windows 10 / 11** (64-bit)
- **Python 3.12** (recommended — `mediapipe==0.10.21` provides prebuilt Windows wheels for Python 3.12 and includes the `mp.solutions.face_mesh` API; Python 3.13 is not supported by this MediaPipe version).
- A working laptop webcam (optional if running in `--source demo` or `--source video` mode).

Check your Python version in PowerShell:
```powershell
py -3.12 --version
```
If Python 3.12 is not installed, you can install it via `winget`:
```powershell
winget install --id Python.Python.3.12 --exact --scope user
```

### Clone and Create Virtual Environment
```powershell
git clone https://github.com/anoushka-18/AI-Learner-Engagement-Monitor.git
cd AI-Learner-Engagement-Monitor
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

---

## 12. Dependency Installation

With the virtual environment activated:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Pinned core dependencies in [`requirements.txt`](requirements.txt):
- `opencv-python==4.10.0.84`
- `mediapipe==0.10.21`
- `scikit-image==0.24.0`
- `scikit-learn==1.5.1`
- `pandas==2.2.2`
- `numpy==1.26.4`
- `joblib==1.4.2`

---

## 13. How to Run the Project

### Option A: Live Web Dashboard (Recommended)
Starts the live webcam capture, IVP + ML + Agentic AI pipeline, and opens the browser dashboard automatically at `http://127.0.0.1:8000`:
```powershell
.\venv\Scripts\python.exe dashboard.py
```
Press `Ctrl+C` in the terminal to stop the server and release the webcam cleanly.

Additional dashboard options:
```powershell
# Run dashboard in synthetic demo mode (no webcam required)
.\venv\Scripts\python.exe dashboard.py --source demo

# Run dashboard on a recorded video file
.\venv\Scripts\python.exe dashboard.py --source video --video_path "path\to\video.mp4"

# Use a custom port without auto-opening a browser tab
.\venv\Scripts\python.exe dashboard.py --port 8080 --no-browser
```

### Option B: Desktop OpenCV Window (`main.py`)
```powershell
# Live webcam (press 'q' in the video window to quit)
.\venv\Scripts\python.exe main.py --source webcam

# Synthetic headless demo mode (150 frames by default)
.\venv\Scripts\python.exe main.py --source demo

# Recorded video file
.\venv\Scripts\python.exe main.py --source video --video_path "path\to\video.mp4"
```

### Option C: Verify Individual Modules
```powershell
.\venv\Scripts\python.exe ivp_processor.py   # Runs 5 synthetic frames and prints 9-dim feature vectors
.\venv\Scripts\python.exe agentic_ai.py      # Simulates a disengaging learner and prints agent actions
.\venv\Scripts\python.exe ml_inference.py    # Retrains models on synthetic fallback data and saves ./models
```

---

## 14. Screenshots

All screenshots below were captured directly from the live application running on Windows (`dashboard.py` with live laptop webcam input).

### Live Webcam Monitoring, Face Mesh Landmarks & Learner State Cards
![Live Webcam Monitoring and Learner State Analysis](screenshots/01-live-webcam-face-landmarks.jpg)

### Cognitive State Indicators, Agentic AI Decision Engine & Session Analytics
![Cognitive State Indicators and Agentic AI Decision Engine](screenshots/02-cognitive-indicators-agentic-engine.png)

### Engagement Trend Over Time, ML Model Status & Live AI Event Log
![Engagement Trend, ML Model Status and AI Event Log](screenshots/03-engagement-trend-models-event-log.png)

### Adaptive AI Recommendation Panel
![AI Recommendation Panel](screenshots/04-ai-recommendation-panel.png)

---

## 15. Demonstration Video

> **Note:** A recorded application walkthrough can be placed in `demo/project-demo.mp4` (if under GitHub's 100 MB file limit) or published via **GitHub Releases** / **Git LFS** for larger HD recordings. Once uploaded, link or view the demo directly from the `demo/` folder or the repository's **Releases** tab.

---

## 16. Model Training and Dataset Information

- **Included Pre-Trained Models (`models/*.joblib` & `daisee_features.csv`)**: The models shipped in `models/` were trained using the **800-sample synthetic DAiSEE-style fallback dataset** generated by `synthetic_dataset(n_samples=800, seed=42)` in [`ml_inference.py`](ml_inference.py). This ensures the entire IVP → ML → Agentic AI system is immediately runnable and testable without downloading the external dataset. Predictions produced by these bundled models reflect the hand-designed synthetic correlations rather than real-world benchmark accuracy.
- **Training on the Real DAiSEE Dataset**: To train on the real [DAiSEE (Dataset for Affective States in E-Environments)](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) corpus, download and extract DAiSEE so you have `Dataset/` (`Train/Test/Validation`) and `Labels/TrainLabels.csv`, then run:
  ```powershell
  .\venv\Scripts\python.exe ml_inference.py `
      --daisee_root "path\to\DAiSEE\Dataset" `
      --labels_csv "path\to\DAiSEE\Labels\TrainLabels.csv" `
      --limit 200
  ```
  This extracts real IVP features across sampled clip frames (`sample_every_n=5`), evaluates accuracy and macro-F1 on a stratified 80/20 split, and overwrites `./models` with the newly trained classifiers.

---

## 17. Limitations

- **Synthetic Fallback Models by Default**: Until retrained on the full real DAiSEE video corpus, affect classification relies on synthetic feature-to-label correlations and should be treated as a working prototype rather than a clinically or pedagogically validated classifier.
- **Single-Learner Tracking**: `IVPProcessor` defaults to `max_num_faces=1` and is designed for one-to-one learner webcam monitoring rather than crowded classrooms.
- **Rule-Based Agent Policy**: The `ReasoningEngine` uses deterministic thresholds and cooldown timers rather than learned reinforcement learning or LLM-backed conversational tutoring.
- **Lighting & Occlusion Sensitivity**: Landmark detection and optical flow quality degrade under severe backlighting, heavy face occlusion, or low-resolution cameras (partially mitigated by YCrCb luminance equalization).
- **Local Privacy & Storage**: Video processing runs locally on CPU without cloud transmission; however, any production deployment in educational settings requires explicit learner consent and institutional privacy review.

---

## 18. Future Improvements

- Train and benchmark the classifiers on the full real DAiSEE dataset (and evaluate temporal sequence models such as 1D-CNN, LSTM, or gradient-boosted trees alongside Random Forests).
- Add calibration for individual learners' baseline EAR, MAR, and neutral head pose during the first few seconds of a session.
- Integrate `ToolRegistry` actions with real LMS webhooks, desktop notifications, or an adaptive quiz/hint generator.
- Persist session analytics and intervention timelines to SQLite or downloadable CSV/PDF reports.
- Support multi-learner monitoring and configurable agent threshold profiles directly from the web UI.
