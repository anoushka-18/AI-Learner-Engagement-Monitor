# AI-Based Learner Engagement Monitoring & Proctoring System

An AI-powered learner engagement monitoring and online proctoring system combining computer vision, image and video processing (IVP), machine learning, and agentic AI inside a dual-portal **Streamlit** web application for both **Students** and **Teachers/Proctors**.

---

## 1. Project Overview

Remote learning and online assessments lack the visual feedback cues instructors rely on in physical classrooms to detect disengagement, confusion, or exam integrity anomalies. This project implements a complete, CPU-runnable real-time pipeline:

**Webcam (`streamlit-webrtc`) → `ivp_processor.py` (IVP + MediaPipe Face Mesh) → `ml_inference.py` (DAiSEE Affect + Gaze-Away Anomaly) → `agentic_ai.py` (STM/SQLite LTM + Reasoning + Tools) → `main.py` (Streamlit Student & Teacher/Proctor Portals)**

All connected browser tabs share a single in-process `AgenticAI` instance (`st.cache_resource`), allowing a Student session in one window to stream live telemetry, receive real-time AI Copilot nudges, and appear immediately in the Teacher/Proctor portal in another window.

---

## 2. Problem Statement

Online learners frequently experience unnoticed confusion, boredom, or fatigue, while online exams require lightweight, explainable proctoring without intrusive cloud surveillance. Raw frame-level classifiers are noisy and produce false alarms from brief micro-glances or transient lighting changes. This project solves that gap with structured visual telemetry, temporal smoothing, grace periods, cooldown-gated priority rules, and auditable incident evidence.

---

## 3. Objectives

- Implement a syllabus-aligned **Image & Video Processing (IVP)** pipeline with YCrCb luminance histogram equalization, grayscale conversion, facial ROI localization, corrected 3D head-pose estimation (`solvePnP`), morphological cleanup, Sobel edge density, HOG texture descriptors, and Farneback dense optical flow.
- Extract geometric cues (**EAR**, **MAR**, **gaze ratio**, **pitch/yaw/roll**) and **multi-face counts** via **MediaPipe Face Mesh** (`refine_landmarks=True`), emitting standardized JSON-serializable `TelemetryEvent` messages.
- Classify four DAiSEE-style ordinal learner states (**Engagement**, **Boredom**, **Confusion**, **Frustration**, each `0–3`) plus a **Gaze-Away proctoring anomaly** using Random Forest classifiers with three automatic fallback tiers (`trained` → `synthetic` → `heuristic`).
- Build a stateful **Agentic AI** engine combining Short-Term Memory (rolling 60-event window), SQLite Long-Term Memory (`data/agent_memory.db`), prioritized rules (Proctoring, Room-Wide Pacing, Student Copilot), snapshot + ~10-second animated GIF incident clip recording, and post-lecture summaries.
- Deliver an interactive **Dual-Login Streamlit Dashboard** with a built-in **Simulated Classroom (`CohortSimulator`)** for live multi-student demonstrations.

---

## 4. Key Features

- **Dual-Login Web Portals (`main.py`)**:
  - **Student Portal**: Informed consent gate, live WebRTC webcam with real-time emotion/confidence/engagement HUD overlay, personal engagement timeline, AI Copilot nudges & break suggestions, and end-of-session summary.
  - **Teacher / Proctor Portal**: Live room analytics, session mode switching (**Lecture** vs. **Exam**), cohort confusion pacing alerts, proctoring incident log with snapshots and ~10-second animated GIF clips, simulated classroom controls (`confusion_wave`, `exam_violations`), and end-of-lecture summary dispatch.
- **Corrected 3D Head-Pose & Multi-Face IVP (`ivp_processor.py`)**: Removes the 180° model-to-camera flip before Euler decomposition so pitch/yaw/roll accurately measure head turns, and detects multiple faces (`num_faces`, `MULTIPLE_FACES` flag) while extracting features from the largest face.
- **Resilient ML Inference Engine (`ml_inference.py`)**: Loads pre-trained Random Forest models (`models/*.joblib`) with automatic fallback to in-memory synthetic training or deterministic rules if model files are missing or incompatible.
- **Stateful Agentic AI (`agentic_ai.py`)**: Event-timestamp-driven timing (frame-rate independent, verified by 17 virtual-time unit tests), 1-second grace periods so brief micro-glances are never falsely flagged, cooldown timers, SQLite persistence, and modular tool execution.

---

## 5. Technologies Used

| Category | Tools / Libraries |
|---|---|
| Language | Python 3.12 (Windows) |
| Web Dashboard & Live Video | Streamlit (`streamlit`), `streamlit-webrtc`, PyAV (`av`), Pillow |
| Computer Vision & IVP | OpenCV (`opencv-python`), MediaPipe Face Mesh (`mediapipe`), scikit-image (`hog`), NumPy |
| Machine Learning | scikit-learn (`RandomForestClassifier`, `StandardScaler`), pandas, joblib |
| Agentic AI & Persistence | Custom Python Perception/Memory/Reasoning/Tools loop, SQLite (`sqlite3`) |

---

## 6. System Architecture

```mermaid
flowchart LR
    A["Student Webcam\n(streamlit-webrtc / PyAV)"] --> B["Module 1: IVPProcessor\nivp_processor.py"]
    B -->|"9-D Features +\nTelemetryEvent"| C["Module 2: InferenceEngine\nml_inference.py"]
    C -->|"DAiSEE Affect (0-3) +\nGaze-Away Flag"| D["Module 3: AgenticAI\nagentic_ai.py"]
    D -->|"STM (deque) +\nLTM (SQLite)"| E["ReasoningEngine\nP1 Proctor / P2 Pacing / P3 Copilot"]
    E --> F["ToolRegistry\nUI Prompts, Teacher Alerts,\nGIF Clips, Summaries"]
    F --> G["Student Portal\n(main.py)"]
    F --> H["Teacher / Proctor Portal\n(main.py)"]
```

---

## 7. Image and Video Processing Methodology

Implemented in [`ivp_processor.py`](ivp_processor.py):

1. **Color Space & Luminance Enhancement (Units 1, 2, 7)**: Converts BGR → `YCrCb`, applies `cv2.equalizeHist` only to the luminance (`Y`) channel, converts back to BGR/RGB, and derives a grayscale image.
2. **Dense Optical Flow (Unit 8)**: Computes Farneback optical flow (`cv2.calcOpticalFlowFarneback`) between consecutive grayscale frames and averages flow vector magnitudes (`optical_flow_mag`).
3. **Multi-Face Landmark Detection**: Uses MediaPipe Face Mesh (`refine_landmarks=True`) to count faces (`num_faces`), flag `FACE_ABSENT` or `MULTIPLE_FACES`, and extract 468 face + 10 iris landmarks from the largest detected face.
4. **Geometric Descriptors & Corrected Head Pose (Unit 3)**:
   - **EAR** (Eye Aspect Ratio), **MAR** (Mouth Aspect Ratio), and **Gaze Ratio** (normalized horizontal iris centroid position).
   - **Pitch, Yaw, Roll** via 6-point `cv2.solvePnP` (`SOLVEPNP_ITERATIVE`) with model-to-camera flip removal prior to Euler decomposition.
5. **Classical Edge, Texture & Morphology (Units 4, 5)**:
   - **Sobel Edge Density**: Mean 3×3 Sobel gradient magnitude over the localized grayscale face ROI.
   - **HOG Energy**: Mean Histogram of Oriented Gradients descriptor on a `64×64` face ROI (`orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`).
   - **Morphological Cleanup**: `morph_clean()` applying elliptical 5×5 opening and closing (`cv2.morphologyEx`).
6. **Standardized Output (`TelemetryEvent`)**: Emits `student_id`, `timestamp`, `face_present`, `num_faces`, `dominant_emotion`, `confidence`, `anomaly_flags`, `states`, `state_scores`, `features`, and `source` via `to_dict()` / `to_json()`.

---

## 8. Machine Learning Methodology

Implemented in [`ml_inference.py`](ml_inference.py):

- **9-Dimensional Feature Vector**: `["ear", "mar", "gaze", "pitch", "yaw", "roll", "edge_density", "hog_energy", "optical_flow_mag"]`, scaled via `StandardScaler` (`models/scaler.joblib`).
- **Affect Classification (DAiSEE 0–3 Scale)**: Four independent `RandomForestClassifier` models (`engagement.joblib`, `boredom.joblib`, `confusion.joblib`, `frustration.joblib`) predicting ordinal levels `0–3` and probability-derived expected scores (`0–100` engagement score + dominant state: `Engaged`, `Bored`, `Confused`, `Frustrated`, or `Neutral`).
- **Gaze-Away Proctoring Anomaly (`anomaly_gaze_away.joblib`)**: Binary Random Forest classifier trained on synthetic geometric labels combined with hard angular overrides (`|yaw| > 35°` or `|pitch| > 30°`) to emit the `GAZE_AWAY` flag.
- **Three Fallback Tiers**: `trained` (loads `./models/*.joblib`) → `synthetic` (trains in memory without overwriting existing files) → `heuristic` (deterministic rules if `scikit-learn` is unavailable).

---

## 9. Agentic AI Functionality

Implemented in [`agentic_ai.py`](agentic_ai.py):

- **Perception**: Ingests `TelemetryEvent` streams throttled to ~4 Hz per student.
- **Short-Term Memory (`ShortTermMemory`)**: Rolling 60-event deque per student smoothing frame-level noise and tracking event-timestamp streaks (face absent, gaze away, multiple faces) with a **1-second grace period** so brief glances never trigger incidents.
- **Long-Term Memory (`LongTermMemory`)**: Persists sessions, metrics, state counts, proctoring incidents, interventions, teacher alerts, and summaries in `data/agent_memory.db` (SQLite), alongside snapshot images (`data/snapshots/`) and ~10-second animated GIF clips (`data/clips/`).
- **Prioritized Reasoning (`ReasoningEngine`, configurable in `AgentConfig`)**:

| Priority | Rule | Default Threshold & Cooldown |
|---|---|---|
| **P1 Proctor** | Face absent / gaze away / multiple faces → incident + snapshot + ~10s GIF clip + teacher alert | `> 4 s` / `> 5 s` / `> 2 s` in Exam mode (`×3` in Lecture mode); 1 s grace; 30 s cooldown |
| **P2 Pacing** | Share of visible students classified as `Confused` | `> 40%` (min 3 visible students); 120 s cooldown |
| **P3 Copilot** | Sustained confusion / boredom / frustration in a 15 s window | `>= 60%` / `60%` / `50%` of events; 60 s cooldown (180 s for break); 20 s minimum gap between prompts |

- **Tool Registry (`ToolRegistry`)**: `trigger_student_ui_prompt`, `alert_teacher_dashboard`, `log_exam_incident_clip`, and `send_post_lecture_summary`.

---

## 10. Project Folder Structure

```text
AI-Learner-Engagement-Monitor/
│
├── main.py                       # Streamlit Dual-Login Web App (Student & Teacher/Proctor portals)
├── ivp_processor.py              # Module 1: IVP pipeline, MediaPipe Face Mesh, TelemetryEvent
├── ml_inference.py               # Module 2: DAiSEE affect + gaze-away Random Forest InferenceEngine
├── agentic_ai.py                 # Module 3: STM/SQLite LTM, P1/P2/P3 ReasoningEngine, Tools, Simulator
├── daisee_features.csv           # 800-row synthetic DAiSEE-style feature dataset
│
├── models/                       # Pre-trained joblib artifacts (synthetic fallback training)
│   ├── engagement.joblib
│   ├── boredom.joblib
│   ├── confusion.joblib
│   ├── frustration.joblib
│   ├── anomaly_gaze_away.joblib
│   └── scaler.joblib
│
├── screenshots/                  # Actual screenshots from the running Streamlit application
│   ├── 01-login-portal.png
│   ├── 02-student-dashboard-live-webcam.jpg
│   └── 03-teacher-proctor-dashboard.png
│
├── demo/                         # Application screen recording (add project-demo.mp4 here)
│   └── README.md
│
├── requirements.txt              # Pinned Windows-compatible Python dependencies
├── .gitignore                    # Excludes venv, caches, secrets, and runtime data/ (SQLite/clips)
└── README.md
```

---

## 11. Installation Instructions (Windows)

### Prerequisites
- **Windows 10 / 11** (64-bit)
- **Python 3.12** (recommended — `mediapipe==0.10.21` provides prebuilt Windows wheels for Python 3.12 with `mp.solutions.face_mesh` and requires `protobuf<5`).
- A laptop webcam for live testing (the Teacher portal also includes a simulated classroom mode that works without a camera).

Install Python 3.12 if needed:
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

> **Important dependency note:** [`requirements.txt`](requirements.txt) pins `mediapipe==0.10.21`, `protobuf>=4.25.3,<5`, `streamlit>=1.37,<1.45`, and `streamlit-webrtc>=0.47,<0.60` so MediaPipe's legacy `mp.solutions.face_mesh` API and Streamlit's `st.fragment` run cleanly together without `protobuf` version conflicts on Windows.

---

## 13. How to Run the Project

### Run the Streamlit Web Application
```powershell
.\venv\Scripts\python.exe -m streamlit run main.py
```
Open **http://localhost:8501** in your browser (browser camera access works on `localhost`; remote hosts require HTTPS).

#### Demo Login Accounts
| Role | Username | Password |
|---|---|---|
| Teacher / Proctor | `teacher` | `teach123` |
| Student | `student1` (also `student2`, `student3`) | `pass1` (`pass2`, `pass3`) |

*(Demo authentication only. Configure custom accounts via the `EMOLEARN_USERS` JSON environment variable or replace `authenticate()` in `main.py` before any real deployment.)*

#### 2-Minute Demo Walkthrough
1. **Window A (Student):** Sign in as `student1` / `pass1`, check the consent box, click **START** on the webcam feed, and allow camera access.
2. **Window B (Teacher/Proctor):** Open a second browser window/profile, sign in as `teacher` / `teach123`, and enable **Run simulated classroom** in the sidebar:
   - Select `confusion_wave` → after ~15 s, cohort confusion crosses 40% and fires a high-priority pacing alert.
   - Select `exam_violations` → proctoring incidents appear for gaze-away, absence, and multiple faces (while brief 2 s glances are ignored).
3. **Live Exam Proctoring:** Switch to **Exam** mode and look away > 5 s, cover the camera > 4 s, or bring a second face into view to generate a logged incident with snapshot + ~10 s animated GIF clip.
4. Click **End session & get summary** (Student) or **End lecture & send summaries** (Teacher) to generate session summaries.

### Verify Modules Independently (No Camera Required)
```powershell
.\venv\Scripts\python.exe ivp_processor.py   # Runs 5 synthetic frames and prints TelemetryEvent JSON
.\venv\Scripts\python.exe agentic_ai.py      # Runs 17 virtual-time tests (proctoring, copilot, cohort, SQLite, GIF clips)
.\venv\Scripts\python.exe ml_inference.py    # Retrains/refreshes ./models on synthetic fallback data
```

---

## 14. Screenshots & Demonstration Video

All screenshots below were captured directly from the live Streamlit application running on Windows (`streamlit run main.py`).

### Dual-Login Portal (Student & Teacher/Proctor)
![Dual-Login Portal](screenshots/01-login-portal.png)

### Student Dashboard — Live WebRTC Webcam, Affect Levels, Timeline & AI Copilot
![Student Dashboard with Live Webcam and AI Copilot](screenshots/02-student-dashboard-live-webcam.jpg)

### Teacher / Proctor Dashboard — Exam Mode, Cohort Tracker, Alerts & Roster
![Teacher and Proctor Dashboard](screenshots/03-teacher-proctor-dashboard.png)

### Demonstration Video
- Watch or download the walkthrough recording once uploaded: [`demo/project-demo.mp4`](demo/project-demo.mp4) (see [`demo/README.md`](demo/README.md) for upload and size guidelines).

---

## 15. Model Training and Dataset Information

- **Bundled Pre-Trained Models (`models/*.joblib` & `daisee_features.csv`)**: Trained on the **800-sample synthetic DAiSEE-style fallback dataset** generated by `synthetic_dataset(n_samples=800, seed=42)` in [`ml_inference.py`](ml_inference.py). Predictions reflect the synthetic geometric/motion correlations rather than benchmarked real-world accuracy.
- **Gaze-Away Classifier (`models/anomaly_gaze_away.joblib`)**: Because the public DAiSEE dataset contains only affect labels and no proctoring labels, the gaze-away model is trained on synthetic geometry-derived labels combined with hard yaw/pitch rules.
- **Training on the Real DAiSEE Dataset**: Download [DAiSEE](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) (`Dataset/` and `Labels/TrainLabels.csv`) and run:
  ```powershell
  .\venv\Scripts\python.exe ml_inference.py `
      --daisee_root "path\to\DAiSEE\Dataset" `
      --labels_csv "path\to\DAiSEE\Labels\TrainLabels.csv" `
      --limit 200
  ```

---

## 16. Limitations

- **Synthetic Fallback Models by Default**: Unless retrained on the real DAiSEE video dataset (`--daisee_root` / `--labels_csv`), affect models rely on synthetic features and confidence values are not calibrated probabilities.
- **Synthetic Proctoring Labels**: DAiSEE has no proctoring ground truth, so gaze-away detection relies on synthetic geometry labels + hard yaw/pitch thresholds.
- **Advisory Flags Only**: Automated proctoring alerts are advisory; a human reviewer must verify every logged incident. Informed consent and data retention policies are required for any real deployment.
- **Single-Process Architecture**: Teacher and student portals share one in-process `AgenticAI` instance (`st.cache_resource`) and must connect to the same Streamlit server process.
- **Demo Authentication**: Built-in demo credentials in `main.py` are intended strictly for local academic demonstration and must be replaced with real identity/SSO authentication for production use.

---

## 17. Future Improvements

- Train and evaluate models on the full real DAiSEE dataset (and compare temporal architectures such as LSTM / 1D-CNN against Random Forest baselines).
- Collect labeled real-world proctoring data to replace the synthetic gaze-away model and add per-student neutral-pose calibration.
- Replace in-process shared state with Redis/WebSockets and PostgreSQL for multi-server classrooms.
- Integrate real authentication (OAuth/SSO) and LMS webhooks (Moodle/Canvas) for automated instructor notifications and adaptive study recommendations.
