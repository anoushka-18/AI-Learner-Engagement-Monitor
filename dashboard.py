"""
dashboard.py
Live web dashboard server for the Agentic Engagement Monitor.

Streams the annotated webcam feed (MediaPipe FaceMesh + OpenCV IVP overlay)
over MJPEG at /video_feed and exposes live ML predictions + Agentic AI state
at /api/state, serving ui.html at /.

Usage:
    # Live webcam dashboard (default)
    python dashboard.py

    # Demo mode (synthetic frames, no camera needed)
    python dashboard.py --source demo

    # Recorded video file
    python dashboard.py --source video --video_path clip.mp4
"""

import argparse
import http.server
import json
import os
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np

from agentic_ai import EngagementAgent, EscalationLevel
from ivp_processor import IVPProcessor
from ml_inference import EngagementModel, LABEL_NAMES, MODEL_DIR

DEFAULT_PORT = 8000

ACTION_DISPLAY = {
    "nudge_learner": {
        "title": "NUDGE LEARNER TO REFOCUS",
        "recommendation": (
            "Engagement dipped briefly. Prompt the learner with a quick check-in "
            "question or highlight the key point on screen."
        ),
    },
    "suggest_break": {
        "title": "SUGGEST SHORT BREAK",
        "recommendation": (
            "Sustained low engagement detected. Recommend a 5-minute break or "
            "switch to a short interactive activity to restore focus."
        ),
    },
    "adjust_content_difficulty": {
        "title": "ADJUST CONTENT DIFFICULTY",
        "recommendation": (
            "Elevated confusion or frustration detected. Slow down the pace and "
            "revisit the concept with a simpler explanation or worked example."
        ),
    },
    "alert_instructor": {
        "title": "INSTRUCTOR INTERVENTION ALERT",
        "recommendation": (
            "Learner attention or face presence has been lost for an extended period. "
            "Check in with the learner directly."
        ),
    },
}

LEVEL_LABELS = {
    EscalationLevel.NONE: ("LOW", "good"),
    EscalationLevel.NUDGE: ("LOW-MOD", "warning"),
    EscalationLevel.BREAK_SUGGESTION: ("MODERATE", "warning"),
    EscalationLevel.CONTENT_ADJUST: ("HIGH", "danger"),
    EscalationLevel.INSTRUCTOR_ALERT: ("CRITICAL", "danger"),
}


def ensure_model() -> EngagementModel:
    if not os.path.isdir(MODEL_DIR) or not os.listdir(MODEL_DIR):
        print("[dashboard] No trained model found in ./models -> training fallback model...")
        from ml_inference import synthetic_dataset

        model = EngagementModel()
        model.fit(synthetic_dataset())
        model.save()
        return model
    return EngagementModel.load(MODEL_DIR)


def open_camera(camera_index: int = 0) -> Optional[cv2.VideoCapture]:
    """Open webcam cleanly on Windows (preferring DirectShow) and other OSes."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


class LiveMonitorEngine:
    """Runs IVPProcessor -> EngagementModel -> EngagementAgent in a background thread."""

    def __init__(self, source: str = "webcam", video_path: Optional[str] = None,
                 camera_index: int = 0):
        self.source = source
        self.video_path = video_path
        self.camera_index = camera_index

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

        self.start_time = time.time()
        self.frames_analysed = 0
        self.camera_available = False
        self.camera_message = "Initializing camera..."
        self.face_present = False
        self._prev_face_present: Optional[bool] = None

        self.percentages: Dict[str, int] = {
            "engagement": 0,
            "boredom": 0,
            "confusion": 0,
            "frustration": 0,
        }
        self.raw_prediction: Dict[str, int] = {
            "engagement": 0,
            "boredom": 0,
            "confusion": 0,
            "frustration": 0,
        }
        self.confidence = 0
        self.overall_engagement = 0
        self.total_interventions = 0
        self.latest_action_title = "INITIALIZING PIPELINE"
        self.latest_action_reason = "Waiting for live frames from the video stream."
        self.latest_recommendation = "Starting real-time learner engagement monitoring..."
        self.intervention_level = "LOW"
        self.intervention_class = "good"
        self.ivp_metrics: Dict[str, float] = {
            "ear": 0.0,
            "mar": 0.0,
            "gaze": 0.5,
            "pitch": 0.0,
            "yaw": 0.0,
            "roll": 0.0,
            "optical_flow_mag": 0.0,
        }
        self.events: deque = deque(maxlen=12)
        self.engagement_history: deque = deque(maxlen=45)

        self._add_event("Dashboard engine initialized", "SYSTEM")

    def _add_event(self, message: str, event_type: str = "NORMAL"):
        now = datetime.now().strftime("%H:%M:%S")
        self.events.appendleft({
            "time": now,
            "message": message,
            "type": event_type,
        })

    def start(self):
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _compute_smooth_scores(self, model: EngagementModel, vec: np.ndarray):
        """Return (raw_pred, percentages_dict, confidence_pct) using predict_proba."""
        raw_pred = model.predict(vec)
        probas = model.predict_proba(vec)

        pcts: Dict[str, int] = {}
        conf_vals: List[float] = []
        for label in LABEL_NAMES:
            clf = model.models[label]
            probs = probas[label]
            expected = float(np.dot(clf.classes_, probs))
            pcts[label] = int(round(max(0.0, min(100.0, (expected / 3.0) * 100.0))))
            conf_vals.append(float(np.max(probs)))

        confidence = int(round((sum(conf_vals) / len(conf_vals)) * 100.0)) if conf_vals else 0
        return raw_pred, pcts, confidence

    def _run_loop(self):
        processor = IVPProcessor(draw_overlay=True)
        model = ensure_model()
        agent = EngagementAgent(window_size=60, cooldown_seconds=15.0, verbose=False)

        with self._lock:
            self._add_event("ML models loaded (4 classifiers + scaler)", "SYSTEM")

        cap: Optional[cv2.VideoCapture] = None
        if self.source == "webcam":
            cap = open_camera(self.camera_index)
            with self._lock:
                if cap is not None:
                    self.camera_available = True
                    self.camera_message = "Webcam active"
                    self._add_event("Live webcam connected", "SYSTEM")
                else:
                    self.camera_available = False
                    self.camera_message = (
                        "Could not open laptop webcam. Check Windows Camera privacy "
                        "settings or close other apps using the camera."
                    )
                    self._add_event("Webcam unavailable", "ALERT")
        elif self.source == "video":
            cap = cv2.VideoCapture(self.video_path or "")
            with self._lock:
                if cap.isOpened():
                    self.camera_available = True
                    self.camera_message = f"Playing video: {os.path.basename(self.video_path or '')}"
                    self._add_event("Video file opened", "SYSTEM")
                else:
                    self.camera_available = False
                    self.camera_message = f"Could not open video file: {self.video_path}"
                    self._add_event("Video file unavailable", "ALERT")
        else:
            with self._lock:
                self.camera_available = True
                self.camera_message = "Demo mode (synthetic frames)"
                self._add_event("Running in synthetic demo mode", "SYSTEM")

        rng = np.random.default_rng(0)
        last_history_push = 0.0

        try:
            while not self._stop_event.is_set():
                if self.source in ("webcam", "video"):
                    if cap is None:
                        time.sleep(0.5)
                        continue
                    ok, frame = cap.read()
                    if not ok:
                        if self.source == "video":
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        with self._lock:
                            self.camera_available = False
                            self.camera_message = "Camera stream interrupted."
                        time.sleep(0.5)
                        continue
                    if self.source == "webcam":
                        frame = cv2.flip(frame, 1)
                else:
                    frame = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
                    time.sleep(0.05)

                feats = processor.process_frame(frame)
                vec = feats.to_vector()
                raw_pred, pcts, confidence = self._compute_smooth_scores(model, vec)
                action = agent.step(raw_pred, face_present=feats.face_present)

                display = feats.annotated_frame if feats.annotated_frame is not None else frame
                ok_jpg, buf = cv2.imencode(
                    ".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                )
                jpg_bytes = buf.tobytes() if ok_jpg else None

                now = time.time()
                mean_state = agent.memory.mean_state()
                overall_eng = int(round(max(0.0, min(100.0, (mean_state["engagement"] / 3.0) * 100.0))))

                with self._lock:
                    self.frames_analysed += 1
                    self.face_present = feats.face_present
                    self.raw_prediction = raw_pred
                    self.percentages = pcts
                    self.confidence = confidence
                    self.overall_engagement = overall_eng
                    self.total_interventions = len(agent.memory.action_log)
                    self.ivp_metrics = {
                        "ear": round(feats.ear, 3),
                        "mar": round(feats.mar, 3),
                        "gaze": round(feats.gaze, 3),
                        "pitch": round(feats.pitch, 1),
                        "yaw": round(feats.yaw, 1),
                        "roll": round(feats.roll, 1),
                        "optical_flow_mag": round(feats.optical_flow_mag, 2),
                    }

                    if self._prev_face_present is not feats.face_present:
                        self._prev_face_present = feats.face_present
                        if feats.face_present:
                            self._add_event("Face landmarks locked via MediaPipe", "NORMAL")
                        else:
                            self._add_event("No face detected in frame", "ALERT")

                    if action is not None:
                        info = ACTION_DISPLAY.get(action.name, {
                            "title": action.name.replace("_", " ").upper(),
                            "recommendation": action.reason,
                        })
                        self.latest_action_title = info["title"]
                        self.latest_action_reason = action.reason
                        self.latest_recommendation = info["recommendation"]
                        lvl_label, lvl_cls = LEVEL_LABELS.get(action.level, ("MODERATE", "warning"))
                        self.intervention_level = lvl_label
                        self.intervention_class = lvl_cls
                        self._add_event(f"{info['title']}: {action.reason}", "AI")
                        print(f"[agent-action] {action.name} -> {action.reason}")
                    elif feats.face_present and raw_pred["engagement"] >= 2 and raw_pred["frustration"] < 2 and raw_pred["confusion"] < 2:
                        self.latest_action_title = "CONTINUE CURRENT INSTRUCTION"
                        self.latest_action_reason = (
                            f"Learner engagement is healthy (level {raw_pred['engagement']}/3) "
                            "and negative affect indicators are low."
                        )
                        self.latest_recommendation = (
                            "Learner engagement is currently healthy. Continue with the current teaching strategy."
                        )
                        self.intervention_level = "LOW"
                        self.intervention_class = "good"
                    elif not feats.face_present and self.latest_action_title == "INITIALIZING PIPELINE":
                        self.latest_action_title = "WAITING FOR LEARNER FACE"
                        self.latest_action_reason = (
                            "Live video stream is active, but no face landmarks are currently detected."
                        )
                        self.latest_recommendation = (
                            "Position your face clearly in front of the webcam to start real-time engagement analysis."
                        )
                    elif feats.face_present and self.latest_action_title in ("INITIALIZING PIPELINE", "WAITING FOR LEARNER FACE"):
                        self.latest_action_title = "MONITORING LEARNER"
                        self.latest_action_reason = (
                            f"Face detected. Tracking engagement ({pcts['engagement']}%) and affect indicators."
                        )
                        self.latest_recommendation = (
                            "Continue monitoring learner behaviour for changes."
                        )

                    if now - last_history_push >= 1.0:
                        self.engagement_history.append(pcts["engagement"])
                        last_history_push = now

                    if jpg_bytes is not None:
                        self._latest_jpeg = jpg_bytes
                        self._frame_seq += 1
                        self._frame_cond.notify_all()
        finally:
            if cap is not None:
                cap.release()
            processor.close()

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0):
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._frame_seq != last_seq or self._stop_event.is_set(),
                timeout=timeout,
            )
            return self._latest_jpeg, self._frame_seq

    def get_state(self) -> dict:
        with self._lock:
            return {
                "source": self.source,
                "camera_available": self.camera_available,
                "camera_message": self.camera_message,
                "face_present": self.face_present,
                "percentages": dict(self.percentages),
                "raw_prediction": dict(self.raw_prediction),
                "confidence": self.confidence,
                "overall_engagement": self.overall_engagement,
                "session_duration_s": int(time.time() - self.start_time),
                "frames_analysed": self.frames_analysed,
                "total_interventions": self.total_interventions,
                "agent": {
                    "action": self.latest_action_title,
                    "reason": self.latest_action_reason,
                    "recommendation": self.latest_recommendation,
                    "intervention_level": self.intervention_level,
                    "intervention_class": self.intervention_class,
                },
                "ivp": dict(self.ivp_metrics),
                "history": list(self.engagement_history),
                "events": list(self.events),
            }


def make_handler(engine: LiveMonitorEngine):
    class DashboardHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            # Keep terminal output focused on startup & agent actions
            pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self.path = "/ui.html"
                return super().do_GET()

            if self.path.startswith("/api/state"):
                payload = json.dumps(engine.get_state()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/video_feed"):
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                last_seq = -1
                try:
                    while not engine._stop_event.is_set():
                        jpg, last_seq = engine.wait_for_frame(last_seq, timeout=1.0)
                        if jpg is None:
                            continue
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return

            return super().do_GET()

    return DashboardHandler


def main():
    parser = argparse.ArgumentParser(description="Live AI Learner Intelligence Dashboard")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--source", choices=["webcam", "video", "demo"], default="webcam")
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not automatically open the browser tab")
    args = parser.parse_args()

    if args.source == "video" and not args.video_path:
        parser.error("--source video requires --video_path")

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    engine = LiveMonitorEngine(
        source=args.source,
        video_path=args.video_path,
        camera_index=args.camera_index,
    )
    engine.start()

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        make_handler(engine),
    )
    url = f"http://127.0.0.1:{args.port}"

    print("=" * 55)
    print("AI Learner Intelligence Dashboard (Live Pipeline)")
    print("=" * 55)
    print(f"Mode:          {args.source}")
    print(f"Dashboard URL: {url}")
    print("Press Ctrl+C to stop the dashboard and release the camera.")
    print("=" * 55)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] Shutting down...")
    finally:
        engine.stop()
        server.server_close()


if __name__ == "__main__":
    main()
