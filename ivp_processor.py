"""
ivp_processor.py
Module 1: Advanced IVP & Perception Layer
=========================================

Turns a raw BGR webcam frame into (a) a 9-dimensional numeric feature vector and
(b) a standardized, JSON-serialisable *telemetry event* that the rest of the
system (ml_inference.py -> agentic_ai.py -> main.py) consumes.

IVP syllabus topics implemented
-------------------------------
  Unit 1  Image fundamentals ..... grayscale conversion, image as a matrix
  Unit 2  Image enhancement ...... histogram equalization (luminance channel)
  Unit 3  Spatial transforms ..... resizing, ROI localisation, solvePnP pose
  Unit 4  Morphology ............. opening / closing for mask clean-up
  Unit 5  Edge detection ......... Sobel gradient magnitude (edge density)
  Unit 7  Colour processing ...... BGR -> YCrCb -> BGR luminance equalization
  Unit 8  Video / motion ......... Farneback dense optical flow

Geometric affect descriptors (MediaPipe FaceMesh, 468 pts + 10 iris pts):
  EAR (eye aspect ratio), MAR (mouth aspect ratio), gaze ratio (iris position),
  head-pose angles (pitch / yaw / roll via cv2.solvePnP), plus a HOG texture
  descriptor.

Feature vector order (must match the trained models):
  [ear, mar, gaze, pitch, yaw, roll, edge_density, hog_energy, optical_flow_mag]

Telemetry event schema (see TelemetryEvent):
  student_id, timestamp, face_present, num_faces, dominant_emotion, confidence,
  anomaly_flags, plus per-dimension states and the raw feature dictionary.

Standalone self-test:
    python ivp_processor.py
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.feature import hog

try:  # MediaPipe is only needed for live perception; other modules import fine without it.
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None

# ---------------------------------------------------------------------------
# MediaPipe FaceMesh landmark index sets (refine_landmarks=True -> iris points)
# ---------------------------------------------------------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]
MOUTH = [61, 291, 39, 181, 0, 17]
NOSE_TIP, CHIN = 1, 152
LEFT_EYE_CORNER, RIGHT_EYE_CORNER = 33, 263
LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER = 61, 291

# Generic 3-D face model (mm). This model uses a y-UP / z-toward-viewer convention,
# whereas OpenCV camera space is y-DOWN / z-forward, so solvePnP returns a rotation
# that includes a fixed 180-degree flip about the x-axis. head_pose_angles() removes it.
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),        # nose tip
    (0.0, -63.6, -12.5),    # chin
    (-43.3, 32.7, -26.0),   # left eye corner
    (43.3, 32.7, -26.0),    # right eye corner
    (-28.9, -28.9, -24.1),  # left mouth corner
    (28.9, -28.9, -24.1),   # right mouth corner
], dtype=np.float64)
_MODEL_TO_CAMERA_FLIP = np.diag([1.0, -1.0, -1.0])

FEATURE_NAMES = [
    "ear", "mar", "gaze", "pitch", "yaw", "roll",
    "edge_density", "hog_energy", "optical_flow_mag",
]

# Anomaly flags produced directly by perception (geometry-only). ml_inference.py adds
# behavioural flags such as GAZE_AWAY / HEAD_TURNED.
FLAG_FACE_ABSENT = "FACE_ABSENT"
FLAG_MULTIPLE_FACES = "MULTIPLE_FACES"


# ---------------------------------------------------------------------------
# Telemetry event: the standardized message passed between all modules
# ---------------------------------------------------------------------------
@dataclass
class TelemetryEvent:
    """One perception sample. `to_dict()` / `to_json()` give the JSON-like form."""
    student_id: str
    timestamp: float                      # epoch seconds
    face_present: bool
    num_faces: int = 0
    dominant_emotion: str = "Unknown"     # Engaged | Bored | Confused | Frustrated | Neutral | Unknown
    confidence: float = 0.0               # 0..1
    anomaly_flags: List[str] = field(default_factory=list)
    states: Dict[str, int] = field(default_factory=dict)          # DAiSEE levels 0..3
    state_scores: Dict[str, float] = field(default_factory=dict)  # expected level 0..3
    features: Dict[str, float] = field(default_factory=dict)      # named 9-D vector
    source: str = "webcam"                # webcam | snapshot | simulated

    def to_dict(self) -> dict:
        d = asdict(self)
        d["iso_time"] = datetime.fromtimestamp(self.timestamp, tz=timezone.utc).isoformat()
        d["confidence"] = round(float(self.confidence), 4)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def with_updates(self, **kwargs) -> "TelemetryEvent":
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# Per-frame feature container
# ---------------------------------------------------------------------------
@dataclass
class IVPFeatures:
    """Everything the IVP pipeline extracts from one frame."""
    face_present: bool = False
    num_faces: int = 0
    ear: float = 0.0
    mar: float = 0.0
    gaze: float = 0.5
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    edge_density: float = 0.0
    hog_energy: float = 0.0
    optical_flow_mag: float = 0.0
    hist_eq_frame: Optional[np.ndarray] = None
    roi_face_bbox: Optional[tuple] = None
    annotated_frame: Optional[np.ndarray] = None

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.ear, self.mar, self.gaze,
            self.pitch, self.yaw, self.roll,
            self.edge_density, self.hog_energy, self.optical_flow_mag,
        ], dtype=np.float32)

    def to_feature_dict(self) -> Dict[str, float]:
        return {n: round(float(v), 4) for n, v in zip(FEATURE_NAMES, self.to_vector())}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(landmarks, idxs) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idxs]
    vertical = _dist(p2, p6) + _dist(p3, p5)
    horizontal = 2.0 * _dist(p1, p4)
    return vertical / horizontal if horizontal else 0.0


def mouth_aspect_ratio(landmarks, idxs) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idxs]
    vertical = _dist(p3, p6) + _dist(p4, p5)
    horizontal = 2.0 * _dist(p1, p2)
    return vertical / horizontal if horizontal else 0.0


def gaze_ratio(landmarks, eye_idxs, iris_idxs) -> float:
    """Horizontal iris position inside the eye: 0 = one corner, 0.5 = centred, 1 = other."""
    left_corner = landmarks[eye_idxs[0]]
    right_corner = landmarks[eye_idxs[3]]
    iris_pts = [landmarks[i] for i in iris_idxs]
    iris_x = sum(p[0] for p in iris_pts) / len(iris_pts)
    eye_width = right_corner[0] - left_corner[0]
    if abs(eye_width) < 1e-6:
        return 0.5
    return float(np.clip((iris_x - left_corner[0]) / eye_width, 0.0, 1.0))


def head_pose_angles(landmarks_px, frame_shape) -> Tuple[float, float, float]:
    """
    Head pose via cv2.solvePnP. Returns (pitch, yaw, roll) in degrees where
      pitch = nodding up/down (x-axis), yaw = turning left/right (y-axis),
      roll  = in-plane head tilt (z-axis); all ~0 for a frontal face.

    NOTE: the generic 3-D model is y-up / z-toward-viewer while OpenCV camera space
    is y-down / z-forward, so solvePnP's rotation carries a constant 180-degree flip
    about x. We undo it (diag(1,-1,-1)) before Euler decomposition; without this the
    naive atan2 decomposition mislabels the axes (yaw would measure head tilt).
    """
    image_points = np.array([
        landmarks_px[NOSE_TIP], landmarks_px[CHIN],
        landmarks_px[LEFT_EYE_CORNER], landmarks_px[RIGHT_EYE_CORNER],
        landmarks_px[LEFT_MOUTH_CORNER], landmarks_px[RIGHT_MOUTH_CORNER],
    ], dtype=np.float64)
    h, w = frame_shape[:2]
    camera_matrix = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        MODEL_POINTS_3D, image_points, camera_matrix, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(_MODEL_TO_CAMERA_FLIP @ rmat)[0]
    return float(angles[0]), float(angles[1]), float(angles[2])


def to_px(landmark, w, h):
    return (landmark.x * w, landmark.y * h)


# ---------------------------------------------------------------------------
# Main processor
# ---------------------------------------------------------------------------
class IVPProcessor:
    """
    Stateful frame-by-frame IVP pipeline (keeps the previous gray frame for optical flow).
    Create ONE instance per video stream / thread (MediaPipe graphs are not thread-safe).
    """

    def __init__(self, max_num_faces: int = 3, draw_overlay: bool = True,
                 static_image_mode: bool = False, process_width: Optional[int] = 480):
        if mp is None or not hasattr(mp, "solutions"):
            raise RuntimeError(
                "MediaPipe FaceMesh (legacy `mp.solutions` API) is unavailable. "
                "Install the pinned version: `pip install mediapipe==0.10.14` "
                "(newer releases removed `mp.solutions`)."
            )
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.prev_gray: Optional[np.ndarray] = None
        self.draw_overlay = draw_overlay
        self.process_width = process_width

    # ---- Unit 3: spatial transform (resize, keeps aspect ratio) ----
    def resize_for_processing(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.process_width or frame_bgr.shape[1] <= self.process_width:
            return frame_bgr
        scale = self.process_width / frame_bgr.shape[1]
        return cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # ---- Units 2 & 7: histogram equalization on the luminance channel only ----
    def histogram_equalize(self, frame_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    # ---- Unit 5: Sobel gradient magnitude ----
    def sobel_edge_density(self, gray_roi: np.ndarray) -> float:
        if gray_roi is None or gray_roi.size == 0:
            return 0.0
        gx = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.mean(cv2.magnitude(gx, gy)))

    # ---- HOG texture descriptor ----
    def hog_energy(self, gray_roi: np.ndarray) -> float:
        if gray_roi is None or gray_roi.size == 0:
            return 0.0
        roi = cv2.resize(gray_roi, (64, 64))
        fd = hog(roi, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), feature_vector=True)
        return float(np.mean(fd))

    # ---- Unit 8: dense optical flow ----
    def optical_flow_magnitude(self, gray_frame: np.ndarray) -> float:
        if self.prev_gray is None or self.prev_gray.shape != gray_frame.shape:
            self.prev_gray = gray_frame
            return 0.0
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray_frame, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3,
            poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        self.prev_gray = gray_frame
        return float(np.mean(mag))

    # ---- Unit 4: morphological clean-up (opening + closing) ----
    def morph_clean(self, mask: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def _bbox(pts, w, h) -> Tuple[int, int, int, int]:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (max(int(min(xs)), 0), max(int(min(ys)), 0),
                min(int(max(xs)), w), min(int(max(ys)), h))

    def process_frame(self, frame_bgr: np.ndarray) -> IVPFeatures:
        """Run the full pipeline on one frame. Multi-face aware: features come from the
        largest face; `num_faces` reports how many were visible."""
        feats = IVPFeatures()
        frame_bgr = self.resize_for_processing(frame_bgr)
        h, w = frame_bgr.shape[:2]

        enhanced = self.histogram_equalize(frame_bgr)           # Units 2/7
        feats.hist_eq_frame = enhanced
        gray_full = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)  # Unit 1
        feats.optical_flow_mag = self.optical_flow_magnitude(gray_full)  # Unit 8

        results = self.face_mesh.process(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
        annotated = frame_bgr.copy()
        faces = results.multi_face_landmarks or []
        feats.num_faces = len(faces)

        if faces:
            feats.face_present = True
            all_pts = [[to_px(lm, w, h) for lm in f.landmark] for f in faces]
            boxes = [self._bbox(p, w, h) for p in all_pts]
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
            main = int(np.argmax(areas))
            pts, box = all_pts[main], boxes[main]

            feats.ear = (eye_aspect_ratio(pts, LEFT_EYE) + eye_aspect_ratio(pts, RIGHT_EYE)) / 2.0
            feats.mar = mouth_aspect_ratio(pts, MOUTH)
            feats.gaze = (gaze_ratio(pts, LEFT_EYE, LEFT_IRIS) +
                          gaze_ratio(pts, RIGHT_EYE, RIGHT_IRIS)) / 2.0
            feats.pitch, feats.yaw, feats.roll = head_pose_angles(pts, frame_bgr.shape)

            x1, y1, x2, y2 = box
            feats.roi_face_bbox = box
            face_roi_gray = gray_full[y1:y2, x1:x2]
            feats.edge_density = self.sobel_edge_density(face_roi_gray)   # Unit 5
            feats.hog_energy = self.hog_energy(face_roi_gray)

            if self.draw_overlay:
                for i, b in enumerate(boxes):
                    colour = (60, 200, 60) if i == main else (0, 0, 255)
                    cv2.rectangle(annotated, (b[0], b[1]), (b[2], b[3]), colour, 1)
                for i in (*LEFT_EYE, *RIGHT_EYE, *MOUTH, NOSE_TIP, CHIN):
                    cv2.circle(annotated, (int(pts[i][0]), int(pts[i][1])), 1, (0, 255, 0), -1)

        feats.annotated_frame = annotated
        return feats

    def make_telemetry(self, student_id: str, feats: IVPFeatures,
                       source: str = "webcam") -> TelemetryEvent:
        """Standardized event with perception-level flags. Emotion fields are filled in by
        ml_inference.InferenceEngine.annotate()."""
        flags: List[str] = []
        if not feats.face_present:
            flags.append(FLAG_FACE_ABSENT)
        if feats.num_faces > 1:
            flags.append(FLAG_MULTIPLE_FACES)
        return TelemetryEvent(
            student_id=student_id, timestamp=time.time(),
            face_present=feats.face_present, num_faces=feats.num_faces,
            anomaly_flags=flags, features=feats.to_feature_dict(), source=source,
        )

    def close(self):
        self.face_mesh.close()


# ---------------------------------------------------------------------------
# HUD overlay (drawn on the live student feed)
# ---------------------------------------------------------------------------
_EMOTION_COLOURS = {
    "Engaged": (80, 200, 80), "Bored": (200, 160, 60), "Confused": (0, 170, 255),
    "Frustrated": (60, 60, 230), "Neutral": (200, 200, 200), "Unknown": (150, 150, 150),
}


def draw_state_overlay(frame_bgr: np.ndarray, event: TelemetryEvent,
                       score: Optional[float] = None) -> np.ndarray:
    """Draw the dominant emotion state, confidence, engagement score and flags on a frame."""
    out = frame_bgr
    colour = _EMOTION_COLOURS.get(event.dominant_emotion, (200, 200, 200))
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (25, 25, 25), -1)
    label = f"{event.dominant_emotion} ({event.confidence * 100:.0f}%)"
    if score is not None:
        label += f"  |  Engagement {score:.0f}/100"
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    if event.anomaly_flags:
        txt = " ".join(event.anomaly_flags)
        cv2.rectangle(out, (0, out.shape[0] - 26), (out.shape[1], out.shape[0]), (20, 20, 120), -1)
        cv2.putText(out, txt, (8, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("[ivp_processor] self-test on 5 synthetic frames (no face expected)...")
    proc = IVPProcessor(draw_overlay=False)
    rng = np.random.default_rng(0)
    for i in range(5):
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        f = proc.process_frame(frame)
        ev = proc.make_telemetry("selftest", f, source="synthetic")
        print(f"frame {i}: faces={f.num_faces} flags={ev.anomaly_flags}")
    print(ev.to_json())
    proc.close()
    print("[ivp_processor] OK")
