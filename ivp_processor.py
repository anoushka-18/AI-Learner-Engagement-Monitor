"""
ivp_processor.py
Module 1: Image & Video Processing Pipeline

Implements IVP syllabus units on a live/recorded face video stream:
  Unit 1 - Image fundamentals (grayscale conversion, image as matrix)
  Unit 2 - Image enhancement (histogram equalization)
  Unit 3 - Image transforms (geometric/spatial transform via solvePnP,
           face alignment/crop)
  Unit 4 - Morphological processing (opening/closing for mask cleanup)
  Unit 5 - Edge detection (Sobel gradient magnitude)
  Unit 7 - Color image processing (BGR->YCrCb->BGR enhancement,
           BGR->Gray for texture/edge ops)
  Unit 8 - Video / motion (Farneback dense optical flow)

Also extracts geometric affect-relevant descriptors (EAR, MAR, gaze ratio,
head pose) via MediaPipe FaceMesh landmarks, and a HOG texture descriptor.

Run standalone for a quick self-test:
    python3 ivp_processor.py
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from skimage.feature import hog

# ---------------------------------------------------------------------
# MediaPipe FaceMesh landmark index sets (refine_landmarks=True -> iris)
# ---------------------------------------------------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]
MOUTH = [61, 291, 39, 181, 0, 17]
NOSE_TIP, CHIN = 1, 152
LEFT_EYE_CORNER, RIGHT_EYE_CORNER = 33, 263
LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER = 61, 291

MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
], dtype=np.float64)

FEATURE_NAMES = [
    "ear", "mar", "gaze", "pitch", "yaw", "roll",
    "edge_density", "hog_energy", "optical_flow_mag",
]


@dataclass
class IVPFeatures:
    """Container for one frame's extracted IVP feature set."""
    face_present: bool = False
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


# ---------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------
def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(landmarks, idxs):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idxs]
    vertical = _dist(p2, p6) + _dist(p3, p5)
    horizontal = 2.0 * _dist(p1, p4)
    return vertical / horizontal if horizontal else 0.0


def mouth_aspect_ratio(landmarks, idxs):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idxs]
    vertical = _dist(p3, p6) + _dist(p4, p5)
    horizontal = 2.0 * _dist(p1, p2)
    return vertical / horizontal if horizontal else 0.0


def gaze_ratio(landmarks, eye_idxs, iris_idxs):
    left_corner = landmarks[eye_idxs[0]]
    right_corner = landmarks[eye_idxs[3]]
    iris_pts = [landmarks[i] for i in iris_idxs]
    iris_x = sum(p[0] for p in iris_pts) / len(iris_pts)
    eye_width = right_corner[0] - left_corner[0]
    if abs(eye_width) < 1e-6:
        return 0.5
    return (iris_x - left_corner[0]) / eye_width


def head_pose_angles(landmarks_px, frame_shape):
    image_points = np.array([
        landmarks_px[NOSE_TIP], landmarks_px[CHIN],
        landmarks_px[LEFT_EYE_CORNER], landmarks_px[RIGHT_EYE_CORNER],
        landmarks_px[LEFT_MOUTH_CORNER], landmarks_px[RIGHT_MOUTH_CORNER],
    ], dtype=np.float64)
    h, w = frame_shape[:2]
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))
    ok, rvec, _ = cv2.solvePnP(
        MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    pitch = math.degrees(math.atan2(-rmat[2, 0], sy))
    yaw = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
    roll = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
    return pitch, yaw, roll


def to_px(landmark, w, h):
    return (landmark.x * w, landmark.y * h)


# ---------------------------------------------------------------------
# Main processor class
# ---------------------------------------------------------------------
class IVPProcessor:
    """
    Classical + geometric IVP pipeline applied to a video stream, frame
    by frame. Stateful across frames (keeps previous grayscale frame for
    optical flow).
    """

    def __init__(self, max_num_faces: int = 1, draw_overlay: bool = True):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.prev_gray: Optional[np.ndarray] = None
        self.draw_overlay = draw_overlay

    # ---- Unit 2: histogram-based enhancement (luminance channel only) ----
    def histogram_equalize(self, frame_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    # ---- Unit 5: edge detection (Sobel gradient magnitude) ----
    def sobel_edge_density(self, gray_roi: np.ndarray) -> float:
        if gray_roi is None or gray_roi.size == 0:
            return 0.0
        gx = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return float(np.mean(mag))

    # ---- Texture/gradient histogram feature (HOG) ----
    def hog_energy(self, gray_roi: np.ndarray) -> float:
        if gray_roi is None or gray_roi.size == 0:
            return 0.0
        roi = cv2.resize(gray_roi, (64, 64))
        fd = hog(
            roi, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), feature_vector=True,
        )
        return float(np.mean(fd))

    # ---- Unit 8: motion estimation (dense optical flow) ----
    def optical_flow_magnitude(self, gray_frame: np.ndarray) -> float:
        if self.prev_gray is None or self.prev_gray.shape != gray_frame.shape:
            self.prev_gray = gray_frame
            return 0.0
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray_frame, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        self.prev_gray = gray_frame
        return float(np.mean(mag))

    # ---- Unit 4: morphological cleanup (opening + closing) ----
    def morph_clean(self, mask: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def process_frame(self, frame_bgr: np.ndarray) -> IVPFeatures:
        feats = IVPFeatures()
        h, w = frame_bgr.shape[:2]

        # Unit 2/7: enhancement in color space, then grayscale (Unit 1)
        enhanced = self.histogram_equalize(frame_bgr)
        feats.hist_eq_frame = enhanced
        gray_full = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

        # Unit 8: whole-frame motion energy (independent of face detection)
        feats.optical_flow_mag = self.optical_flow_magnitude(gray_full)

        rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        annotated = frame_bgr.copy()

        if results.multi_face_landmarks:
            feats.face_present = True
            landmarks = results.multi_face_landmarks[0]
            pts = [to_px(lm, w, h) for lm in landmarks.landmark]

            left_ear = eye_aspect_ratio(pts, LEFT_EYE)
            right_ear = eye_aspect_ratio(pts, RIGHT_EYE)
            feats.ear = (left_ear + right_ear) / 2.0

            feats.mar = mouth_aspect_ratio(pts, MOUTH)

            left_gaze = gaze_ratio(pts, LEFT_EYE, LEFT_IRIS)
            right_gaze = gaze_ratio(pts, RIGHT_EYE, RIGHT_IRIS)
            feats.gaze = (left_gaze + right_gaze) / 2.0

            feats.pitch, feats.yaw, feats.roll = head_pose_angles(
                pts, frame_bgr.shape
            )

            # Unit 3: spatial transform -> ROI localization (face bbox)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, x2 = max(int(min(xs)), 0), min(int(max(xs)), w)
            y1, y2 = max(int(min(ys)), 0), min(int(max(ys)), h)
            feats.roi_face_bbox = (x1, y1, x2, y2)
            face_roi_gray = gray_full[y1:y2, x1:x2]

            # Unit 5: edge density on the localized ROI
            feats.edge_density = self.sobel_edge_density(face_roi_gray)
            # HOG texture descriptor on the same ROI
            feats.hog_energy = self.hog_energy(face_roi_gray)

            if self.draw_overlay:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (60, 200, 60), 1)
                for i in (*LEFT_EYE, *RIGHT_EYE, *MOUTH, NOSE_TIP, CHIN):
                    cv2.circle(annotated, (int(pts[i][0]), int(pts[i][1])),
                               1, (0, 255, 0), -1)

        feats.annotated_frame = annotated
        return feats

    def close(self):
        self.face_mesh.close()


# ---------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("[ivp_processor] Self-test: running on 5 synthetic frames...")
    processor = IVPProcessor(draw_overlay=False)
    rng = np.random.default_rng(0)
    for i in range(5):
        synthetic = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        f = processor.process_frame(synthetic)
        print(f"frame {i}: face_present={f.face_present} "
              f"vector={f.to_vector()}")
    processor.close()
    print("[ivp_processor] OK")
