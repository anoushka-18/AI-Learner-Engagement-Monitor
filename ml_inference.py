"""
ml_inference.py
Module 2: Machine Learning Inference Engine
===========================================

Maps the 9-D IVP feature vector (ivp_processor.FEATURE_NAMES) to
  * the four DAiSEE affect dimensions - Engagement, Boredom, Confusion,
    Frustration - each an ordinal level 0..3 (one RandomForest per dimension), and
  * a proctoring anomaly signal - probability the student is looking away from the
    screen (binary RandomForest) combined with hard geometric rules.

Robustness - three fallback tiers, so the app ALWAYS runs:
  1. "trained"    : load ./models/*.joblib (trained on real DAiSEE features or synthetic)
  2. "synthetic"  : models missing / incompatible with the installed scikit-learn ->
                    train on the synthetic dataset (saved to ./models only when files
                    were missing; never overwrites your existing models)
  3. "heuristic"  : scikit-learn unavailable or training fails -> deterministic rules

NOTE on DAiSEE: the public dataset labels affect only; it has no proctoring labels, so
the gaze-away classifier is always trained on synthetic geometry-derived labels (a
documented limitation - collect labelled proctoring data to replace it).

CLI (train / refresh models):
    python ml_inference.py                              # synthetic data
    python ml_inference.py --daisee_root DAiSEE/Dataset --labels_csv DAiSEE/Labels/TrainLabels.csv
"""

from __future__ import annotations

import glob
import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ivp_processor import (FEATURE_NAMES, TelemetryEvent, FLAG_FACE_ABSENT,
                           FLAG_MULTIPLE_FACES)

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    SKLEARN_OK = True
except ImportError:  # pragma: no cover
    SKLEARN_OK = False

try:
    from sklearn.exceptions import InconsistentVersionWarning
except ImportError:  # older scikit-learn
    InconsistentVersionWarning = UserWarning  # type: ignore

LABEL_NAMES = ["engagement", "boredom", "confusion", "frustration"]
EMOTION_FOR_LABEL = {"boredom": "Bored", "confusion": "Confused", "frustration": "Frustrated"}
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ANOMALY_FILE = "anomaly_gaze_away.joblib"

FLAG_GAZE_AWAY = "GAZE_AWAY"
# Hard geometric limits (degrees / ratio): beyond these we flag regardless of the classifier.
HARD_YAW_DEG, HARD_PITCH_DEG = 35.0, 30.0
GAZE_AWAY_PROB_THRESHOLD = 0.6


# ---------------------------------------------------------------------------
# DAiSEE feature extraction (video -> tabular row)  [unchanged behaviour]
# ---------------------------------------------------------------------------
def extract_features_from_video(video_path: str, sample_every_n: int = 5) -> np.ndarray:
    """Mean 9-D feature vector over sampled frames of a clip (one row per DAiSEE clip)."""
    import cv2
    from ivp_processor import IVPProcessor

    processor = IVPProcessor(draw_overlay=False, static_image_mode=False, max_num_faces=1)
    cap = cv2.VideoCapture(video_path)
    vectors, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_every_n == 0:
            feats = processor.process_frame(frame)
            if feats.face_present:
                vectors.append(feats.to_vector())
        idx += 1
    cap.release()
    processor.close()
    if not vectors:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    return np.mean(np.vstack(vectors), axis=0)


def build_dataset_from_daisee(daisee_root: str, labels_csv: str, split: str = "Train",
                              out_csv: Optional[str] = None,
                              limit: Optional[int] = None) -> pd.DataFrame:
    """Run the IVP pipeline over DAiSEE clips and pair each with its 0-3 labels."""
    labels = pd.read_csv(labels_csv)
    labels.columns = [c.strip() for c in labels.columns]
    split_dir = os.path.join(daisee_root, split)
    clip_paths = (glob.glob(os.path.join(split_dir, "**", "*.mp4"), recursive=True) +
                  glob.glob(os.path.join(split_dir, "**", "*.avi"), recursive=True))
    if limit:
        clip_paths = clip_paths[:limit]

    rows = []
    for path in clip_paths:
        clip_id = os.path.splitext(os.path.basename(path))[0]
        match = labels[labels["ClipID"].str.contains(clip_id, na=False)]
        if match.empty:
            continue
        lab = match.iloc[0]
        row = dict(zip(FEATURE_NAMES, extract_features_from_video(path)))
        for name in LABEL_NAMES:
            row[name] = int(lab.get(name.capitalize(), 0))
        rows.append(row)
        print(f"[ml_inference] processed {clip_id}")
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
        print(f"[ml_inference] wrote {len(df)} rows to {out_csv}")
    return df


# ---------------------------------------------------------------------------
# Synthetic fallback dataset (guarantees a runnable prototype)
# ---------------------------------------------------------------------------
def synthetic_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """
    Plausible synthetic features + labels with learnable structure:
      - head turned away / eyes closed          -> low engagement, high boredom
      - large yaw or open mouth                 -> higher confusion
      - open mouth + high motion                -> higher frustration
      - |yaw|>25, |pitch|>25 or off-centre gaze -> gaze_away (proctoring label, 5% noise)
    The first 13 columns are drawn exactly as in the original project so existing
    trained models remain in-distribution.
    """
    rng = np.random.default_rng(seed)
    ear = rng.normal(0.27, 0.06, n_samples).clip(0.05, 0.45)
    mar = rng.normal(0.35, 0.15, n_samples).clip(0.05, 1.0)
    gaze = rng.normal(0.5, 0.12, n_samples).clip(0.0, 1.0)
    pitch = rng.normal(0, 12, n_samples)
    yaw = rng.normal(0, 15, n_samples)
    roll = rng.normal(0, 8, n_samples)
    edge_density = rng.normal(30, 10, n_samples).clip(0, None)
    hog_energy = rng.normal(0.15, 0.05, n_samples).clip(0, None)
    flow = rng.normal(1.5, 1.0, n_samples).clip(0, None)

    attn = (1 - np.abs(yaw) / 40).clip(0, 1)
    alert = (ear > 0.20).astype(float)
    engagement = np.clip(1.5 * attn + 1.2 * alert + 0.5 * (flow / flow.max()), 0, 3).round().astype(int)
    boredom = np.clip(3 - engagement + rng.normal(0, 0.4, n_samples), 0, 3).round().astype(int)
    confusion = np.clip((np.abs(yaw) > 20).astype(int) + (mar > 0.5).astype(int)
                        + rng.integers(0, 2, n_samples), 0, 3)
    frustration = np.clip((mar > 0.55).astype(int) + (flow > 2.2).astype(int)
                          + rng.integers(0, 2, n_samples), 0, 3)

    away_rule = (np.abs(yaw) > 25) | (np.abs(pitch) > 25) | (gaze < 0.32) | (gaze > 0.68)
    flip = rng.random(n_samples) < 0.05
    gaze_away = np.where(flip, ~away_rule, away_rule).astype(int)

    return pd.DataFrame({
        "ear": ear, "mar": mar, "gaze": gaze, "pitch": pitch, "yaw": yaw, "roll": roll,
        "edge_density": edge_density, "hog_energy": hog_energy, "optical_flow_mag": flow,
        "engagement": engagement, "boredom": boredom,
        "confusion": confusion, "frustration": frustration, "gaze_away": gaze_away,
    })


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _full_proba(clf, x: np.ndarray, n_classes: int = 4) -> np.ndarray:
    """predict_proba mapped onto classes 0..3 (a model trained without some level
    would otherwise return fewer columns)."""
    raw = clf.predict_proba(x)[0]
    out = np.zeros(n_classes, dtype=np.float64)
    for cls, p in zip(clf.classes_, raw):
        if 0 <= int(cls) < n_classes:
            out[int(cls)] = p
    s = out.sum()
    return out / s if s > 0 else np.full(n_classes, 1.0 / n_classes)


def expected_level(proba: np.ndarray) -> float:
    return float(np.dot(proba, np.arange(len(proba))))


def engagement_score(scores: Dict[str, float]) -> float:
    """0-100 composite from expected levels (0..3): engagement dominates; boredom,
    confusion and frustration subtract."""
    e = scores.get("engagement", 0.0) / 3.0
    b = scores.get("boredom", 0.0) / 3.0
    c = scores.get("confusion", 0.0) / 3.0
    f = scores.get("frustration", 0.0) / 3.0
    val = 0.55 * e + 0.15 * (1 - b) + 0.15 * (1 - c) + 0.15 * (1 - f)
    return float(np.clip(val * 100.0, 0.0, 100.0))


def dominant_emotion(scores: Dict[str, float], probas: Dict[str, np.ndarray]):
    """Pick one headline state + a confidence (P(level>=2) of the chosen dimension)."""
    p_high = {k: float(np.sum(v[2:])) for k, v in probas.items()}
    neg = max(EMOTION_FOR_LABEL, key=lambda k: scores[k])
    if scores[neg] >= 1.8 and scores[neg] >= scores["engagement"] - 0.25:
        return EMOTION_FOR_LABEL[neg], p_high[neg]
    if scores["engagement"] >= 1.5:
        return "Engaged", p_high["engagement"]
    return "Neutral", float(np.clip(1.0 - max(p_high.values()), 0.0, 1.0))


def _heuristic_scores(vec: np.ndarray) -> Dict[str, float]:
    """Deterministic expected levels (0..3) used when no ML model is available."""
    ear, mar, gaze, pitch, yaw, roll, edge, hog_e, flow = [float(v) for v in vec]
    attn = float(np.clip(1 - abs(yaw) / 40, 0, 1)) * float(np.clip(1 - abs(pitch) / 45, 0, 1))
    alert = 1.0 if ear > 0.20 else 0.3
    eng = float(np.clip(1.5 * attn + 1.2 * alert + 0.3 * min(flow / 3.0, 1.0), 0, 3))
    bor = float(np.clip(3 - eng, 0, 3))
    con = float(np.clip((abs(yaw) > 20) * 1.0 + (mar > 0.5) * 1.0 + 0.5, 0, 3))
    fru = float(np.clip((mar > 0.55) * 1.0 + (flow > 2.2) * 1.0 + 0.3, 0, 3))
    return {"engagement": eng, "boredom": bor, "confusion": con, "frustration": fru}


def _scores_to_proba(expected: float, sigma: float = 0.6) -> np.ndarray:
    levels = np.arange(4)
    p = np.exp(-((levels - expected) ** 2) / (2 * sigma ** 2))
    return p / p.sum()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class EngagementModel:
    """One RandomForestClassifier per DAiSEE dimension sharing one StandardScaler."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.models: Dict[str, RandomForestClassifier] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Dict[str, dict]:
        X = self.scaler.fit_transform(df[FEATURE_NAMES].values)
        report = {}
        for label in LABEL_NAMES:
            y = df[label].values
            strat = y if len(np.unique(y)) > 1 and np.min(np.bincount(y)[np.bincount(y) > 0]) >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size,
                                                      random_state=seed, stratify=strat)
            clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed,
                                         class_weight="balanced", n_jobs=1)
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            report[label] = {"accuracy": round(float(accuracy_score(y_te, pred)), 3),
                             "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 3)}
            self.models[label] = clf
        self.is_fitted = True
        return report

    def predict_proba(self, vec: np.ndarray) -> Dict[str, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("EngagementModel not fitted/loaded.")
        x = self.scaler.transform(np.asarray(vec, dtype=np.float32).reshape(1, -1))
        return {k: _full_proba(self.models[k], x) for k in LABEL_NAMES}

    def predict(self, vec: np.ndarray) -> Dict[str, int]:
        return {k: int(np.argmax(p)) for k, p in self.predict_proba(vec).items()}

    def save(self, out_dir: str = MODEL_DIR):
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(out_dir, "scaler.joblib"))
        for label, model in self.models.items():
            joblib.dump(model, os.path.join(out_dir, f"{label}.joblib"))
        print(f"[ml_inference] saved DAiSEE models to {out_dir}")

    @classmethod
    def load(cls, in_dir: str = MODEL_DIR, strict_version: bool = True) -> "EngagementModel":
        obj = cls()
        with warnings.catch_warnings():
            if strict_version:  # a version mismatch becomes an exception -> triggers fallback
                warnings.simplefilter("error", InconsistentVersionWarning)
            obj.scaler = joblib.load(os.path.join(in_dir, "scaler.joblib"))
            for label in LABEL_NAMES:
                obj.models[label] = joblib.load(os.path.join(in_dir, f"{label}.joblib"))
        obj.is_fitted = True
        return obj


class AnomalyModel:
    """Binary RandomForest: P(student is looking away from the screen)."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf: Optional[RandomForestClassifier] = None

    def fit(self, df: pd.DataFrame, seed: int = 42) -> Dict[str, float]:
        X = self.scaler.fit_transform(df[FEATURE_NAMES].values)
        y = df["gaze_away"].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        self.clf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=seed,
                                          class_weight="balanced", n_jobs=1)
        self.clf.fit(X_tr, y_tr)
        pred = self.clf.predict(X_te)
        return {"accuracy": round(float(accuracy_score(y_te, pred)), 3),
                "f1": round(float(f1_score(y_te, pred)), 3)}

    def prob_away(self, vec: np.ndarray) -> float:
        x = self.scaler.transform(np.asarray(vec, dtype=np.float32).reshape(1, -1))
        proba = self.clf.predict_proba(x)[0]
        classes = list(self.clf.classes_)
        return float(proba[classes.index(1)]) if 1 in classes else 0.0

    def save(self, out_dir: str = MODEL_DIR):
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "clf": self.clf}, os.path.join(out_dir, ANOMALY_FILE))

    @classmethod
    def load(cls, in_dir: str = MODEL_DIR) -> "AnomalyModel":
        obj = cls()
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            blob = joblib.load(os.path.join(in_dir, ANOMALY_FILE))
        obj.scaler, obj.clf = blob["scaler"], blob["clf"]
        return obj


# ---------------------------------------------------------------------------
# Inference engine (what the rest of the app uses)
# ---------------------------------------------------------------------------
@dataclass
class InferenceResult:
    states: Dict[str, int]
    state_scores: Dict[str, float]
    dominant_emotion: str
    confidence: float
    anomaly_flags: List[str]
    gaze_away_prob: float
    engagement_score: float
    mode: str
    probabilities: Dict[str, List[float]] = field(default_factory=dict)


class InferenceEngine:
    """
    Thread-safe-for-reads inference wrapper with automatic fallbacks.
    Typical use:
        engine = InferenceEngine()
        event = engine.annotate(telemetry_event, feature_vector)
    """

    def __init__(self, model_dir: str = MODEL_DIR, allow_train: bool = True, verbose: bool = True):
        self.model_dir = model_dir
        self.verbose = verbose
        self.mode = "heuristic"
        self.status_note = ""
        self.affect: Optional[EngagementModel] = None
        self.anomaly: Optional[AnomalyModel] = None
        if SKLEARN_OK:
            self._init_models(allow_train)
        else:
            self.status_note = "scikit-learn missing -> heuristic mode"
        self._log(f"mode={self.mode} {self.status_note}")

    def _log(self, msg: str):
        if self.verbose:
            print(f"[ml_inference] {msg}")

    # -- model bring-up ----------------------------------------------------
    def _init_models(self, allow_train: bool):
        df = None
        # Tier 1: trained DAiSEE models on disk
        try:
            self.affect = EngagementModel.load(self.model_dir)
            self.mode = "trained"
        except Exception as exc:
            self.status_note = f"could not load saved models ({type(exc).__name__}); "
            if allow_train:
                try:  # Tier 2: synthetic, trained in memory (do not overwrite user files)
                    df = synthetic_dataset()
                    self.affect = EngagementModel()
                    self.affect.fit(df)
                    self.mode = "synthetic"
                    self.status_note += "trained synthetic fallback in memory"
                    if not os.path.isfile(os.path.join(self.model_dir, "scaler.joblib")):
                        self.affect.save(self.model_dir)  # first run: persist
                except Exception as exc2:  # Tier 3
                    self.affect, self.mode = None, "heuristic"
                    self.status_note += f"training failed ({exc2}); heuristic rules"
            else:
                self.status_note += "training disabled; heuristic rules"

        # Anomaly model (same tiering, independent of the affect models)
        try:
            self.anomaly = AnomalyModel.load(self.model_dir)
        except Exception:
            if allow_train:
                try:
                    df = df if df is not None else synthetic_dataset()
                    self.anomaly = AnomalyModel()
                    self.anomaly.fit(df)
                    if not os.path.isfile(os.path.join(self.model_dir, ANOMALY_FILE)):
                        self.anomaly.save(self.model_dir)
                except Exception:
                    self.anomaly = None

    # -- core inference ------------------------------------------------------
    def infer(self, vec: np.ndarray) -> InferenceResult:
        vec = np.asarray(vec, dtype=np.float32)
        if self.affect is not None:
            try:
                probas = self.affect.predict_proba(vec)
            except Exception:  # corrupted model at runtime -> degrade, don't crash the UI
                probas = None
        else:
            probas = None
        if probas is None:
            h = _heuristic_scores(vec)
            probas = {k: _scores_to_proba(h[k]) for k in LABEL_NAMES}

        scores = {k: expected_level(p) for k, p in probas.items()}
        levels = {k: int(np.argmax(p)) for k, p in probas.items()}
        emotion, conf = dominant_emotion(scores, probas)

        # Proctoring: classifier probability + hard geometric overrides
        pitch, yaw = float(vec[3]), float(vec[4])
        p_away = 0.0
        if self.anomaly is not None:
            try:
                p_away = self.anomaly.prob_away(vec)
            except Exception:
                p_away = 0.0
        gaze = float(vec[2])
        rule_away = (abs(yaw) > 25 or abs(pitch) > 25 or gaze < 0.32 or gaze > 0.68)
        if self.anomaly is None:  # no classifier: fall back to the rule as a probability
            p_away = 0.8 if rule_away else 0.1
        flags: List[str] = []
        if p_away >= GAZE_AWAY_PROB_THRESHOLD or abs(yaw) > HARD_YAW_DEG or abs(pitch) > HARD_PITCH_DEG:
            flags.append(FLAG_GAZE_AWAY)

        return InferenceResult(
            states=levels, state_scores={k: round(v, 3) for k, v in scores.items()},
            dominant_emotion=emotion, confidence=float(conf), anomaly_flags=flags,
            gaze_away_prob=float(p_away), engagement_score=engagement_score(scores),
            mode=self.mode, probabilities={k: [round(float(x), 4) for x in p] for k, p in probas.items()},
        )

    def annotate(self, event: TelemetryEvent, vec: np.ndarray) -> TelemetryEvent:
        """Fill emotion fields of a perception event and merge anomaly flags."""
        if not event.face_present:  # nothing to classify; keep FACE_ABSENT from perception
            return event.with_updates(dominant_emotion="Unknown", confidence=0.0)
        res = self.infer(vec)
        flags = list(dict.fromkeys(list(event.anomaly_flags) + res.anomaly_flags))
        return event.with_updates(
            dominant_emotion=res.dominant_emotion, confidence=res.confidence,
            anomaly_flags=flags, states=res.states, state_scores=res.state_scores,
        )


# ---------------------------------------------------------------------------
# CLI: train + save models
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the DAiSEE affect + proctoring models.")
    parser.add_argument("--daisee_root", type=str, default=None, help="DAiSEE 'Dataset' folder")
    parser.add_argument("--labels_csv", type=str, default=None, help="DAiSEE TrainLabels.csv")
    parser.add_argument("--limit", type=int, default=None, help="cap on number of clips (debug)")
    parser.add_argument("--out_csv", type=str, default="daisee_features.csv")
    args = parser.parse_args()

    synthetic = synthetic_dataset()
    if args.daisee_root and args.labels_csv:
        print("[ml_inference] extracting features from real DAiSEE clips...")
        dataset = build_dataset_from_daisee(args.daisee_root, args.labels_csv, "Train",
                                            args.out_csv, args.limit)
    else:
        print("[ml_inference] no DAiSEE paths given -> using synthetic data.")
        dataset = synthetic
        dataset.to_csv(args.out_csv, index=False)

    affect = EngagementModel()
    print("[ml_inference] DAiSEE affect report:\n", json.dumps(affect.fit(dataset), indent=2))
    affect.save()
    anomaly = AnomalyModel()
    print("[ml_inference] gaze-away report (synthetic labels):",
          json.dumps(anomaly.fit(synthetic)))
    anomaly.save()
