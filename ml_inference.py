"""
ml_inference.py
Module 2: ML model on DAiSEE-style affect features

DAiSEE labels four states, each on a 0-3 ordinal scale:
    Engagement, Boredom, Confusion, Frustration
(see Labels/*.csv in the official DAiSEE download, and README.txt).

This module:
  1. Builds a tabular feature dataset by running IVPProcessor over
     DAiSEE frames (extract_features_from_daisee), OR loads a
     pre-extracted features CSV.
  2. Trains one RandomForest classifier per affect dimension
     (multi-output via a dict of models) - simple, fast, no GPU needed.
  3. Provides EngagementModel.predict(feature_vector) for real-time
     inference from Module 1's output.
  4. Falls back to a synthetic dataset generator so the whole pipeline
     is runnable end-to-end even without the full DAiSEE download
     (useful for grading / demoing the prototype).

CSV schema expected/produced (one row per labeled clip or frame):
    ear, mar, gaze, pitch, yaw, roll, edge_density, hog_energy,
    optical_flow_mag, engagement, boredom, confusion, frustration
(the last four are integer labels in {0,1,2,3})
"""

import os
import glob
import json
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib

from ivp_processor import IVPProcessor, FEATURE_NAMES

LABEL_NAMES = ["engagement", "boredom", "confusion", "frustration"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


# ---------------------------------------------------------------------
# 1. DAiSEE feature extraction (video -> tabular row)
# ---------------------------------------------------------------------
def extract_features_from_video(video_path: str, sample_every_n: int = 5) -> np.ndarray:
    """Run IVPProcessor over a video clip and return the mean feature
    vector across sampled frames (one row per DAiSEE clip)."""
    import cv2

    processor = IVPProcessor(draw_overlay=False)
    cap = cv2.VideoCapture(video_path)
    vectors = []
    idx = 0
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


def build_dataset_from_daisee(
    daisee_root: str,
    labels_csv: str,
    split: str = "Train",
    out_csv: Optional[str] = None,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    daisee_root: path to the DAiSEE 'Dataset' folder (contains
                 Train/Test/Validation subfolders per README.txt).
    labels_csv:  path to e.g. Labels/TrainLabels.csv with columns
                 ClipID, Engagement, Boredom, Confusion, Frustration.
    """
    labels = pd.read_csv(labels_csv)
    labels.columns = [c.strip() for c in labels.columns]

    split_dir = os.path.join(daisee_root, split)
    rows = []
    clip_paths = glob.glob(os.path.join(split_dir, "**", "*.mp4"), recursive=True) + \
        glob.glob(os.path.join(split_dir, "**", "*.avi"), recursive=True)

    if limit:
        clip_paths = clip_paths[:limit]

    for path in clip_paths:
        clip_id = os.path.splitext(os.path.basename(path))[0]
        row_label = labels[labels["ClipID"].str.contains(clip_id, na=False)]
        if row_label.empty:
            continue
        row_label = row_label.iloc[0]
        vec = extract_features_from_video(path)
        row = dict(zip(FEATURE_NAMES, vec))
        row["engagement"] = int(row_label.get("Engagement", 0))
        row["boredom"] = int(row_label.get("Boredom", 0))
        row["confusion"] = int(row_label.get("Confusion", 0))
        row["frustration"] = int(row_label.get("Frustration", 0))
        rows.append(row)
        print(f"[ml_inference] processed {clip_id}")

    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
        print(f"[ml_inference] wrote {len(df)} rows to {out_csv}")
    return df


# ---------------------------------------------------------------------
# 2. Synthetic fallback dataset (guarantees runnable prototype)
# ---------------------------------------------------------------------
def synthetic_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generates a plausible synthetic feature/label dataset so the
    training + inference pipeline is runnable without the full DAiSEE
    download. Correlations are hand-designed to be learnable:
      - low EAR + low motion + low edge density -> low engagement/high boredom
      - high yaw/pitch deviation -> low engagement, higher confusion
      - high MAR + moderate motion -> higher frustration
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
    engagement = np.clip(
        (1.5 * attn + 1.2 * alert + 0.5 * (flow / flow.max())) , 0, 3
    ).round().astype(int)
    boredom = np.clip(3 - engagement + rng.normal(0, 0.4, n_samples), 0, 3).round().astype(int)
    confusion = np.clip(
        (np.abs(yaw) > 20).astype(int) + (mar > 0.5).astype(int) + rng.integers(0, 2, n_samples),
        0, 3,
    )
    frustration = np.clip(
        (mar > 0.55).astype(int) + (flow > 2.2).astype(int) + rng.integers(0, 2, n_samples),
        0, 3,
    )

    df = pd.DataFrame({
        "ear": ear, "mar": mar, "gaze": gaze,
        "pitch": pitch, "yaw": yaw, "roll": roll,
        "edge_density": edge_density, "hog_energy": hog_energy,
        "optical_flow_mag": flow,
        "engagement": engagement, "boredom": boredom,
        "confusion": confusion, "frustration": frustration,
    })
    return df


# ---------------------------------------------------------------------
# 3. Trainer / Model wrapper
# ---------------------------------------------------------------------
class EngagementModel:
    """One RandomForestClassifier per DAiSEE affect dimension, sharing
    a single fitted StandardScaler over the 9-dim IVP feature vector."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.models: Dict[str, RandomForestClassifier] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
        X = df[FEATURE_NAMES].values
        X_scaled = self.scaler.fit_transform(X)

        report = {}
        for label in LABEL_NAMES:
            y = df[label].values
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=test_size, random_state=seed,
                stratify=y if len(np.unique(y)) > 1 else None,
            )
            clf = RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=seed,
                class_weight="balanced",
            )
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average="macro")
            report[label] = {"accuracy": round(acc, 3), "macro_f1": round(f1, 3)}
            self.models[label] = clf

        self.is_fitted = True
        return report

    def predict(self, feature_vector: np.ndarray) -> Dict[str, int]:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted/loaded yet.")
        x = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        return {label: int(self.models[label].predict(x_scaled)[0])
                for label in LABEL_NAMES}

    def predict_proba(self, feature_vector: np.ndarray) -> Dict[str, np.ndarray]:
        x = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        return {label: self.models[label].predict_proba(x_scaled)[0]
                for label in LABEL_NAMES}

    def save(self, out_dir: str = MODEL_DIR):
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(out_dir, "scaler.joblib"))
        for label, model in self.models.items():
            joblib.dump(model, os.path.join(out_dir, f"{label}.joblib"))
        print(f"[ml_inference] saved model to {out_dir}")

    @classmethod
    def load(cls, in_dir: str = MODEL_DIR) -> "EngagementModel":
        obj = cls()
        obj.scaler = joblib.load(os.path.join(in_dir, "scaler.joblib"))
        for label in LABEL_NAMES:
            path = os.path.join(in_dir, f"{label}.joblib")
            obj.models[label] = joblib.load(path)
        obj.is_fitted = True
        return obj


# ---------------------------------------------------------------------
# CLI entry point: train and save a model
# ---------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the DAiSEE engagement model.")
    parser.add_argument("--daisee_root", type=str, default=None,
                         help="Path to DAiSEE 'Dataset' folder. Omit to use synthetic data.")
    parser.add_argument("--labels_csv", type=str, default=None,
                         help="Path to DAiSEE TrainLabels.csv")
    parser.add_argument("--limit", type=int, default=None,
                         help="Optional cap on number of clips (debug)")
    parser.add_argument("--out_csv", type=str, default="daisee_features.csv")
    args = parser.parse_args()

    if args.daisee_root and args.labels_csv:
        print("[ml_inference] extracting features from real DAiSEE clips...")
        dataset = build_dataset_from_daisee(
            args.daisee_root, args.labels_csv, split="Train",
            out_csv=args.out_csv, limit=args.limit,
        )
    else:
        print("[ml_inference] no --daisee_root/--labels_csv given -> "
              "using synthetic fallback dataset so the pipeline still runs.")
        dataset = synthetic_dataset()
        dataset.to_csv(args.out_csv, index=False)

    model = EngagementModel()
    report = model.fit(dataset)
    print("[ml_inference] training report:")
    print(json.dumps(report, indent=2))
    model.save()
