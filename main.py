"""
main.py
Full execution script: IVP Pipeline -> ML Inference -> Agentic AI loop.

Usage:
    # Live webcam (Mac: grant camera permission to Terminal/iTerm when prompted)
    python3 main.py --source webcam

    # Recorded video file
    python3 main.py --source video --video_path /path/to/clip.mp4

    # No camera / no video available -> synthetic frames (always runnable)
    python3 main.py --source demo

Press 'q' in the preview window to quit (webcam/video modes).
Requires a trained model in ./models (run `python3 ml_inference.py` first,
which works even without the real DAiSEE dataset via its synthetic fallback).
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from ivp_processor import IVPProcessor
from ml_inference import EngagementModel, MODEL_DIR
from agentic_ai import EngagementAgent

LABEL_TEXT = {0: "very low", 1: "low", 2: "high", 3: "very high"}


def ensure_model() -> EngagementModel:
    if not os.path.isdir(MODEL_DIR) or not os.listdir(MODEL_DIR):
        print("[main] No trained model found in ./models -> training now "
              "on the synthetic fallback dataset (run ml_inference.py with "
              "--daisee_root/--labels_csv for the real DAiSEE dataset).")
        from ml_inference import synthetic_dataset
        model = EngagementModel()
        report = model.fit(synthetic_dataset())
        print("[main] training report:", json.dumps(report, indent=2))
        model.save()
        return model
    return EngagementModel.load(MODEL_DIR)


def draw_hud(frame, prediction: dict, action_name: str):
    y = 24
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 100), (30, 30, 30), -1)
    for label in ["engagement", "boredom", "confusion", "frustration"]:
        val = prediction[label]
        cv2.putText(frame, f"{label}: {val} ({LABEL_TEXT[val]})",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 18
    if action_name:
        cv2.putText(frame, f"AGENT ACTION: {action_name}",
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2)
    return frame


def run_stream(source: str, video_path: str, max_frames: int = None):
    processor = IVPProcessor(draw_overlay=True)
    model = ensure_model()
    agent = EngagementAgent(window_size=60, cooldown_seconds=15.0, verbose=True)

    if source == "webcam":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened() and os.name == "nt":
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    elif source == "video":
        cap = cv2.VideoCapture(video_path)
    else:
        cap = None  # demo mode: synthetic frames, no VideoCapture needed

    frame_count = 0
    rng = np.random.default_rng(0)

    try:
        while True:
            if source in ("webcam", "video"):
                ok, frame = cap.read()
                if not ok:
                    print("[main] stream ended / camera unavailable.")
                    break
            else:
                # Demo mode: synthetic noise frame (guarantees the full
                # pipeline runs even with no camera / no video file).
                frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8).astype("uint8")
                time.sleep(0.03)

            feats = processor.process_frame(frame)
            vec = feats.to_vector()
            prediction = model.predict(vec)
            action = agent.step(prediction, face_present=feats.face_present)
            action_name = action.name if action else ""

            display = feats.annotated_frame if feats.annotated_frame is not None else frame
            display = draw_hud(display, prediction, action_name)

            if source in ("webcam", "video"):
                # Only open a GUI window for live/recorded video -- demo
                # mode is meant to run headless (e.g. CI, no camera).
                try:
                    cv2.imshow("Agentic Engagement Monitor (press q to quit)", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    pass  # no display available -> skip GUI, keep running
            elif frame_count % 25 == 0:
                print(f"[main] demo frame {frame_count}: "
                      f"prediction={prediction} action={action_name}")

            frame_count += 1
            if max_frames and frame_count >= max_frames:
                break
    finally:
        if cap is not None:
            cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        processor.close()

    print("\n[main] Session summary:")
    print(json.dumps(agent.summary(), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agentic engagement monitor")
    parser.add_argument("--source", choices=["webcam", "video", "demo"],
                         default="demo")
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--max_frames", type=int, default=None,
                         help="Optional frame cap (useful for demo mode)")
    args = parser.parse_args()

    if args.source == "video" and not args.video_path:
        parser.error("--source video requires --video_path")

    run_stream(args.source, args.video_path, max_frames=args.max_frames or
               (150 if args.source == "demo" else None))
