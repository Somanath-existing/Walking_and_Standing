"""
infer_video.py
---------------
Runs the trained Standing/Walking classifier on a video stream (webcam OR a
video file) and overlays the live prediction + confidence on each frame.

Usage:
    # Webcam (default camera index 0):
    python infer_video.py --source 0

    # A video file:
    python infer_video.py --source path/to/clip.mp4

    # Save annotated output to a file instead of / as well as showing it:
    python infer_video.py --source 0 --save out.mp4

Press 'q' to quit the live window.
"""
import argparse
import os
import time
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = (160, 160)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")


def load_labels(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def preprocess(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    # The model scales pixels itself, so pass raw 0-255 values
    return np.expand_dims(img.astype("float32"), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 for webcam, or a path to a video file")
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "activity_classifier.keras"))
    ap.add_argument("--labels", default=os.path.join(MODEL_DIR, "labels.txt"))
    ap.add_argument("--save", default=None, help="Optional path to save annotated video")
    ap.add_argument("--smooth", type=int, default=5,
                     help="Majority-vote smoothing window (frames) to reduce flicker")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    class_names = load_labels(args.labels)  # alphabetical order, matches training
    model = tf.keras.models.load_model(args.model)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, fourcc, fps, (w, h))

    history = []
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        batch = preprocess(frame)
        prob = float(model.predict(batch, verbose=0)[0][0])  # P(class_names[1])
        pred_idx = 1 if prob >= 0.5 else 0
        confidence = prob if pred_idx == 1 else 1 - prob

        history.append(pred_idx)
        if len(history) > args.smooth:
            history.pop(0)
        smoothed_idx = max(set(history), key=history.count)
        label = class_names[smoothed_idx]

        # FPS
        now = time.time()
        fps_disp = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        color = (0, 200, 0) if label == "standing" else (0, 140, 255)
        text = f"{label.upper()}  ({confidence*100:.1f}%)"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (30, 30, 30), -1)
        cv2.putText(frame, text, (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(frame, f"{fps_disp:.1f} FPS", (frame.shape[1] - 150, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Activity Classifier (press q to quit)", frame)
        if writer is not None:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
