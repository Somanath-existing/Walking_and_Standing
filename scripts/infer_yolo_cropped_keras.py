"""Run YOLO person detection and the separate Keras crop classifier on video."""

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from person_classifier_common import crop_box, load_person_detector

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
DEFAULT_MODEL = MODEL_DIR / "activity_classifier_yolo_crops.keras"
DEFAULT_LABELS = MODEL_DIR / "labels_yolo_crops.txt"
IMAGE_SIZE = (160, 160)
COLORS = {"standing": (0, 200, 0), "walking": (0, 140, 255)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Webcam index or video file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--save", type=Path, help="Optional path for annotated video")
    parser.add_argument("--smooth", type=int, default=12)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.smooth < 1:
        parser.error("smooth must be positive")
    if not args.model.is_file():
        raise FileNotFoundError(f"Model not found: {args.model}. Train it first.")
    if not args.labels.is_file():
        raise FileNotFoundError(f"Label file not found: {args.labels}. Train it first.")

    class_names = [
        line.strip()
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if class_names != ["standing", "walking"]:
        raise ValueError(f"Expected labels ['standing', 'walking']; got {class_names}")

    model = tf.keras.models.load_model(args.model)
    detector = load_person_detector()
    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    history = defaultdict(lambda: deque(maxlen=args.smooth))
    writer = None
    frame_count = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = detector.track(
                frame,
                classes=[0],
                conf=0.35,
                persist=True,
                verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                cv2.putText(
                    frame,
                    "No person detected",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (220, 220, 220),
                    2,
                )
            else:
                coordinates = boxes.xyxy.detach().cpu().numpy()
                track_ids = (
                    boxes.id.int().cpu().tolist()
                    if boxes.id is not None
                    else [None] * len(coordinates)
                )
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                crops = [
                    crop_box(image, tuple(float(value) for value in box))
                    for box in coordinates
                ]
                batch = np.stack(
                    [
                        cv2.resize(
                            np.asarray(person, dtype=np.uint8),
                            IMAGE_SIZE,
                            interpolation=cv2.INTER_LINEAR,
                        )
                        for person in crops
                    ]
                ).astype(np.float32)
                probabilities = model(batch, training=False).numpy()

                for box, track_id, prediction in zip(
                    coordinates, track_ids, probabilities
                ):
                    if track_id is not None:
                        history[track_id].append(prediction)
                        scores = np.mean(history[track_id], axis=0)
                    else:
                        scores = prediction

                    class_index = int(np.argmax(scores))
                    label = class_names[class_index]
                    confidence = float(scores[class_index])
                    color = COLORS[label]
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"{label.upper()} {confidence:.0%}",
                        (x1 + 4, max(y1 - 8, 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )

            if args.save and writer is None:
                args.save.parent.mkdir(parents=True, exist_ok=True)
                fps = capture.get(cv2.CAP_PROP_FPS) or 20
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(args.save),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {args.save}")
            if writer is not None:
                writer.write(frame)

            frame_count += 1
            if not args.headless:
                cv2.imshow("YOLO + Keras MobileNetV2 (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - started, 1e-6)
    print(f"Processed {frame_count} frames at {frame_count / elapsed:.1f} FPS")
    if args.save:
        print(f"Saved annotated video to {args.save}")


if __name__ == "__main__":
    main()
