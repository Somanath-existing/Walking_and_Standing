"""Run per-person Standing/Walking predictions on a webcam or video stream."""

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import timm
import torch
from PIL import Image

from person_classifier_common import (
    build_model,
    crop_box,
    get_device,
    load_person_detector,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "model" / "person_activity_dinov3.pt"
COLORS = {"standing": (0, 200, 0), "walking": (0, 140, 255)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source", default="0", help="Webcam index or video file")
    parser.add_argument("--save", type=Path, help="Optional path for annotated video")
    parser.add_argument("--smooth", type=int, default=12)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.smooth < 1:
        parser.error("smooth must be positive")
    if not args.weights.is_file():
        raise FileNotFoundError(
            f"Classifier weights not found: {args.weights}. Train the classifier first."
        )

    device = get_device()
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("Using CPU; CUDA is unavailable")
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    classes = checkpoint["classes"]
    crop = checkpoint["crop"]
    model = build_model(checkpoint["backbone"], len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    config = timm.data.resolve_model_data_config(model)
    eval_transform = timm.data.create_transform(
        **{**config, "crop_pct": 1.0, "crop_mode": "squash"},
        is_training=False,
    )
    detector = load_person_detector() if crop else None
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
            height, width = frame.shape[:2]
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            people = []
            if crop:
                result = detector.track(
                    frame,
                    classes=[0],
                    conf=0.35,
                    persist=True,
                    verbose=False,
                )[0]
                detected_boxes = result.boxes
                if detected_boxes is not None and len(detected_boxes):
                    coordinates = detected_boxes.xyxy.detach().cpu().tolist()
                    track_ids = (
                        detected_boxes.id.int().cpu().tolist()
                        if detected_boxes.id is not None
                        else [None] * len(coordinates)
                    )
                    people = list(zip(track_ids, coordinates))
            else:
                people = [(0, None)]

            if people:
                crops = [
                    crop_box(image, box) if box is not None else image
                    for _, box in people
                ]
                batch = torch.stack([eval_transform(person) for person in crops]).to(
                    device
                )
                with torch.no_grad():
                    probabilities = model(batch).softmax(dim=1).cpu()

                for (track_id, box), probability in zip(people, probabilities):
                    if track_id is not None:
                        history[track_id].append(probability)
                        scores = torch.stack(list(history[track_id])).mean(dim=0)
                    else:
                        scores = probability
                    class_index = int(scores.argmax().item())
                    label = classes[class_index]
                    confidence = float(scores[class_index].item())
                    text = f"{label.upper()} {confidence:.0%}"
                    color = COLORS.get(label, (255, 255, 255))

                    if box is not None:
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        text_y = max(y1 - 8, 24)
                        cv2.putText(
                            frame,
                            text,
                            (x1 + 4, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                        )
                    else:
                        cv2.rectangle(frame, (0, 0), (width, 48), (30, 30, 30), -1)
                        cv2.putText(
                            frame,
                            text,
                            (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2,
                        )
            elif crop:
                cv2.putText(
                    frame,
                    "No person detected",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (220, 220, 220),
                    2,
                )

            if args.save and writer is None:
                args.save.parent.mkdir(parents=True, exist_ok=True)
                fps = capture.get(cv2.CAP_PROP_FPS) or 20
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
                cv2.imshow("Person Activity (press q to quit)", frame)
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
