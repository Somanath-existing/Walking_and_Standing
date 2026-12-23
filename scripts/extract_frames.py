"""
extract_frames.py
------------------
Fastest way to build your ~100-images-per-class dataset tonight:
record (or find) two short videos — one of a person STANDING, one of a person WALKING —
and auto-extract evenly-spaced frames as JPG images.

Usage:
    python extract_frames.py --video standing_clip.mp4 --label standing --count 100
    python extract_frames.py --video walking_clip.mp4  --label walking  --count 100

This saves frames into dataset/<label>/img_0001.jpg, img_0002.jpg, ...

Tips for a GOOD quick dataset:
  - Record ~20-40 seconds per class, varying angle/distance/background/lighting a bit
    by moving the phone/webcam slightly, or having 2-3 different people/clothes if possible.
  - Keep the person reasonably centered and fully visible.
  - Walking clip: actually walk across frame / in place, from a few angles.
  - Standing clip: stand still, shift weight a little, different poses (arms crossed, etc.)
"""
import cv2
import os
import argparse


def extract_frames(video_path, out_dir, count):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise RuntimeError("Could not read frame count; try a different video file/codec.")

    count = min(count, total_frames)
    # Evenly spaced frame indices across the whole video
    indices = [int(i * total_frames / count) for i in range(count)]

    saved = 0
    idx_set = set(indices)
    frame_no = 0
    existing = len(os.listdir(out_dir))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_no in idx_set:
            fname = os.path.join(out_dir, f"img_{existing + saved + 1:04d}.jpg")
            cv2.imwrite(fname, frame)
            saved += 1
        frame_no += 1
        if saved >= count:
            break

    cap.release()
    print(f"Saved {saved} frames to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to source video clip")
    ap.add_argument("--label", required=True, choices=["standing", "walking"],
                     help="Class label / output subfolder name")
    ap.add_argument("--count", type=int, default=100, help="Number of frames to extract")
    ap.add_argument("--dataset_dir", default="../dataset", help="Root dataset directory")
    args = ap.parse_args()

    out_dir = os.path.join(args.dataset_dir, args.label)
    extract_frames(args.video, out_dir, args.count)
