"""
capture_webcam.py
------------------
Alternative dataset builder if you don't have a pre-recorded video handy:
captures images directly from your webcam, one every `--interval` seconds,
straight into dataset/<label>/.

Usage:
    python capture_webcam.py --label standing --count 100 --interval 0.3
    (then stand in front of the camera, shifting pose slightly, until it's done)

    python capture_webcam.py --label walking --count 100 --interval 0.3
    (then walk back and forth / in place in front of the camera)

Press 'q' at any time to stop early (keeps what's captured so far).
"""
import argparse
import os
import time
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["standing", "walking"])
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--interval", type=float, default=0.3, help="Seconds between captures")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--dataset_dir", default=os.path.join(os.path.dirname(__file__), "..", "dataset"))
    args = ap.parse_args()

    out_dir = os.path.join(args.dataset_dir, args.label)
    os.makedirs(out_dir, exist_ok=True)
    existing = len(os.listdir(out_dir))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try a different --camera index (0, 1, ...).")

    print(f"Capturing {args.count} images for '{args.label}'. Get in position now!")
    time.sleep(2)

    saved = 0
    last_capture = 0.0
    while saved < args.count:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        display = frame.copy()
        cv2.putText(display, f"{args.label}: {saved}/{args.count}", (15, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Capturing (press q to stop early)", display)

        if now - last_capture >= args.interval:
            fname = os.path.join(out_dir, f"img_{existing + saved + 1:04d}.jpg")
            cv2.imwrite(fname, frame)
            saved += 1
            last_capture = now

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to {out_dir}")


if __name__ == "__main__":
    main()
