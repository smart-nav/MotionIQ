"""
scripts/extract_frames.py
Extract frames from a video for labelling.

Usage:
    python scripts/extract_frames.py --video videos/input/drone.mp4 --every 10 --out dataset/raw_frames
"""

import argparse
import os
import cv2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",  required=True)
    p.add_argument("--out",    default="dataset/raw_frames")
    p.add_argument("--every",  type=int, default=10, help="Extract every Nth frame")
    p.add_argument("--max",    type=int, default=None, help="Max frames to extract")
    p.add_argument("--resize", type=int, default=None, help="Resize width (keeps aspect)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open video: {args.video}")
        return

    stem = os.path.splitext(os.path.basename(args.video))[0]
    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % args.every == 0:
            if args.resize:
                h, w = frame.shape[:2]
                new_w = args.resize
                new_h = int(h * (new_w / w))
                frame = cv2.resize(frame, (new_w, new_h))

            out_path = os.path.join(args.out, f"{stem}_frame{frame_idx:06d}.jpg")
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1

            if args.max and saved >= args.max:
                break

        frame_idx += 1

    cap.release()
    print(f"Extracted {saved} frames -> {args.out}")


if __name__ == "__main__":
    main()
