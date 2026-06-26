"""
utils/visualization.py
Drawing utilities for football detection output videos.
"""

import cv2
import numpy as np
from collections import deque
from typing import List, Tuple, Optional

FOOTBALL_COLOR = (0, 255, 128)
TRAIL_COLOR    = (0, 200, 255)
HUD_COLOR      = (255, 255, 255)
HUD_BG_COLOR   = (0, 0, 0)


class TrailTracker:
    def __init__(self, max_len: int = 15):
        self.trails: List[deque] = []
        self.max_len = max_len

    def update(self, centres: List[Tuple[int, int]]):
        new_trails = []
        used = set()
        for cx, cy in centres:
            best_idx, best_d = None, float("inf")
            for i, trail in enumerate(self.trails):
                if i in used or not trail:
                    continue
                px, py = trail[-1]
                d = (cx - px) ** 2 + (cy - py) ** 2
                if d < best_d:
                    best_d, best_idx = d, i
            if best_idx is not None and best_d < 80 ** 2:
                self.trails[best_idx].append((cx, cy))
                new_trails.append(self.trails[best_idx])
                used.add(best_idx)
            else:
                t = deque(maxlen=self.max_len)
                t.append((cx, cy))
                new_trails.append(t)
        self.trails = new_trails


def draw_football_box(frame, x1, y1, x2, y2, conf,
                      color=FOOTBALL_COLOR, thickness=2):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    label = f"football {conf:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
    lx, ly = x1, y1 - th - 4
    if ly < 0:
        ly = y2 + 4
    cv2.rectangle(frame, (lx, ly), (lx + tw + 4, ly + th + 4), color, -1)
    cv2.putText(frame, label, (lx + 2, ly + th + 1),
                font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_trails(frame, tracker: TrailTracker):
    for trail in tracker.trails:
        pts = list(trail)
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            color = tuple(int(c * alpha) for c in TRAIL_COLOR)
            cv2.line(frame, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)
    return frame


def draw_hud(frame, fps, frame_idx, total_frames, eta,
            n_detections, model_name="", ball_mode=False):
    lines = [
        f"FPS: {fps:.1f}",
        f"Frame: {frame_idx}/{total_frames}",
        f"ETA: {eta}",
        f"Football: {n_detections}",
    ]
    if model_name:
        lines.append(f"Model: {model_name}")
    if ball_mode:
        lines.append("BALL MODE")

    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = 0.55
    thickness = 1
    pad = 6
    y = 10
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, font, fscale, thickness)
        cv2.rectangle(frame, (8, y), (8 + tw + pad, y + th + pad), HUD_BG_COLOR, -1)
        cv2.putText(frame, line, (8 + pad // 2, y + th + pad // 2 - 1),
                    font, fscale, HUD_COLOR, thickness, cv2.LINE_AA)
        y += th + pad + 4
    return frame


def draw_detections(frame, boxes, tracker: Optional[TrailTracker] = None,
                    show_trails: bool = True):
    centres = []
    for det in boxes:
        x1, y1, x2, y2, conf = det[0], det[1], det[2], det[3], float(det[4])
        frame = draw_football_box(frame, x1, y1, x2, y2, conf)
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        centres.append((cx, cy))

    if tracker and show_trails:
        tracker.update(centres)
        frame = draw_trails(frame, tracker)

    return frame
