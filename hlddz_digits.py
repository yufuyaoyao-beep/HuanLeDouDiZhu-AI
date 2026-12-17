"""Readers for the two numeric HUD elements of Happy DouDiZhu.

* 记牌器 (card counter): 15 cells "大王 小王 2 A K Q J 10 9 8 7 6 5 4 3", each with a digit 0-4
  telling how many of that rank are neither in my hand nor played yet.
* Card-count badges: blue card-back badge next to each opponent's avatar with their cards left.

Both use fixed positions (relative to a 1920x1080 window) and tiny nearest-neighbour digit
classifiers built from real frames (hlddz_assets/digits.npz).
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from hlddz_glyphs import normalize_mask

ASSET_DIR = Path(__file__).resolve().parent / "hlddz_assets"
DIGIT_DB_PATH = ASSET_DIR / "digits.npz"

COUNTER_RANKS = [30, 20, 17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]
# cell x-boundaries of the counter panel at 1920 width (大王 and 小王 cells are wider)
COUNTER_EDGES = [258, 322.5, 386.5, 431, 475.5, 520, 564.4, 608.8, 653, 697.5, 742, 786.3, 830.7, 875, 919.5, 964]
COUNTER_DIGIT_Y = (68, 120)
COUNTER_HEADER_Y = (16, 64)

BADGE_BOXES = {"left": (202, 443, 258, 517), "right": (1667, 443, 1722, 517)}


def _scale_box(box, W, H):
    sx, sy = W / 1920.0, H / 1080.0
    x1, y1, x2, y2 = box
    return int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))


class DigitDB:
    def __init__(self, path: Path = DIGIT_DB_PATH):
        self.sets: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
        if path.exists():
            d = np.load(path, allow_pickle=False)
            for kind in ("counter", "badge"):
                if f"{kind}_vecs" in d:
                    self.sets[kind] = (d[f"{kind}_vecs"].astype(np.float32), d[f"{kind}_aspects"].astype(np.float32),
                                       [str(s) for s in d[f"{kind}_labels"]])

    def classify(self, kind: str, mask: np.ndarray) -> Tuple[str, float]:
        if kind not in self.sets:
            return "?", 9.0
        vecs, aspects, labels = self.sets[kind]
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return "?", 9.0
        asp = np.log((xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1))
        v = normalize_mask(mask)
        dist = 1.0 - vecs @ v + 0.6 * np.abs(aspects - asp)
        j = int(dist.argmin())
        return labels[j], float(dist[j])


# ---------------------------------------------------------------- counter
def counter_panel_visible(frame: np.ndarray) -> bool:
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = _scale_box((262, 16, 960, 118), W, H)
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    neutral = (hsv[:, :, 1] <= 40) & (hsv[:, :, 2] >= 200)
    return float(neutral.mean()) >= 0.62


def counter_cell_masks(frame: np.ndarray) -> List[np.ndarray]:
    """Binary masks of the 15 digits (coloured or faded ink on the white panel)."""
    H, W = frame.shape[:2]
    sx, sy = W / 1920.0, H / 1080.0
    y1, y2 = int(COUNTER_DIGIT_Y[0] * sy), int(COUNTER_DIGIT_Y[1] * sy)
    out = []
    for i in range(15):
        x1 = int((COUNTER_EDGES[i] + 4) * sx)
        x2 = int((COUNTER_EDGES[i + 1] - 4) * sx)
        cell = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1].astype(np.int16)
        v = hsv[:, :, 2].astype(np.int16)
        ink = ((s >= 38) | (v <= 170)).astype(np.uint8) * 255
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
        # keep the biggest blob(s) that look like a digit (tall, away from the cell borders)
        keep = np.zeros_like(ink)
        ch, cw = ink.shape
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            if h >= ch * 0.35 and a >= 12 and x > 0 and x + w < cw:
                keep[lab == k] = 255
        out.append(keep)
    return out


def read_counter(frame: np.ndarray, db: DigitDB, max_dist: float = 0.25) -> Optional[Dict[int, int]]:
    if not counter_panel_visible(frame):
        return None
    res: Dict[int, int] = {}
    for rank, mask in zip(COUNTER_RANKS, counter_cell_masks(frame)):
        if cv2.countNonZero(mask) == 0:
            return None
        lab, dist = db.classify("counter", mask)
        if not lab.isdigit() or dist > max_dist:
            return None
        n = int(lab)
        if n > (1 if rank in (20, 30) else 4):
            return None
        res[rank] = n
    return res


# ---------------------------------------------------------------- badges
def badge_digit_masks(frame: np.ndarray, side: str) -> Optional[List[np.ndarray]]:
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = _scale_box(BADGE_BOXES[side], W, H)
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 90)
    if blue.mean() < 0.28:
        return None
    white = ((hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 205)).astype(np.uint8) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(white)
    rh, rw = white.shape
    comps = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if h >= rh * 0.25 and h <= rh * 0.75 and a >= 15 and w <= rw * 0.6:
            comps.append((x, (lab[y:y + h, x:x + w] == k).astype(np.uint8) * 255))
    if not comps or len(comps) > 2:
        return None
    comps.sort(key=lambda c: c[0])
    return [m for _, m in comps]


def read_badge(frame: np.ndarray, side: str, db: DigitDB, max_dist: float = 0.25) -> Optional[int]:
    masks = badge_digit_masks(frame, side)
    if not masks:
        return None
    digits = ""
    for m in masks:
        lab, dist = db.classify("badge", m)
        if not lab.isdigit() or dist > max_dist:
            return None
        digits += lab
    n = int(digits)
    return n if 0 <= n <= 20 else None
