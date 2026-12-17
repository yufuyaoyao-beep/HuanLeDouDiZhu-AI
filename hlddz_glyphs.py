"""Glyph extraction + nearest-neighbour classification for Happy DouDiZhu card faces.

Every card shows its rank in the top-left corner in one fixed font. Instead of a general OCR
model we cut out every ink blob (dark or red pixels sitting on a white card), normalise it to a
32x32 mask and compare it with labelled samples harvested from real game frames
(hlddz_assets/glyphs.npz). Suits and the letters of the vertical "JOKER" text are classes too,
so they are recognised and skipped instead of being mistaken for ranks.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ASSET_DIR = Path(__file__).resolve().parent / "hlddz_assets"
GLYPH_DB_PATH = ASSET_DIR / "glyphs.npz"
NORM = 32

RANK_CLASSES = ["3", "4", "5", "6", "7", "8", "9", "J", "Q", "K", "A", "2"]
# '1' and '0' are separate blobs that together make "10"
PART_CLASSES = ["one", "zero"]
SKIP_CLASSES = ["spade", "heart", "club", "diamond", "joker_O", "joker_E", "joker_R", "other"]
ALL_CLASSES = RANK_CLASSES + PART_CLASSES + SKIP_CLASSES

RANK_TO_ENV = {
    "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "J": 11, "Q": 12, "K": 13, "A": 14, "2": 17, "小王": 20, "大王": 30,
}


@dataclass
class Blob:
    x1: int
    y1: int
    x2: int
    y2: int
    mask: np.ndarray            # binary ink mask of the blob (cropped)
    red_ratio: float            # share of red ink pixels
    holes: int                  # number of enclosed holes (O has 1, 8 has 2 ...)
    vec: Optional[np.ndarray] = None
    label: str = ""
    dist: float = 9.0

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0


@dataclass
class Card:
    rank: str                   # "3".."2", "10", "小王", "大王"
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    parts: List[Blob] = field(default_factory=list)

    @property
    def env(self) -> int:
        return RANK_TO_ENV[self.rank]


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """Crop to content, pad to a square keeping the aspect ratio, resize to NORM x NORM."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros(NORM * NORM, np.float32)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = max(h, w)
    canvas = np.zeros((s, s), np.uint8)
    oy, ox = (s - h) // 2, (s - w) // 2
    canvas[oy:oy + h, ox:ox + w] = m
    small = cv2.resize(canvas, (NORM, NORM), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    small = cv2.GaussianBlur(small, (3, 3), 0)
    v = small.reshape(-1)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def ink_masks(hsv: np.ndarray, glyph_h: float, dark_ratio: float = 0.62
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (card_surface_mask, ink_mask, red_mask) for an HSV image region.

    Cards are unsaturated (white, or grey when the hand is dimmed during 托管); the table is
    saturated wood. Ink is judged against the *local* card brightness, so dimmed or faded
    cards work as well as bright ones.
    """
    hch = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    surface = ((s <= 38) & (v >= 95)).astype(np.uint8) * 255
    # local card brightness = max of surface V nearby; computed at 1/4 size for speed
    h, w = v.shape
    f = 4
    small = cv2.resize(np.where(surface > 0, v, 0).astype(np.uint8), (max(1, w // f), max(1, h // f)),
                       interpolation=cv2.INTER_NEAREST)
    k_bg = max(3, int(round(glyph_h * 0.45 / f)) | 1)
    bg_v = cv2.resize(cv2.dilate(small, np.ones((k_bg, k_bg), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST)
    dark = ((v.astype(np.float32) < bg_v.astype(np.float32) * dark_ratio) & (s <= 140) & (bg_v >= 95))
    # faded cards (bottom cards after they were taken) have pale pink instead of red ink
    red_s_min = 28 if dark_ratio >= 0.85 else 85
    red = (((hch <= 8) | (hch >= 163)) & (s >= red_s_min) & (v >= 60) & (bg_v >= 95))
    dark = dark.astype(np.uint8) * 255
    red = red.astype(np.uint8) * 255
    return surface, cv2.bitwise_or(dark, red), red


def extract_blobs(bgr: np.ndarray, glyph_h: float, dark_ratio: float = 0.62,
                  min_h_ratio: float = 0.30) -> List[Blob]:
    """Cut out every ink blob of roughly glyph size that sits on a card."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white, ink, red = ink_masks(hsv, glyph_h, dark_ratio)
    if cv2.countNonZero(white) < 50:
        return []
    neutral = ((hsv[:, :, 1] <= 22) & (hsv[:, :, 2] >= 80)).astype(np.uint8) * 255
    # anti-aliased glyph edges (pinkish / greyish) are neither ink nor neutral: ignore them
    halo_k = max(3, int(round(glyph_h * 0.06)) | 1)
    k = max(3, int(round(glyph_h * 0.22)) | 1)
    near_white = cv2.dilate(white, np.ones((k, k), np.uint8))
    ink = cv2.bitwise_and(ink, near_white)
    ink_halo = cv2.dilate(ink, np.ones((halo_k, halo_k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    blobs: List[Blob] = []
    min_h = glyph_h * min_h_ratio
    max_h = glyph_h * 1.45
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < min_h or h > max_h or w > glyph_h * 1.3 or area < glyph_h * 1.2:
            continue
        if w < 2:
            continue
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        # A glyph is surrounded by neutral (unsaturated) card surface. Blue badges, tinted
        # result-table rows, avatars and the wooden table all fail this test.
        pad = max(2, int(glyph_h * 0.08))
        X1, Y1 = max(0, x - pad), max(0, y - pad)
        X2, Y2 = min(white.shape[1], x + w + pad), min(white.shape[0], y + h + pad)
        ring_ink = ink_halo[Y1:Y2, X1:X2] > 0
        ring_neutral = neutral[Y1:Y2, X1:X2] > 0
        free = ~ring_ink
        if free.sum() == 0 or (ring_neutral & free).sum() < 0.60 * free.sum():
            continue
        # every side but one must be card surface (a glyph may sit right at a card's edge)
        ox, oy = x - X1, y - Y1
        sides = [(slice(0, oy), slice(None)), (slice(oy + h, None), slice(None)),
                 (slice(None), slice(0, ox)), (slice(None), slice(ox + w, None))]
        good = 0
        for sl in sides:
            f = free[sl]
            n_free = int(f.sum())
            if n_free == 0 or int((ring_neutral[sl] & f).sum()) >= 0.80 * n_free:
                good += 1
        if good < 3:
            continue
        red_px = cv2.countNonZero(cv2.bitwise_and(red[y:y + h, x:x + w], comp))
        holes = _count_holes(comp)
        blobs.append(Blob(int(x), int(y), int(x + w), int(y + h), comp, red_px / max(1.0, float(area)), holes))
    return blobs


def _count_holes(comp: np.ndarray) -> int:
    contours, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    h = comp.shape[0]
    holes = 0
    for c, hh in zip(contours, hier[0]):
        if hh[3] >= 0 and cv2.contourArea(c) >= max(4.0, (h * 0.12) ** 2):
            holes += 1
    return holes


class GlyphClassifier:
    def __init__(self, db_path: Path = GLYPH_DB_PATH):
        self.vecs = np.zeros((0, NORM * NORM), np.float32)
        self.labels: List[str] = []
        self.aspects = np.zeros(0, np.float32)
        self.ok = False
        if db_path.exists():
            d = np.load(db_path, allow_pickle=False)
            self.vecs = d["vecs"].astype(np.float32)
            self.labels = [str(s) for s in d["labels"]]
            self.aspects = d["aspects"].astype(np.float32)
            self.ok = len(self.labels) > 0

    def classify(self, blobs: List[Blob]) -> None:
        if not blobs:
            return
        for b in blobs:
            if b.vec is None:
                b.vec = normalize_mask(b.mask)
        if not self.ok:
            for b in blobs:
                b.label, b.dist = "other", 9.0
            return
        q = np.stack([b.vec for b in blobs])
        asp = np.array([np.log(b.w / max(1.0, b.h)) for b in blobs], np.float32)
        # cosine distance on normalised masks + aspect-ratio penalty
        sim = q @ self.vecs.T
        dist = 1.0 - sim + 0.6 * np.abs(asp[:, None] - self.aspects[None, :])
        idx = dist.argmin(axis=1)
        for b, j, row in zip(blobs, idx, dist):
            b.label = self.labels[int(j)]
            b.dist = float(row[j])


def assemble_cards(blobs: List[Blob], glyph_h: float, max_dist: float = 0.30) -> List[Card]:
    """Turn classified blobs into cards: rank glyphs, '1'+'0' pairs, and JOKER columns."""
    cards: List[Card] = []
    used = set()
    order = sorted(range(len(blobs)), key=lambda i: (blobs[i].y1, blobs[i].x1))

    # 1) JOKER columns: a J-like blob with an O-like ring right below it, same column
    for i in order:
        b = blobs[i]
        if i in used or b.label not in ("J", "joker_O", "other") or b.dist > 0.45:
            continue
        if b.label == "joker_O":
            continue
        below = None
        for j in order:
            o = blobs[j]
            if j == i or j in used:
                continue
            if o.y1 < b.y2 - b.h * 0.15 or o.y1 > b.y2 + b.h * 0.6:
                continue
            if abs(o.cx - b.cx) > max(b.w, o.w) * 0.8:
                continue
            if o.label == "joker_O" or (o.holes == 1 and o.label in ("zero", "other", "Q", "joker_O")):
                below = j
                break
        if below is None or b.label != "J":
            continue
        red = blobs[i].red_ratio > 0.5 or blobs[below].red_ratio > 0.5
        rank = "大王" if red else "小王"
        used.update([i, below])
        # swallow the remaining K / E / R letters of that column
        bottom = blobs[below].y2
        for j in order:
            o = blobs[j]
            if j in used:
                continue
            if abs(o.cx - b.cx) <= max(b.w, o.w) * 0.9 and bottom - 2 <= o.y1 <= b.y1 + glyph_h * 5.5:
                used.add(j)
        cards.append(Card(rank, b.x1, b.y1, b.x2, b.y2, 1.0 - b.dist, [b, blobs[below]]))

    # 2) '1' + '0' -> 10
    for i in order:
        b = blobs[i]
        if i in used or b.label != "one" or b.dist > max_dist:
            continue
        best = None
        for j in order:
            o = blobs[j]
            if j in used or j == i or o.label not in ("zero", "joker_O") or o.dist > max_dist + 0.1:
                continue
            gap = o.x1 - b.x2
            if -glyph_h * 0.15 <= gap <= glyph_h * 0.25 and abs(o.y1 - b.y1) <= glyph_h * 0.2 \
                    and abs(o.h - b.h) <= glyph_h * 0.25:
                best = j
                break
        if best is None:
            continue
        o = blobs[best]
        used.update([i, best])
        cards.append(Card("10", b.x1, min(b.y1, o.y1), o.x2, max(b.y2, o.y2), 1.0 - max(b.dist, o.dist), [b, o]))

    # 3) single rank glyphs of plausible size
    for i in order:
        b = blobs[i]
        if i in used or b.label not in RANK_CLASSES or b.dist > max_dist:
            continue
        if b.h < glyph_h * 0.65:
            continue
        used.add(i)
        cards.append(Card(b.label, b.x1, b.y1, b.x2, b.y2, 1.0 - b.dist, [b]))

    cards.sort(key=lambda c: (c.x1, c.y1))
    return cards


def small_joker_columns(bgr: np.ndarray, glyph_h: float, dark_ratio: float = 0.62) -> List[Card]:
    """JOKER written as a column of small letters (the bottom cards at the top of the table).
    At that size the five letters run together into one thin bar 1.2-2.4 glyphs tall, or stay
    apart as four or more small blobs stacked in one column. Red ink -> 大王, black -> 小王."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white, ink, red = ink_masks(hsv, glyph_h, dark_ratio)
    k = max(3, int(round(glyph_h * 0.22)) | 1)
    ink = cv2.bitwise_and(ink, cv2.dilate(white, np.ones((k, k), np.uint8)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    bars, small = [], []
    for c in range(1, n):
        x, y, w, h, area = stats[c]
        comp = lab[y:y + h, x:x + w] == c
        red_r = float((red[y:y + h, x:x + w] > 0)[comp].mean()) if area else 0.0
        if glyph_h * 1.2 <= h <= glyph_h * 2.4 and w <= glyph_h * 0.4 and h >= 3.5 * w:
            bars.append((x, y, x + w, y + h, red_r))
        elif glyph_h * 0.15 <= h <= glyph_h * 0.42 and w <= glyph_h * 0.45 and area >= 6:
            small.append((x, y, x + w, y + h, red_r))
    # stacked small letters
    small.sort(key=lambda b: b[1])
    used = set()
    for i, b in enumerate(small):
        if i in used:
            continue
        col, last = [i], b
        cx = (b[0] + b[2]) / 2.0
        for j in range(i + 1, len(small)):
            o = small[j]
            if j in used or abs((o[0] + o[2]) / 2.0 - cx) > glyph_h * 0.2:
                continue
            if -glyph_h * 0.05 <= o[1] - last[3] <= glyph_h * 0.2:
                col.append(j)
                last = o
        if len(col) >= 4:
            used.update(col)
            parts = [small[q] for q in col]
            bars.append((min(p[0] for p in parts), parts[0][1], max(p[2] for p in parts), parts[-1][3],
                         float(np.mean([p[4] for p in parts]))))
    cards: List[Card] = []
    for x1, y1, x2, y2, red_r in sorted(bars):
        cards.append(Card("大王" if red_r > 0.5 else "小王", int(x1), int(y1), int(x2), int(y2), 0.9, []))
    return cards
