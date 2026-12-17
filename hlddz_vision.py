"""One-frame reader for Tencent Happy DouDiZhu (腾讯欢乐斗地主, 1920x1080-class windows).

read(frame) -> Snapshot with everything visible on the table:
  my hand, the cards each seat has on the table, who shows "不出", whose turn it is (clock),
  the opponents' cards-left badges, the 记牌器 counter and the three bottom cards.
Seats are relative to me: "me" (bottom), "left", "right". Play order is me -> right -> left.
"""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from hlddz_digits import DigitDB, read_badge, read_counter
from hlddz_glyphs import Card, GlyphClassifier, assemble_cards, extract_blobs, small_joker_columns
from hlddz_sprites import SpriteDetector

SEATS = ("me", "right", "left")

# reference geometry at 1920x1080: x1, y1, x2, y2, glyph height, dark ratio
ZONES = {
    "hand": (12, 640, 1910, 1000, 66, 0.62),    # a 20-card landlord hand starts at x≈40
    "table": (235, 250, 1690, 680, 55, 0.62),
    "bottom": (965, 18, 1135, 115, 40, 0.90),
}
TABLE_SPLIT_Y = 455     # glyphs above this belong to an opponent, below to me
TABLE_SPLIT_X = 960     # opponents: left of this is the left seat
PROC_SCALE_MAX_H = 810   # zones are processed at most at this height (speed)


@dataclass
class Snapshot:
    ts: float
    size: Tuple[int, int]
    hand: List[int] = field(default_factory=list)          # env ints, sorted
    hand_cards: List[Card] = field(default_factory=list)
    plays: Dict[str, List[int]] = field(default_factory=dict)  # seat -> env ints on the table
    play_cards: Dict[str, List[Card]] = field(default_factory=dict)
    passes: Dict[str, bool] = field(default_factory=dict)   # seat -> shows "不出"
    clock: Optional[str] = None                            # seat whose turn it is
    counts: Dict[str, Optional[int]] = field(default_factory=dict)  # left/right badges
    counter: Optional[Dict[int, int]] = None               # 记牌器 rank -> remaining outside my hand
    bottom: List[int] = field(default_factory=list)
    bottom_cards: List[Card] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def table_visible(self) -> bool:
        return bool(self.hand) or any(v is not None for v in self.counts.values())


class TableReader:
    def __init__(self):
        self.glyphs = GlyphClassifier()
        self.digits = DigitDB()
        self.sprites = SpriteDetector()
        self._zone_cache: Dict[str, Tuple[np.ndarray, List[Card]]] = {}

    @property
    def ready(self) -> bool:
        return self.glyphs.ok and bool(self.digits.sets) and bool(self.sprites.tpl)

    # ------------------------------------------------------------------ cards
    def _zone_cards(self, frame: np.ndarray, zone: str, use_cache: bool = True) -> Tuple[List[Card], Tuple[int, int, float]]:
        H, W = frame.shape[:2]
        x1, y1, x2, y2, gh, dr = ZONES[zone]
        sx, sy = W / 1920.0, H / 1080.0
        X1, Y1, X2, Y2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
        roi = frame[Y1:Y2, X1:X2]
        # skip unchanged zones (most frames only the clock digits move)
        thumb = cv2.cvtColor(cv2.resize(roi, (96, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if use_cache and zone in self._zone_cache:
            prev_thumb, prev_cards = self._zone_cache[zone]
            if prev_thumb.shape == thumb.shape and float(np.mean(cv2.absdiff(prev_thumb, thumb))) < 1.2:
                return prev_cards, (X1, Y1, 1.0)
        scale = 1.0
        if H > PROC_SCALE_MAX_H and zone == "hand":   # table / bottom glyphs are small: keep full size
            scale = PROC_SCALE_MAX_H / float(H)
            roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        glyph_h = gh * sy * scale
        blobs = extract_blobs(roi, glyph_h, dr)
        self.glyphs.classify(blobs)
        cards = assemble_cards(blobs, glyph_h)
        if zone == "bottom" and len(cards) < 3:
            # a joker among the bottom cards is a column of small JOKER letters
            jokers = [j for j in small_joker_columns(roi, glyph_h, dr)
                      if not any(j.x1 < c.x2 and c.x1 < j.x2 for c in cards)]
            cards = sorted(cards + jokers[:3 - len(cards)], key=lambda c: c.x1)
        if scale != 1.0:
            inv = 1.0 / scale
            for c in cards:
                c.x1, c.y1, c.x2, c.y2 = int(c.x1 * inv), int(c.y1 * inv), int(c.x2 * inv), int(c.y2 * inv)
        # to frame coordinates
        for c in cards:
            c.x1 += X1
            c.x2 += X1
            c.y1 += Y1
            c.y2 += Y1
        self._zone_cache[zone] = (thumb, cards)
        return cards, (X1, Y1, scale)

    def read(self, frame: np.ndarray, use_cache: bool = True) -> Snapshot:
        H, W = frame.shape[:2]
        sx, sy = W / 1920.0, H / 1080.0
        snap = Snapshot(ts=time.time(), size=(W, H))
        t0 = time.perf_counter()

        hand_cards, _ = self._zone_cards(frame, "hand", use_cache)
        snap.hand_cards = hand_cards
        snap.hand = sorted(c.env for c in hand_cards)
        t1 = time.perf_counter()

        table_cards, _ = self._zone_cards(frame, "table", use_cache)
        per_seat: Dict[str, List[Card]] = {s: [] for s in SEATS}
        for c in table_cards:
            if c.y1 < TABLE_SPLIT_Y * sy:
                seat = "left" if (c.x1 + c.x2) / 2 < TABLE_SPLIT_X * sx else "right"
            else:
                seat = "me"
            per_seat[seat].append(c)
        snap.play_cards = per_seat
        snap.plays = {s: sorted(c.env for c in cs) for s, cs in per_seat.items()}
        t2 = time.perf_counter()

        bottom_cards, _ = self._zone_cards(frame, "bottom", use_cache)
        snap.bottom_cards = bottom_cards
        snap.bottom = sorted(c.env for c in bottom_cards)
        t3 = time.perf_counter()

        snap.counter = read_counter(frame, self.digits)
        snap.counts = {"left": read_badge(frame, "left", self.digits), "right": read_badge(frame, "right", self.digits)}
        t4 = time.perf_counter()

        snap.clock, _ = self.sprites.find_clock(frame)
        snap.passes = self.sprites.passes(frame)
        t5 = time.perf_counter()
        snap.timings = {
            "hand": (t1 - t0) * 1000, "table": (t2 - t1) * 1000, "bottom": (t3 - t2) * 1000,
            "digits": (t4 - t3) * 1000, "sprites": (t5 - t4) * 1000, "total": (t5 - t0) * 1000,
        }
        return snap


ENV_TO_STR = {3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K",
              14: "A", 17: "2", 20: "小王", 30: "大王"}


def fmt(cards: List[int]) -> str:
    return " ".join(ENV_TO_STR.get(c, str(c)) for c in sorted(cards)) if cards else "-"


def describe(snap: Snapshot) -> str:
    cnt = "".join(str(snap.counter[r]) for r in (30, 20, 17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)) if snap.counter else "none"
    return (f"hand[{len(snap.hand)}]={fmt(snap.hand)} | L={fmt(snap.plays.get('left', []))}"
            f"{' 不出' if snap.passes.get('left') else ''} R={fmt(snap.plays.get('right', []))}"
            f"{' 不出' if snap.passes.get('right') else ''} M={fmt(snap.plays.get('me', []))}"
            f"{' 不出' if snap.passes.get('me') else ''} | clock={snap.clock} counts={snap.counts.get('left')}/"
            f"{snap.counts.get('right')} counter={cnt} bottom={fmt(snap.bottom)}")
