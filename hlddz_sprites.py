"""Small fixed UI sprites of Happy DouDiZhu found by masked template matching.

* clock     - the alarm clock next to whoever has to act now (turn indicator); the one in front
              of me is drawn ~1.2x larger and moves a bit depending on which buttons are shown
* pass      - the blue "不出" text a player leaves on the table after passing

Templates live in hlddz_assets/*.png (+ *_mask.png), cut from real 1920x1080 frames.
A cheap colour pre-check skips the matching when the sprite clearly is not there.
"""
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

ASSET_DIR = Path(__file__).resolve().parent / "hlddz_assets"
WORK_SCALE = 0.4

# sprite -> spot -> (template name, centre x, centre y, search pad x, search pad y) at 1920x1080
SPOTS: Dict[str, Dict[str, Tuple[str, int, int, int, int]]] = {
    "clock": {
        "left": ("clock", 366, 370, 50, 36),
        "right": ("clock", 1555, 370, 50, 36),
        "me": ("clock_me", 900, 586, 140, 36),
    },
    "pass": {
        "left": ("pass", 408, 358, 60, 30),
        "right": ("pass", 1526, 358, 60, 30),
        "me": ("pass", 960, 611, 70, 30),
    },
}
THRESHOLDS = {"clock": 0.62, "pass": 0.88}


def _imread(p: Path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flags)


def _precheck(name: str, roi: np.ndarray) -> bool:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if name == "clock":
        m = (h >= 8) & (h <= 28) & (s >= 200) & (v >= 200)
        return float(m.mean()) >= 0.02
    m = (h >= 95) & (h <= 125) & (s >= 90) & (v >= 110)
    return float(m.mean()) >= 0.05


class SpriteDetector:
    def __init__(self):
        self.tpl: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for tname in ("clock", "clock_me", "pass"):
            t, m = ASSET_DIR / f"{tname}.png", ASSET_DIR / f"{tname}_mask.png"
            if t.exists() and m.exists():
                self.tpl[tname] = (_imread(t), _imread(m, cv2.IMREAD_GRAYSCALE))
        self._scaled: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _scaled_tpl(self, tname: str, H: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (tname, H)
        if key not in self._scaled:
            tpl, mask = self.tpl[tname]
            s = WORK_SCALE * H / 1080.0
            size = (max(4, int(tpl.shape[1] * s)), max(4, int(tpl.shape[0] * s)))
            t2 = cv2.resize(tpl, size, interpolation=cv2.INTER_AREA)
            m2 = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            self._scaled[key] = (t2, (m2 > 127).astype(np.uint8) * 255)
        return self._scaled[key]

    def score(self, frame: np.ndarray, name: str, spot: str) -> float:
        tname, cx, cy, pw, ph = SPOTS[name][spot]
        if tname not in self.tpl:
            return 0.0
        H, W = frame.shape[:2]
        sx, sy = W / 1920.0, H / 1080.0
        tpl, _ = self.tpl[tname]
        x1 = max(0, int((cx - tpl.shape[1] / 2 - pw) * sx))
        x2 = min(W, int((cx + tpl.shape[1] / 2 + pw) * sx))
        y1 = max(0, int((cy - tpl.shape[0] / 2 - ph) * sy))
        y2 = min(H, int((cy + tpl.shape[0] / 2 + ph) * sy))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0
        small = cv2.resize(roi, (max(1, int(roi.shape[1] * WORK_SCALE)), max(1, int(roi.shape[0] * WORK_SCALE))),
                           interpolation=cv2.INTER_AREA)
        if not _precheck(name, small):
            return 0.0
        t2, m2 = self._scaled_tpl(tname, H)
        if small.shape[0] < t2.shape[0] or small.shape[1] < t2.shape[1]:
            return 0.0
        res = cv2.matchTemplate(small, t2, cv2.TM_CCOEFF_NORMED, mask=m2)
        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        return float(res.max())

    def scores(self, frame: np.ndarray, name: str) -> Dict[str, float]:
        return {spot: self.score(frame, name, spot) for spot in SPOTS[name]}

    def find_clock(self, frame: np.ndarray) -> Tuple[Optional[str], Dict[str, float]]:
        sc = self.scores(frame, "clock")
        best = max(sc, key=sc.get)
        return (best if sc[best] >= THRESHOLDS["clock"] else None), sc

    def passes(self, frame: np.ndarray) -> Dict[str, bool]:
        return {spot: v >= THRESHOLDS["pass"] for spot, v in self.scores(frame, "pass").items()}
