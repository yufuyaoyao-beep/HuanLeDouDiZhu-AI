"""Harvest counter / badge digit masks and cluster them: python _dev/harvest_digits.py DIRS step"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hlddz_digits import badge_digit_masks, counter_cell_masks, counter_panel_visible  # noqa: E402
from hlddz_glyphs import normalize_mask  # noqa: E402


def thumb(mask):
    ys, xs = np.nonzero(mask)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = 40.0 / max(m.shape)
    t = cv2.resize(m, (max(1, int(m.shape[1] * s)), max(1, int(m.shape[0] * s))), interpolation=cv2.INTER_NEAREST)
    c = np.zeros((44, 44), np.uint8)
    c[2:2 + t.shape[0], 2:2 + t.shape[1]] = t
    return cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)


def main():
    dirs = [Path(p) for p in sys.argv[1].split(",")]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    data = {"counter": ([], [], []), "badge": ([], [], [])}
    for d in dirs:
        for f in sorted(d.glob("*.jpg"))[::step]:
            im = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)
            if counter_panel_visible(im):
                for m in counter_cell_masks(im):
                    if cv2.countNonZero(m) == 0:
                        continue
                    ys, xs = np.nonzero(m)
                    data["counter"][0].append(normalize_mask(m))
                    data["counter"][1].append(np.log((xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)))
                    data["counter"][2].append(thumb(m))
            for side in ("left", "right"):
                ms = badge_digit_masks(im, side)
                for m in ms or []:
                    ys, xs = np.nonzero(m)
                    data["badge"][0].append(normalize_mask(m))
                    data["badge"][1].append(np.log((xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)))
                    data["badge"][2].append(thumb(m))
    out = {}
    for kind, (v, a, t) in data.items():
        v = np.array(v, np.float32)
        a = np.array(a, np.float32)
        k = 8 if kind == "counter" else 14
        feats = np.hstack([v, a[:, None] * 0.5]).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        _, lab, _ = cv2.kmeans(feats, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
        lab = lab.reshape(-1)
        rows = []
        rng = np.random.default_rng(0)
        for c in range(k):
            idx = np.nonzero(lab == c)[0]
            pick = idx if len(idx) <= 20 else rng.choice(idx, 20, replace=False)
            row = np.full((46, 60 + 20 * 46, 3), 50, np.uint8)
            cv2.putText(row, f"{c}", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            for n, i in enumerate(pick):
                row[1:45, 60 + n * 46:60 + n * 46 + 44] = t[i]
            rows.append(row)
        cv2.imencode(".jpg", np.vstack(rows))[1].tofile(str(ROOT / "_dev" / f"digits_{kind}.jpg"))
        out[f"{kind}_vecs"] = v
        out[f"{kind}_aspects"] = a
        out[f"{kind}_clusters"] = lab
        print(kind, len(v))
    np.savez_compressed(ROOT / "_dev" / "harvest_digits.npz", **out)


if __name__ == "__main__":
    main()
