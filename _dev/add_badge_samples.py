"""Add badge digit samples from the dealing animation, where both badges count 1, 2, ... 17.

python _dev/add_badge_samples.py FRAME_DIR start end
The true value of each frame is recovered from the monotonic count (a misread value that
does not fit between its neighbours is replaced), then every digit mask is stored with its
label in hlddz_assets/digits.npz.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hlddz_digits import DigitDB, badge_digit_masks, read_badge  # noqa: E402
from hlddz_glyphs import normalize_mask  # noqa: E402

d = Path(sys.argv[1])
a, b = int(sys.argv[2]), int(sys.argv[3])
db = DigitDB()
files = sorted(d.glob("*.jpg"))[a:b]
reads = []
for f in files:
    im = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)
    reads.append((f, im, read_badge(im, "left", db), read_badge(im, "right", db)))

# the true sequence per side: a reading that breaks the 1, 2, 3 ... order is a misread; it
# is labelled only when its neighbours leave exactly one possible value (e.g. 4, ?, 6 -> 5)
vecs, asps, labs = [], [], []
fixed = {}
for idx, side in ((2, "left"), (3, "right")):
    vals = [rec[idx] for rec in reads]
    ok = [False] * len(vals)
    best = 0
    for i, v in enumerate(vals):
        if v is not None and best <= v <= best + 2:
            ok[i], best = True, v
    truth = [None] * len(vals)
    for i, v in enumerate(vals):
        if v is None:
            continue
        if ok[i]:
            truth[i] = v
            continue
        prev = next((vals[j] for j in range(i - 1, -1, -1) if ok[j]), None)
        nxt = next((vals[j] for j in range(i + 1, len(vals)) if ok[j]), None)
        if prev is not None and nxt is not None and nxt == prev + 2:
            truth[i] = prev + 1
            fixed[(reads[i][0].stem, side)] = (v, prev + 1)
    for rec, t in zip(reads, truth):
        if not t:
            continue
        digits = list(str(t))
        ms = badge_digit_masks(rec[1], side)
        if not ms or len(ms) != len(digits):
            continue
        for m, dg in zip(ms, digits):
            ys, xs = np.nonzero(m)
            vecs.append(normalize_mask(m))
            asps.append(np.log((xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)))
            labs.append(dg)
print("corrected:", fixed)
labs = np.array(labs)
print({k: int((labs == k).sum()) for k in sorted(set(labs.tolist()))})

old = dict(np.load(ROOT / "hlddz_assets" / "digits.npz"))
keep = {"5", "6", "3"}  # add the digits that were missing or confused
sel = np.array([l in keep for l in labs])
old["badge_vecs"] = np.vstack([old["badge_vecs"], np.array(vecs, np.float32)[sel].astype(np.float16)])
old["badge_aspects"] = np.concatenate([old["badge_aspects"], np.array(asps, np.float32)[sel]])
old["badge_labels"] = np.concatenate([old["badge_labels"].astype(str), labs[sel]])
np.savez_compressed(ROOT / "hlddz_assets" / "digits.npz", **old)
print("badge set now", {k: int((old["badge_labels"] == k).sum()) for k in sorted(set(old["badge_labels"].tolist()))})
