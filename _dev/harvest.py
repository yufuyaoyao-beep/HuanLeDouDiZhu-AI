"""Harvest glyph blobs from recorded frames and cluster them for labelling.

python _dev/harvest.py FRAME_DIR [step] -> _dev/harvest.npz + _dev/clusters/cNN.jpg montages
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hlddz_glyphs import extract_blobs, normalize_mask  # noqa: E402

ZONES = {  # ref 1920x1080: x1, y1, x2, y2, glyph_h, dark_ratio
    "hand": (60, 640, 1900, 1000, 66, 0.62),
    "table": (235, 250, 1690, 680, 55, 0.62),
    "bottom": (965, 18, 1135, 115, 40, 0.9),
}


def main():
    dirs = [Path(p) for p in sys.argv[1].split(",")]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    vecs, aspects, thumbs, meta = [], [], [], []
    for d in dirs:
        files = sorted(d.glob("*.jpg"))[::step]
        for f in files:
            im = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)
            if im is None:
                continue
            H, W = im.shape[:2]
            sx, sy = W / 1920.0, H / 1080.0
            for z, (x1, y1, x2, y2, gh, dr) in ZONES.items():
                X1, Y1, X2, Y2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
                roi = im[Y1:Y2, X1:X2]
                for b in extract_blobs(roi, gh * sy, dr):
                    if b.h < gh * sy * 0.45:
                        continue
                    vecs.append(normalize_mask(b.mask))
                    aspects.append(np.log(b.w / max(1.0, b.h)))
                    pad = 3
                    crop = roi[max(0, b.y1 - pad):b.y2 + pad, max(0, b.x1 - pad):b.x2 + pad]
                    s = 44.0 / max(crop.shape[:2])
                    t = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
                    canvas = np.full((44, 44, 3), 255, np.uint8)
                    canvas[:t.shape[0], :t.shape[1]] = t
                    thumbs.append(canvas)
                    meta.append(f"{d.name}/{f.stem}|{z}|{X1 + b.x1}|{Y1 + b.y1}|{b.w}|{b.h}|{b.holes}|{b.red_ratio:.2f}")
    vecs = np.array(vecs, np.float32)
    aspects = np.array(aspects, np.float32)
    print("blobs:", len(vecs))
    feats = np.hstack([vecs, aspects[:, None] * 0.5]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    _, lab, _ = cv2.kmeans(feats, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(-1)
    out = ROOT / "_dev" / "clusters"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    rng = np.random.default_rng(0)
    for c in range(k):
        idx = np.nonzero(lab == c)[0]
        if len(idx) == 0:
            continue
        pick = idx if len(idx) <= 60 else rng.choice(idx, 60, replace=False)
        cols = 15
        rows = (len(pick) + cols - 1) // cols
        sheet = np.full((rows * 46, cols * 46, 3), 60, np.uint8)
        for n, i in enumerate(pick):
            r, cc = divmod(n, cols)
            sheet[r * 46:r * 46 + 44, cc * 46:cc * 46 + 44] = thumbs[i]
        cv2.imencode(".jpg", sheet)[1].tofile(str(out / f"c{c:02d}_n{len(idx)}.jpg"))
    np.savez_compressed(ROOT / "_dev" / "harvest.npz", vecs=vecs, aspects=aspects, labels=lab,
                        thumbs=np.array(thumbs), meta=np.array(meta))
    print("clusters ->", out)


if __name__ == "__main__":
    main()
