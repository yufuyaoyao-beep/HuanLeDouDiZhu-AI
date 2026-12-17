"""Apply cluster labels, find inconsistent samples with leave-one-out kNN, build the glyph DB.

python _dev/label.py check   -> writes _dev/flagged.jpg (samples whose neighbours disagree)
python _dev/label.py build   -> writes hlddz_assets/glyphs.npz
Per-sample overrides go into _dev/overrides.json  {"index": "label"}.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLUSTER_LABELS = json.loads((ROOT / "_dev" / "cluster_labels.json").read_text(encoding="utf-8"))
OVR_PATH = ROOT / "_dev" / "overrides.json"


def load():
    d = np.load(ROOT / "_dev" / "harvest.npz")
    lab = d["labels"]
    labels = np.array([CLUSTER_LABELS[str(int(c))] for c in lab], dtype=object)
    if OVR_PATH.exists():
        for k, v in json.loads(OVR_PATH.read_text(encoding="utf-8")).items():
            labels[int(k)] = v
    return d, labels


def knn_dist(vecs, aspects):
    sim = vecs @ vecs.T
    dist = 1.0 - sim + 0.6 * np.abs(aspects[:, None] - aspects[None, :])
    np.fill_diagonal(dist, 9.0)
    return dist


def main():
    mode = sys.argv[1]
    d, labels = load()
    vecs, aspects, thumbs = d["vecs"], d["aspects"], d["thumbs"]
    keep = labels != "review"
    if mode == "check":
        idx_all = np.arange(len(labels))
        dist = knn_dist(vecs, aspects)
        nn = np.argsort(dist, axis=1)[:, :5]
        flagged = []
        for i in idx_all:
            if labels[i] == "review":
                flagged.append(i)
                continue
            nl = [labels[j] for j in nn[i] if labels[j] != "review"]
            if not nl:
                continue
            top = max(set(nl), key=nl.count)
            if top != labels[i] and nl.count(top) >= 3:
                flagged.append(i)
        print("flagged", len(flagged))
        per_row = 20
        rows = []
        for r in range(0, len(flagged), per_row):
            chunk = flagged[r:r + per_row]
            row = np.full((62, per_row * 58, 3), 50, np.uint8)
            for n, i in enumerate(chunk):
                row[0:44, n * 58:n * 58 + 44] = thumbs[i]
                cv2.putText(row, str(i), (n * 58, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)
                cv2.putText(row, str(labels[i])[:6], (n * 58, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 200, 120), 1)
            rows.append(row)
        if rows:
            img = np.vstack(rows)
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(ROOT / "_dev" / "flagged.jpg"))
            print(img.shape)
    elif mode == "build":
        rng = np.random.default_rng(0)
        sel = []
        for lab in sorted(set(labels[keep].tolist())):
            idx = np.nonzero(labels == lab)[0]
            cap = 260 if lab == "other" else 220
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            sel.extend(idx.tolist())
        sel = np.array(sorted(sel))
        out = ROOT / "hlddz_assets"
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / "glyphs.npz", vecs=vecs[sel].astype(np.float16), aspects=aspects[sel],
                            labels=np.array([str(x) for x in labels[sel]]))
        counts = {}
        for x in labels[sel]:
            counts[x] = counts.get(x, 0) + 1
        print("built", len(sel), counts)


if __name__ == "__main__":
    main()
