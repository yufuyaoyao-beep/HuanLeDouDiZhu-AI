"""Condense the labelled glyph samples into per-class prototypes and check held-out accuracy."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_dev"))
from label import load  # noqa
d, labels = load()
vecs, aspects = d["vecs"].astype(np.float32), d["aspects"].astype(np.float32)
keep = labels != "review"
vecs, aspects, labels = vecs[keep], aspects[keep], labels[keep]
rng = np.random.default_rng(0)
perm = rng.permutation(len(labels))
test = perm[: len(perm) // 5]
train = perm[len(perm) // 5:]

def protos(idx, per=16, per_other=48):
    P, A, L = [], [], []
    for lab in sorted(set(labels[idx].tolist())):
        ii = idx[labels[idx] == lab]
        k = min(len(ii), per_other if lab == "other" else per)
        feats = np.hstack([vecs[ii], aspects[ii, None] * 0.5]).astype(np.float32)
        if k < len(ii):
            _, lab_k, cen = cv2.kmeans(feats, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
            # use the real sample nearest to each centre (keeps masks crisp)
            for c in range(k):
                members = ii[lab_k.reshape(-1) == c]
                if len(members) == 0:
                    continue
                f = np.hstack([vecs[members], aspects[members, None] * 0.5])
                j = members[np.argmin(((f - cen[c]) ** 2).sum(1))]
                P.append(vecs[j]); A.append(aspects[j]); L.append(lab)
        else:
            for j in ii:
                P.append(vecs[j]); A.append(aspects[j]); L.append(lab)
    return np.array(P, np.float32), np.array(A, np.float32), np.array(L)

def acc(P, A, L, idx):
    dist = 1.0 - vecs[idx] @ P.T + 0.6 * np.abs(aspects[idx, None] - A[None, :])
    pred = L[dist.argmin(1)]
    ok = pred == labels[idx]
    bad = [(labels[i], p) for i, p, o in zip(idx, pred, ok) if not o]
    return ok.mean(), bad

for per in (8, 16, 24):
    P, A, L = protos(train, per)
    a, bad = acc(P, A, L, test)
    print(f"per={per} protos={len(L)} held-out acc={a:.4f} errors={bad[:12]}")
P, A, L = protos(np.arange(len(labels)), 16)
np.savez_compressed(ROOT / "hlddz_assets" / "glyphs.npz", vecs=P.astype(np.float16), aspects=A, labels=L.astype(str))
print("saved", len(L))
