import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
maps = {
    "counter": {0: "1", 1: "3", 2: "0", 3: "2", 4: "4", 5: "0", 6: "0", 7: "0"},
    "badge": {0: "2", 1: "1", 2: "8", 3: "7", 4: "0", 5: "4", 6: "9", 7: "3", 8: "6", 9: "2", 10: "1", 11: "1", 12: "6", 13: "2"},
}
extra = {}
for p in sys.argv[1:]:
    extra.update({k: v for k, v in np.load(p).items()})
d = dict(np.load(ROOT / "_dev" / "harvest_digits.npz"))
out = {}
rng = np.random.default_rng(0)
for kind, m in maps.items():
    lab = np.array([m[int(c)] for c in d[f"{kind}_clusters"]])
    vecs, asp = d[f"{kind}_vecs"], d[f"{kind}_aspects"]
    sel = []
    for l in sorted(set(lab)):
        idx = np.nonzero(lab == l)[0]
        if len(idx) > 120:
            idx = rng.choice(idx, 120, replace=False)
        sel.extend(idx.tolist())
    sel = np.array(sorted(sel))
    out[f"{kind}_vecs"] = vecs[sel].astype(np.float16)
    out[f"{kind}_aspects"] = asp[sel]
    out[f"{kind}_labels"] = lab[sel]
    print(kind, {l: int((lab[sel] == l).sum()) for l in sorted(set(lab))})
(ROOT / "hlddz_assets").mkdir(exist_ok=True)
np.savez_compressed(ROOT / "hlddz_assets" / "digits.npz", **out)
