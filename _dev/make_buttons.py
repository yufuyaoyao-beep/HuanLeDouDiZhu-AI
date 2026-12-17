"""Cut the action-button label templates (叫地主 / 出牌 / 不出 ...) out of recorded frames.

The labels are white text on orange or blue buttons, always drawn the same size, so a binary
"white ink" mask of each label is a good template. Boxes were found with a white-text blob
search on _dev/frames/rec5 (经典初级场, 1920x1080).

    python _dev/make_buttons.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlddz_buttons import white_mask  # noqa: E402

REC = ROOT / "_dev" / "frames" / "rec5"
# label: (frame, x1, y1, x2, y2) of the white text, full-frame pixels
BOXES = {
    "叫地主": (708, 689, 544, 844, 593),
    "不叫": (708, 1126, 543, 1242, 592),
    "抢地主": (1664, 687, 544, 844, 593),
    "不抢": (1664, 1127, 543, 1246, 592),
    "加倍": (772, 520, 542, 639, 590),
    "超级加倍": (772, 969, 539, 1180, 588),
    "不加倍": (772, 1309, 539, 1467, 588),
    "要不起": (817, 952, 541, 1110, 591),
    "不出": (1070, 592, 544, 709, 594),
    "提示": (1070, 1020, 541, 1140, 590),
    "出牌": (1070, 1264, 542, 1379, 590),
    "开始游戏": (1400, 849, 556, 1061, 604),
    "明牌": (724, 870, 546, 962, 594),
}
PAD = 4

labels, masks = [], []
for label, (fr, x1, y1, x2, y2) in BOXES.items():
    im = cv2.imdecode(np.fromfile(str(REC / f"{fr:06d}.jpg"), dtype=np.uint8), 1)
    crop = im[y1 - PAD:y2 + PAD, x1 - PAD:x2 + PAD]
    labels.append(label)
    masks.append(white_mask(crop))
    print(label, crop.shape[1], "x", crop.shape[0], "ink", int(masks[-1].sum() // 255))

out = ROOT / "hlddz_assets" / "buttons.npz"
np.savez_compressed(out, labels=np.array(labels), **{f"m{i}": m for i, m in enumerate(masks)})
print("saved", out)
