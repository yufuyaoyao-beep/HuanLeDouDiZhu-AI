"""Cut the between-games templates (继续游戏, the 星星保护 dialog) out of saved screens.

These buttons have dark text on a yellow or light-blue face, so instead of the white-ink masks
of hlddz_buttons they are matched as grayscale crops at half resolution (960x540) near a fixed
position. Each rough box below is tightened to the dark text inside it.

    python _dev/make_screen_buttons.py [--show OUT.jpg]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "_dev" / "frames" / "screens"
PAD = 3
# label: (file, rough box x1, y1, x2, y2 in half-res pixels, face colour or None)
BOXES = {
    "继续游戏": ("result_win.jpg", (540, 460, 650, 495), "yellow"),
    "星星保护": ("star_dialog_960.jpg", (385, 100, 575, 155), None),
    "头衔保护": ("title_dialog.jpg", (385, 100, 575, 155), None),    # same dialog, 放弃 / 保护头衔
    # just the 免 of "免广告返还星星": the paid version would read 看广告…
    "免广告": ("star_dialog_960.jpg", (460, 312, 482, 338), None),
    "返还星星": ("star_dialog_960.jpg", (545, 358, 650, 394), "yellow"),
    "放弃": ("star_dialog_960.jpg", (335, 358, 415, 394), "blue"),
    # out of beans: "送你欢乐豆补助" (light text on the dimmed table) and its claim button,
    # which plays a video ad, so it is recognised but never clicked
    "领豆补助": ("subsidy.jpg", (318, 66, 645, 116), None),
    "立即领豆": ("subsidy.jpg", (400, 426, 548, 460), "yellow"),
    # after a win: "赢豆暴击 · 分享到群，额外赢取更多欢乐豆" - claiming shares into a WeChat
    # group, so only the small 放弃 link next to it is ever clicked
    "赢豆暴击": ("share_bonus.jpg", (365, 92, 590, 150), None),
    "暴击领豆": ("share_bonus.jpg", (440, 355, 552, 386), None),
    "放弃链接": ("share_bonus.jpg", (310, 372, 360, 398), None),
}
LIGHT_TEXT = {"领豆补助", "赢豆暴击", "暴击领豆"}
CONTRAST = {"放弃链接": 20}     # pale text: smaller brightness gap to the face (default 45)


def half(path: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), 1)
    return cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA) if im.shape[1] != 960 else im


labels, tpls, boxes, faces, crops = [], [], [], [], []
for label, (fn, (x1, y1, x2, y2), face) in BOXES.items():
    im = half(SRC / fn)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    reg = gray[y1:y2, x1:x2]
    gap = CONTRAST.get(label, 45)
    if label in LIGHT_TEXT:
        ys, xs = np.nonzero(reg > np.median(reg) + gap)
    else:
        ys, xs = np.nonzero(reg < np.median(reg) - gap)  # text is darker than its face
    tx1, ty1 = x1 + xs.min() - PAD, y1 + ys.min() - PAD
    tx2, ty2 = x1 + xs.max() + 1 + PAD, y1 + ys.max() + 1 + PAD
    labels.append(label)
    tpls.append(gray[ty1:ty2, tx1:tx2].copy())
    boxes.append((tx1, ty1, tx2, ty2))
    faces.append(face or "")
    hsv = cv2.cvtColor(im[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    light = hsv[..., 2] > 150
    print(f"{label}: box {tx1},{ty1},{tx2},{ty2}  "
          f"face h~{np.median(hsv[..., 0][light]):.0f} s~{np.median(hsv[..., 1][light]):.0f} "
          f"v~{np.median(hsv[..., 2][light]):.0f}")
    crops.append(cv2.resize(im[ty1:ty2, tx1:tx2], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))

out = ROOT / "hlddz_assets" / "screen_buttons.npz"
np.savez_compressed(out, labels=np.array(labels), boxes=np.array(boxes), faces=np.array(faces),
                    **{f"t{i}": t for i, t in enumerate(tpls)})
print("saved", out)
if "--show" in sys.argv:
    w = max(c.shape[1] for c in crops)
    sheet = np.vstack([cv2.copyMakeBorder(c, 4, 4, 0, w - c.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 255))
                       for c in crops])
    cv2.imwrite(sys.argv[sys.argv.index("--show") + 1], sheet)
