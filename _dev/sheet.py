"""Make a contact sheet of recorded frames: python _dev/sheet.py DIR START STEP COUNT OUT [cols] [x1 y1 x2 y2]"""
import sys
from pathlib import Path

import cv2
import numpy as np

d = Path(sys.argv[1])
start, step, count = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
out = sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 4
crop = [float(v) for v in sys.argv[7:11]] if len(sys.argv) > 10 else None
files = sorted(d.glob("*.jpg"))
tiles = []
for i in range(start, min(len(files), start + step * count), step):
    im = cv2.imdecode(np.fromfile(str(files[i]), dtype=np.uint8), 1)
    if crop:
        h, w = im.shape[:2]
        im = im[int(crop[1] * h):int(crop[3] * h), int(crop[0] * w):int(crop[2] * w)]
    tw = 1600 // cols
    th = int(im.shape[0] * tw / im.shape[1])
    t = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(t, files[i].stem, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(t, files[i].stem, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    tiles.append(t)
if not tiles:
    sys.exit("no frames")
th, tw = tiles[0].shape[:2]
rows = (len(tiles) + cols - 1) // cols
sheet = np.full((rows * th, cols * tw, 3), 40, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, cols)
    sheet[r * th:r * th + t.shape[0], c * tw:c * tw + t.shape[1]] = t
cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(out)
print(len(tiles), "tiles ->", out)
