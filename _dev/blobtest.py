import sys; sys.path.insert(0, '.')
import cv2, numpy as np
from hlddz_glyphs import *
f = sys.argv[1]; out = sys.argv[2]
im = cv2.imdecode(np.fromfile(f, dtype=np.uint8), 1)
zones = {'hand': (60, 640, 1900, 1000, 66, 0.62), 'table': (235, 250, 1690, 680, 55, 0.62), 'bottom': (965, 18, 1135, 115, 40, 0.9)}
vis = im.copy()
for z, (x1, y1, x2, y2, gh, dr) in zones.items():
    bl = extract_blobs(im[y1:y2, x1:x2], gh, dr)
    print(z, len(bl))
    for b in bl:
        cv2.rectangle(vis, (b.x1 + x1, b.y1 + y1), (b.x2 + x1, b.y2 + y1), (0, 255, 0), 2)
cv2.imencode('.jpg', vis[0:1000, 230:1700])[1].tofile(out)
