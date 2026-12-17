import sys, time; sys.path.insert(0, '.')
import cv2, numpy as np
from hlddz_glyphs import *
clf = GlyphClassifier()
ZONES = {'hand': (60, 640, 1900, 1000, 66, 0.62), 'table': (235, 250, 1690, 680, 55, 0.62), 'bottom': (965, 18, 1135, 115, 40, 0.9)}
for f in sys.argv[1:]:
    im = cv2.imdecode(np.fromfile(f, dtype=np.uint8), 1)
    print('==', f)
    for z, (x1, y1, x2, y2, gh, dr) in ZONES.items():
        t = time.perf_counter()
        bl = extract_blobs(im[y1:y2, x1:x2], gh, dr)
        clf.classify(bl)
        cards = assemble_cards(bl, gh)
        dt = (time.perf_counter() - t) * 1000
        print(f'  {z:6s} {dt:5.1f}ms', ' '.join(f'{c.rank}@{c.x1+x1},{c.y1+y1}' for c in cards))
        odd = [(b.label, round(b.dist, 2), b.x1 + x1, b.y1 + y1) for b in bl if b.dist > 0.2]
        if odd: print('     far:', odd[:8])
