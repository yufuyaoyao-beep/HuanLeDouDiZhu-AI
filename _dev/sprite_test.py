import sys; sys.path.insert(0, '.')
from pathlib import Path
import cv2, numpy as np, time
from hlddz_sprites import SpriteDetector
det = SpriteDetector()
files = sorted(Path('_dev/frames/rec2').glob('*.jpg'))
idx = [int(a) for a in sys.argv[1].split(',')]
for i in idx:
    im = cv2.imdecode(np.fromfile(str(files[i]), dtype=np.uint8), 1)
    t = time.perf_counter()
    c, cs = det.find_clock(im); p = det.scores(im, 'pass')
    dt = (time.perf_counter() - t) * 1000
    print(f'{i:05d} clock={str(c):5s} {dict((k, round(v, 2)) for k, v in cs.items())} pass={dict((k, round(v, 2)) for k, v in p.items())} {dt:.1f}ms')
