import sys; sys.path.insert(0, '.')
from pathlib import Path
import cv2, numpy as np
from hlddz_vision import TableReader, describe
r = TableReader()
print('ready', r.ready)
files = sorted(Path(sys.argv[1]).glob('*.jpg'))
idx = [int(a) for a in sys.argv[2].split(',')]
for i in idx:
    im = cv2.imdecode(np.fromfile(str(files[i]), dtype=np.uint8), 1)
    s = r.read(im, use_cache=False)
    print(f'{i:05d}', describe(s), ' t=' + ' '.join(f'{k}:{v:.0f}' for k, v in s.timings.items()))
