"""Drive AutoMonitor with recorded frames and print the advice it gives on my turns."""
import sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import screen_recognizer as sr
from web_app import DouZeroEngine

class FakeCap:
    def __init__(self, files): self.files, self.i, self.last_error = files, 0, ""
    def grab(self):
        if self.i >= len(self.files): return None
        f = self.files[self.i]; self.i += 1
        return cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)

eng = DouZeroEngine()
sr.BLACKBOX_DIR = None                       # a replay must not write frames or debug shots
m = sr.AutoMonitor(lambda: eng)
m._save_debug_shot = lambda *a, **k: None
files = sorted(Path(sys.argv[1]).glob('*.jpg'))[int(sys.argv[2]):int(sys.argv[3])]
m._capturer = FakeCap(files)
last = None
t0 = time.perf_counter()
for f in files:
    m._process_one_frame()
    st = m.get_state()
    recs = st['ai']['recommendations']
    key = (st['game']['acting_pos'], tuple(st['game']['my_hand']), tuple(r['display'] for r in recs[:3]))
    if recs and key != last:
        last = key
        print(f.stem, 'hand', sr.fmt(st['game']['my_hand']), '->', [(r['display'], round(r['wp'], 1)) for r in recs[:3]])
print('avg ms/frame', round((time.perf_counter() - t0) * 1000 / len(files), 1))
st = m.get_state()
print('\n'.join(st['game']['logs'][-6:]))
print('error:', st['last_error'], '| jpeg', len(m.get_latest_jpeg() or b''))
