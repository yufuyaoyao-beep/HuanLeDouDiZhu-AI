"""Dry run of 自动打 on a recording: nothing is clicked, the planned clicks are printed and
drawn on the frames (sheet saved to OUT.jpg). Time follows the recording's frames.txt.

    python _dev/auto_dryrun.py _dev/frames/rec5 OUT.jpg [start] [end] [--next]

--next switches on 自动开下一局 (继续游戏 / 开始游戏 / 星星保护).

The frames show what the human did, not what auto-play would have done, so after the first
selection step of a turn it just keeps re-planning; the first plan of each situation is the
interesting one.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import screen_recognizer as sr  # noqa: E402
from web_app import DouZeroEngine  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
d = Path(args[0])
out = args[1]
start = int(args[2]) if len(args) > 2 else 0
end = int(args[3]) if len(args) > 3 else 10 ** 9
stamps = {}
for line in (d / "frames.txt").read_text(encoding="utf-8").splitlines():
    k, v = line.split()
    stamps[int(k)] = float(v)
files = [f for f in sorted(d.glob("*.jpg"), key=lambda p: int(p.stem)) if start <= int(f.stem) <= end]

CLOCK = [0.0]
time.time = lambda: CLOCK[0]          # the auto-player's notion of "now" follows the recording

sr.BLACKBOX_DIR = None
eng = DouZeroEngine()
m = sr.AutoMonitor(lambda: eng)
m._save_debug_shot = lambda *a, **k: None
m.hwnd = 1
m._game_in_front = lambda: True
m.auto.set_enabled(True)
m.auto.auto_next = "--next" in sys.argv
cur = {}
shots = []


def fake_run(clicker, plan, frame_size):
    pts, note, cooldown = plan
    st = m.tracker
    print(f"{cur['f']}  {'/'.join(sorted(m.last_buttons)):<16} {note or m.auto.status:<28} clicks={pts}")
    if len(shots) < 40:
        im = cur["im"].copy()
        for x, y in pts:
            cv2.circle(im, (x, y), 14, (0, 0, 255), 4)
        cv2.putText(im, f"{cur['f']} {note or m.auto.status}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        shots.append(cv2.resize(im[420:1080], (640, 220)))
    m.auto.cooldown_until = CLOCK[0] + cooldown
    m.auto.busy = False


class Cap:
    last_error = ""

    def __init__(self):
        self.i = 0

    def grab(self):
        f = files[self.i]
        self.i += 1
        cur["f"] = f.stem
        CLOCK[0] = stamps.get(int(f.stem), CLOCK[0] + 0.1)
        cur["im"] = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)
        return cur["im"]


m._run_clicks = fake_run
m._capturer = Cap()
for _ in files:
    m._process_one_frame()
    time_real = __import__("time").sleep  # bid advice runs in a thread: give it a moment
    time_real(0.005)
print("\n".join(m.auto.log))
if shots:
    rows = [np.hstack(shots[i:i + 2] + [np.zeros_like(shots[0])] * (2 - len(shots[i:i + 2]))) for i in range(0, len(shots), 2)]
    cv2.imwrite(out, np.vstack(rows))
