"""把录像喂给 AutoMonitor，打印叫地主 / 加倍建议在什么时候出现、内容是什么。

用法：python _dev/bid_replay.py _dev/frames/rec3
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import screen_recognizer as sr  # noqa: E402
from web_app import DouZeroEngine  # noqa: E402


class FakeCap:
    def __init__(self, files):
        self.files, self.i, self.last_error = files, 0, ""

    def grab(self):
        if self.i >= len(self.files):
            return None
        f = self.files[self.i]
        self.i += 1
        return cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)


eng = DouZeroEngine()
sr.BLACKBOX_DIR = None                       # a replay must not write frames or debug shots
m = sr.AutoMonitor(lambda: eng)
m._save_debug_shot = lambda *a, **k: None
files = sorted(Path(sys.argv[1]).glob("*.jpg"))
m._capturer = FakeCap(files)
last = None
for f in files:
    m._process_one_frame()
    time.sleep(0.02)
    st = m.get_state()
    b = st["bid"] or {}
    key = (st["game"]["phase"], b.get("stage"), b.get("status"), b.get("advice"), b.get("wp"), b.get("landlord_wp"))
    if key != last:
        last = key
        if not b:
            print(f.stem, st["game"]["phase"], "-")
        elif b.get("status") != "ready":
            print(f.stem, st["game"]["phase"], b.get("stage"), b.get("status"), (b.get("summary") or {}).get("text", ""), b.get("error", ""))
        elif b["stage"] == "bid":
            print(f.stem, "叫地主", sr.fmt(b["hand"]), "→", b["advice"], f"地主{b['landlord_wp']}% 农民{b['farmer_wp']}%",
                  b["level"], "|", b["summary"]["text"])
        else:
            print(f.stem, "加倍", sr.fmt(b["hand"]), b["position"], "→", b["advice"], f"{b['wp']}%", "|", b["reason"])
print("\n".join(st["game"]["logs"][-3:]))
