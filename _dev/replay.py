"""Replay recorded frames through TableReader + GameTracker and print what the tracker logs.

python _dev/replay.py FRAME_DIR [start] [end] [--verbose]
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hlddz_tracker import GameTracker  # noqa: E402
from hlddz_vision import TableReader, describe, fmt  # noqa: E402


def main():
    d = Path(sys.argv[1])
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    verbose = "--verbose" in sys.argv
    start = int(args[0]) if len(args) > 0 else 0
    end = int(args[1]) if len(args) > 1 else 10 ** 9
    files = sorted(d.glob("*.jpg"))[start:end]
    reader = TableReader()
    cur = {"i": 0}
    tracker = GameTracker(log_cb=lambda m: print(f"  {cur['i']:05d}  {m}"))
    t_total = 0.0
    last_payload_ver = -1
    for f in files:
        cur["i"] = int(f.stem)
        im = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), 1)
        if im is None:
            continue
        t = time.perf_counter()
        snap = reader.read(im)
        if "--no-counter" in sys.argv:
            snap.counter = None   # simulate playing without the 记牌器 item
        changed = tracker.update(snap)
        t_total += time.perf_counter() - t
        if verbose:
            print(f"{cur['i']:05d} {describe(snap)} | next={tracker.next_actor} armed={[k for k, v in tracker._armed.items() if v]} pass={[k for k in ('me', 'right', 'left') if tracker._s['pass_' + k].value]}")
        if changed and tracker.phase == "playing":
            p = tracker.payload()
            if p and tracker.next_actor == "me" and tracker.version != last_payload_ver:
                last_payload_ver = tracker.version
                print(f"  {cur['i']:05d}     -> 轮到我：手牌 {fmt(p['hand_cards'])}  剩余 {p['num_cards_left_dict']}")
    print(f"frames={len(files)} avg={t_total / max(1, len(files)) * 1000:.1f}ms")


if __name__ == "__main__":
    main()
