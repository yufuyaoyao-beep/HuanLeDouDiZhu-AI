"""Record the Happy DouDiZhu window (even when covered by other windows) for offline replay tests.

Usage: python _dev/record.py OUT_DIR [seconds] [fps]
Saves a JPEG whenever the picture changes, plus frames.txt with timestamps.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hlddz_capture import WindowCapturer, find_game_window  # noqa: E402


def main():
    out = Path(sys.argv[1])
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 600
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 6
    out.mkdir(parents=True, exist_ok=True)
    hwnd = find_game_window()
    if not hwnd:
        print("game window not found")
        return
    cap = WindowCapturer(hwnd)
    prev = None
    n = 0
    t_end = time.time() + secs
    log = open(out / "frames.txt", "a", encoding="utf-8")
    while time.time() < t_end:
        t0 = time.time()
        img = cap.grab()
        if img is not None:
            small = cv2.cvtColor(cv2.resize(img, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if prev is None or float(np.mean(cv2.absdiff(small, prev))) > 0.6:
                prev = small
                name = f"{n:05d}.jpg"
                cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(str(out / name))
                log.write(f"{name}\t{t0:.3f}\n")
                log.flush()
                n += 1
        time.sleep(max(0.0, 1.0 / fps - (time.time() - t0)))
    print("saved", n)


if __name__ == "__main__":
    main()
