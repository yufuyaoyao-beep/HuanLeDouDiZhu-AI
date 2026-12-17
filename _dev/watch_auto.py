"""Follow a live game on the local server: prints new tracker / auto-play log lines until the
game is over (or the time runs out); saves a frame when auto-play reports a problem.

    python _dev/watch_auto.py [port] [max_seconds]
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 420
base = f"http://127.0.0.1:{port}"
out = Path(__file__).resolve().parent / "frames" / "watch"
out.mkdir(parents=True, exist_ok=True)
seen_logs, seen_auto = [], []
t0 = time.time()
started = False
while time.time() - t0 < limit:
    try:
        st = json.loads(urllib.request.urlopen(base + "/api/vision/state", timeout=2).read().decode("utf-8"))
    except Exception as e:
        print("state error", e)
        time.sleep(1)
        continue
    g, auto = st["game"], st.get("auto") or {}
    logs = g.get("logs") or []
    for line in logs:
        if line not in seen_logs:
            seen_logs.append(line)
            print(time.strftime("%H:%M:%S"), "局", line, flush=True)
    for line in auto.get("log") or []:
        if line not in seen_auto:
            seen_auto.append(line)
            print(time.strftime("%H:%M:%S"), "自动", line, flush=True)
            if "⚠" in line:
                jpg = urllib.request.urlopen(base + "/api/vision/frame", timeout=2).read()
                (out / time.strftime("%H%M%S.jpg")).write_bytes(jpg)
    if st.get("last_error"):
        print("error:", st["last_error"], flush=True)
    if g.get("phase") in ("bidding", "playing"):
        started = True
    if started and g.get("phase") == "over":
        time.sleep(3)
        print("game over; auto status:", auto.get("status"), flush=True)
        break
    time.sleep(1.0)
