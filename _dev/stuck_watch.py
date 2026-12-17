"""Watch the live server while auto-play runs and stop as soon as something looks stuck.

Stuck = auto-play (and 连打) on, and nothing has changed for STUCK seconds: no new move in the
game log, no new auto-play step, same phase, same buttons on screen. Also stops on a ⚠ status
that lasts, or a recognition error that lasts. On stopping it saves the current frame to
_dev/frames/stuck/ and prints what it saw, so the screen can be looked at afterwards.

    python _dev/stuck_watch.py [port] [max_minutes] [stuck_seconds]

Exit code: 0 = ran the full time without trouble, 2 = stuck, 3 = auto-play switched off for
a while (user stopped playing).
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
max_min = float(sys.argv[2]) if len(sys.argv) > 2 else 60
STUCK = float(sys.argv[3]) if len(sys.argv) > 3 else 90
base = f"http://127.0.0.1:{port}"
out = Path(__file__).resolve().parent / "frames" / "stuck"
out.mkdir(parents=True, exist_ok=True)


def get(path):
    return urllib.request.urlopen(base + path, timeout=3).read()


def save_frame(tag):
    try:
        p = out / (time.strftime("%H%M%S_") + tag + ".jpg")
        p.write_bytes(get("/api/vision/frame"))
        return p
    except Exception as e:
        return f"(frame not saved: {e})"


t0 = time.time()
last_sig, since = None, time.time()
warn_since = err_since = off_since = None
notes, seen_auto, games = [], set(), 0
last_phase = None
while time.time() - t0 < max_min * 60:
    try:
        st = json.loads(get("/api/vision/state").decode("utf-8"))
    except Exception as e:
        err_since = err_since or time.time()
        if time.time() - err_since > 60:
            print(time.strftime("%H:%M:%S"), "server not answering:", e)
            sys.exit(2)
        time.sleep(2)
        continue
    now = time.time()
    g, a = st.get("game") or {}, st.get("auto") or {}
    logs, alog = g.get("logs") or [], a.get("log") or []
    for line in alog:
        if line not in seen_auto:
            seen_auto.add(line)
            if "⚠" in line or "提示" in line:
                notes.append(line)
    phase = g.get("phase")
    if phase == "over" and last_phase in ("bidding", "playing"):
        games += 1
    last_phase = phase

    if not a.get("enabled") or not st.get("running"):
        off_since = off_since or now
        if now - off_since > 600:
            print(time.strftime("%H:%M:%S"), f"auto-play off for 10 min; games seen: {games}")
            print("notes:", *notes[-10:], sep="\n  ")
            sys.exit(3)
        last_sig, since = None, now
        time.sleep(2)
        continue
    off_since = None

    status = a.get("status") or ""
    err = st.get("last_error") or ""
    pause = ("out of beans" if "欢乐豆不够" in status else
             "game window covered and not drawing" if "被别的窗口挡住" in err else
             "连打 off, waiting between games" if "没开自动开局" in status else None)
    if pause:                          # known pauses that wait for the user
        if not notes or pause not in notes[-1]:
            notes.append(time.strftime("%H:%M:%S ") + "paused: " + pause)
        last_sig, since, warn_since = None, now, None
        time.sleep(2)
        continue

    reasons = []
    sig = (len(logs), logs[-1] if logs else "", alog[-1] if alog else "", phase,
           tuple(a.get("buttons") or []), a.get("status"))
    if sig != last_sig:
        last_sig, since = sig, now
    elif now - since > STUCK:
        reasons.append(f"nothing changed for {int(now - since)} s")
    if "⚠" in status:
        warn_since = warn_since or now
        if now - warn_since > 10:
            reasons.append("warning status: " + status)
    else:
        warn_since = None
    if st.get("last_error"):
        err_since = err_since or now
        if now - err_since > 30:
            reasons.append("error: " + st["last_error"])
    else:
        err_since = None

    if reasons:
        frame = save_frame("stuck")
        print(time.strftime("%H:%M:%S"), "STUCK:", "; ".join(reasons))
        print("phase", phase, "| auto_next", a.get("auto_next"), "| status", status, "| buttons", a.get("buttons"))
        print("frame:", frame)
        print("game log tail:", *logs[-5:], sep="\n  ")
        print("auto log tail:", *alog[-6:], sep="\n  ")
        print("notes:", *notes[-10:], sep="\n  ")
        print("games seen:", games)
        sys.exit(2)
    time.sleep(2)

print(time.strftime("%H:%M:%S"), f"ran {max_min:.0f} min without getting stuck; games seen: {games}")
print("notes:", *notes[-15:], sep="\n  ")
