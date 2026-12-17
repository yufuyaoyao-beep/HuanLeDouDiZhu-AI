"""Does the game take our clicks? Waits for an opponent's turn, raises my lowest card and lowers
it again, checking each step on screen. Nothing is played.

    python _dev/click_test.py [post|send] [wait_seconds]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hlddz_buttons import ButtonReader  # noqa: E402
from hlddz_capture import WindowCapturer, find_game_window  # noqa: E402
from hlddz_input import Clicker  # noqa: E402
from hlddz_tracker import hand_well_formed  # noqa: E402
from hlddz_vision import TableReader  # noqa: E402
from hlddz_autoplay import AutoPlayer  # noqa: E402

method = sys.argv[1] if len(sys.argv) > 1 else "post"
wait = float(sys.argv[2]) if len(sys.argv) > 2 else 240
hwnd = find_game_window()
cap = WindowCapturer(hwnd)
reader, buttons = TableReader(), ButtonReader()
clicker = Clicker(hwnd, method)


def look():
    fr = cap.grab()
    s = reader.read(fr)
    b = buttons.read(fr)
    ok = bool(s.hand_cards) and hand_well_formed(s)
    raised = AutoPlayer._raised(s.hand_cards, s.size) if ok else None
    return s, b, ok, raised


t0 = time.time()
while time.time() - t0 < wait:
    s, b, ok, raised = look()
    if ok and not b and s.clock in ("left", "right") and raised == set() and len(s.hand_cards) >= 3:
        break
    time.sleep(0.3)
else:
    sys.exit("no quiet moment (opponent's turn, nothing raised) came up")

i = len(s.hand_cards) - 1
x, y = AutoPlayer._card_point(s.hand_cards, i, s.size)
card = s.hand_cards[i]
print(f"clock={s.clock}  clicking {card.rank} at ({x},{y}) with {method}")
clicker.click(x, y, s.size)
time.sleep(0.45)
s2, b2, ok2, r2 = look()
print("after 1st click: raised", r2, "y1 of that card", [c.y1 for c in s2.hand_cards][-1:])
up = r2 is not None and (len(s2.hand_cards) - 1) in r2
clicker.click(x, y - 0 if not up else y - 32, s.size)     # a raised card sits ~32 px higher
time.sleep(0.45)
s3, b3, ok3, r3 = look()
print("after 2nd click: raised", r3)
print("RESULT:", "clicks work" if up and r3 == set() else ("raised but not lowered" if up else "click not taken"))
