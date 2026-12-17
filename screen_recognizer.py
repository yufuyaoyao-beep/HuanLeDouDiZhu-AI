"""Live screen monitor for Tencent Happy DouDiZhu (腾讯欢乐斗地主) + DouZero advisor.

Rewritten 2026-12: the old version read the cards with a general OCR engine and rebuilt the
game from play animations it saw for a fraction of a second. Now:

* hlddz_capture  - grabs the game window even when it is covered (PrintWindow)
* hlddz_vision   - reads hand / table / bottom cards with glyph templates (no OCR), the
                   记牌器 counter, the opponents' cards-left badges, the turn clock, "不出"
* hlddz_tracker  - keeps the game state from the numbers the game itself shows and only
                   records a move once those numbers confirm it

The public API (AutoMonitor, ROI_PRESETS, list_windows) and the state JSON are unchanged, so
web_app.py, web_ui.html and overlay_hud.py work as before.
"""
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from hlddz_autoplay import AutoPlayer
from hlddz_bid import BidAdvisor, hand_summary
from hlddz_buttons import ButtonReader, ScreenButtonReader
from hlddz_capture import WindowCapturer, find_game_window, list_windows  # noqa: F401  (re-exported)
from hlddz_input import Clicker, give_focus_back
from hlddz_tracker import POS_LABEL, POSITIONS, GameTracker, hand_well_formed
from hlddz_vision import TABLE_SPLIT_X, TABLE_SPLIT_Y, ZONES, Snapshot, TableReader, fmt

BASE_DIR = Path(__file__).resolve().parent
DEBUG_SHOTS_DIR = BASE_DIR / "debug_shots"
RECORD_DIR = os.environ.get("HLDDZ_RECORD_DIR")   # set to save every changed frame (debugging)
# Without HLDDZ_RECORD_DIR the newest changed frames are still kept here (oldest deleted), so a
# game that went wrong can be replayed with _dev/replay.py. Set to None to turn it off.
BLACKBOX_DIR: Optional[Path] = BASE_DIR / "_dev" / "frames" / "live"
BLACKBOX_KEEP = 1500


def _norm(box, W=1920.0, H=1080.0):
    x1, y1, x2, y2 = box[:4]
    return [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)]


# The zones are fixed by the game's layout and found automatically; they are only reported so
# the web page can draw them on the preview.
_T = ZONES["table"]
FIXED_ROIS: Dict[str, List[float]] = {
    "bottom_cards": _norm(ZONES["bottom"]),
    "left_play": _norm((_T[0], _T[1], TABLE_SPLIT_X, TABLE_SPLIT_Y)),
    "right_play": _norm((TABLE_SPLIT_X, _T[1], _T[2], TABLE_SPLIT_Y)),
    "my_play": _norm((_T[0], TABLE_SPLIT_Y, _T[2], _T[3])),
    "my_hand": _norm(ZONES["hand"]),
}
ROI_PRESETS: Dict[str, Dict[str, List[float]]] = {"wechat_hlddz": dict(FIXED_ROIS)}

ROI_COLORS_BGR = {
    "bottom_cards": (0, 215, 255),
    "left_play": (255, 165, 50),
    "right_play": (200, 120, 255),
    "my_play": (80, 220, 100),
    "my_hand": (60, 200, 255),
}
SEAT_ZONE = {"left": "left_play", "right": "right_play", "me": "my_play"}


class AutoMonitor:
    """Background capture -> table reader -> game tracker -> DouZero advice."""

    def __init__(self, engine_getter):
        self.engine_getter = engine_getter
        self.reader = TableReader()
        self.tracker = GameTracker()
        self.preset = "wechat_hlddz"
        self.rois = dict(FIXED_ROIS)

        self.hwnd: Optional[int] = None
        self.window_title = ""
        self.running = False
        self.interval = 0.10
        self.sort_by = "wp"

        self.lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._capturer: Optional[WindowCapturer] = None

        self.latest_jpeg: Optional[bytes] = None
        self._jpeg_ts = 0.0
        self.last_frame_ts = 0.0
        self.last_error = ""
        self.last_snap: Optional[Snapshot] = None
        self.last_ai: Dict[str, Any] = self._empty_ai()
        self._ai_version = -1
        self._last_frame_small: Optional[np.ndarray] = None
        self._rec_idx = 0
        self._rec_files: List[Path] = []
        # 叫地主 / 加倍建议 (computed in a background thread, ~0.3 s)
        self.bid: Optional[Dict[str, Any]] = None
        self._bid_key: Optional[tuple] = None
        self._bid_advisor: Optional[BidAdvisor] = None
        # 自动打 (off until switched on from the page or the overlay)
        self.buttons_reader = ButtonReader()
        self.screen_buttons = ScreenButtonReader()
        self.auto = AutoPlayer()
        self.last_buttons: Dict[str, Any] = {}
        self.click_method = os.environ.get("HLDDZ_CLICK", "post")

    # ------------------------------------------------------------ control
    @staticmethod
    def _empty_ai() -> Dict[str, Any]:
        return {"recommendations": [], "overall_wp": None, "num_legal_actions": 0}

    def reset_game(self, my_pos: Optional[str] = None):
        with self.lock:
            self.tracker.reset()
            self.tracker.logs = []
            if my_pos in POSITIONS:
                self.tracker.set_my_pos(my_pos)
            self.last_ai = self._empty_ai()
            self._ai_version = -1
            self.bid = None
            self._bid_key = None

    def set_my_pos(self, my_pos: str):
        if my_pos not in POSITIONS:
            return
        with self.lock:
            t = self.tracker
            if t.seat_pos and t.phase in ("playing", "over") and not t.joined_midgame:
                if t.my_pos != my_pos:
                    t.log(f"ℹ️ 已从牌面自动认出你是【{POS_LABEL[t.my_pos]}】（地主 20 张），不用手动指定")
                return
            if t.phase == "playing" and t.joined_midgame:
                t.reset()
                t.phase = "idle"
            t.set_my_pos(my_pos)

    def set_rois(self, rois: Dict[str, List[float]], preset: str = "custom"):
        # zones are located automatically now; keep the call for API compatibility
        with self.lock:
            self.preset = "wechat_hlddz"
            self.rois = dict(FIXED_ROIS)

    def apply_preset(self, preset_name: str):
        self.set_rois({}, preset_name)

    def _resolve_hwnd(self, hwnd: Optional[int]) -> Optional[int]:
        if hwnd:
            return int(hwnd)
        return find_game_window()

    def start(self, hwnd: int, title: str = "", sort_by: str = "wp"):
        target = self._resolve_hwnd(hwnd)
        with self.lock:
            self.sort_by = sort_by
            self.last_error = ""
            if target is None:
                self.last_error = "没找到欢乐斗地主窗口：先在微信里打开游戏"
                return
            if target != self.hwnd:
                self.hwnd = target
                self._capturer = WindowCapturer(target)
            self.window_title = title or self.window_title or f"Window #{target}"
            if self.running:
                return
            self.running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self):
        with self.lock:
            self.running = False
            if self.auto.enabled:
                self.auto.set_enabled(False)

    def set_auto(self, enabled: Optional[bool] = None, auto_next: Optional[bool] = None,
                 method: Optional[str] = None):
        with self.lock:
            if method in ("post", "send"):
                self.click_method = method
            if auto_next is not None:
                self.auto.auto_next = bool(auto_next)
            if enabled is not None and bool(enabled) != self.auto.enabled:
                self.auto.set_enabled(bool(enabled))

    def scan_once(self, hwnd: Optional[int] = None) -> Dict[str, Any]:
        target = self._resolve_hwnd(hwnd if hwnd is not None else self.hwnd)
        if target is None:
            return {"error": "请先选择游戏窗口"}
        if target != self.hwnd or self._capturer is None:
            self.hwnd = target
            self._capturer = WindowCapturer(target)
        self._process_one_frame()
        return self.get_state()

    def _loop(self):
        while True:
            with self.lock:
                if not self.running:
                    break
            t0 = time.time()
            try:
                self._process_one_frame()
            except Exception as e:  # keep monitoring whatever happens
                import traceback
                traceback.print_exc()
                with self.lock:
                    self.last_error = f"识别异常: {e}"
            time.sleep(max(0.02, self.interval - (time.time() - t0)))

    # ------------------------------------------------------------ frames
    def _process_one_frame(self):
        cap = self._capturer
        if cap is None:
            return
        frame = cap.grab()
        if frame is None:
            with self.lock:
                self.last_error = cap.last_error or "截图失败"
            return
        self._maybe_record(frame)
        snap = self.reader.read(frame)
        buttons = {}
        if self.auto.enabled:
            buttons = self.buttons_reader.read(frame) or self.screen_buttons.read(frame)
        with self.lock:
            self.last_error = ""
            self.last_frame_ts = time.time()
            self.last_snap = snap
            n_logs = len(self.tracker.logs)
            self.tracker.update(snap)
            new_logs = self.tracker.logs[n_logs:] if len(self.tracker.logs) >= n_logs else []
            if self.tracker.version != self._ai_version:
                self._recompute_ai_locked()
            self._update_bid_locked()
            self.last_buttons = buttons
            if self.auto.enabled:
                n_auto = len(self.auto.log)
                self._autoplay_locked(snap, buttons)
                warn = [m for m in self.auto.log[n_auto:] if "⚠" in m]
                if warn and BLACKBOX_DIR is not None:      # keep the screen of every auto-play problem
                    try:
                        d = BLACKBOX_DIR.parent / "stuck"
                        d.mkdir(parents=True, exist_ok=True)
                        cv2.imencode(".jpg", frame)[1].tofile(str(d / time.strftime("%H%M%S_warn.jpg")))
                    except Exception:
                        pass
        if new_logs:
            self._save_debug_shot(frame, new_logs[-1])
        now = time.time()
        if now - self._jpeg_ts > 0.4:
            self._jpeg_ts = now
            jpg = self._annotate(frame, snap)
            with self.lock:
                self.latest_jpeg = jpg

    def _annotate(self, frame: np.ndarray, snap: Snapshot) -> Optional[bytes]:
        H, W = frame.shape[:2]
        scale = 960.0 / W if W > 960 else 1.0
        img = cv2.resize(frame, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else frame.copy()
        h, w = img.shape[:2]
        for zone, (x1, y1, x2, y2) in self.rois.items():
            color = ROI_COLORS_BGR.get(zone, (255, 255, 255))
            cv2.rectangle(img, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), color, 1)
        cards = list(snap.hand_cards) + list(snap.bottom_cards)
        for cs in snap.play_cards.values():
            cards += list(cs)
        for c in cards:
            p1 = (int(c.x1 * scale), int(c.y1 * scale))
            p2 = (int(c.x2 * scale), int(c.y2 * scale))
            cv2.rectangle(img, p1, p2, (0, 255, 128), 1)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else None

    def _maybe_record(self, frame: np.ndarray):
        target = Path(RECORD_DIR) if RECORD_DIR else BLACKBOX_DIR
        if target is None:
            return
        small = cv2.cvtColor(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._last_frame_small is not None and float(np.mean(cv2.absdiff(small, self._last_frame_small))) < 0.6:
            return
        self._last_frame_small = small
        try:
            target.mkdir(parents=True, exist_ok=True)
            if self._rec_idx == 0:
                names = sorted((p for p in target.glob("*.jpg") if p.stem.isdigit()), key=lambda p: int(p.stem))
                self._rec_idx = int(names[-1].stem) + 1 if names else 1
                self._rec_files = names
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                return
            # _dev recordings keep their 5-digit names; the rolling record uses 6 digits
            path = target / (f"{self._rec_idx:05d}.jpg" if RECORD_DIR else f"{self._rec_idx:06d}.jpg")
            buf.tofile(str(path))
            with open(target / "frames.txt", "a", encoding="utf-8") as fh:
                fh.write(f"{path.stem} {time.time():.3f}\n")
            self._rec_idx += 1
            if not RECORD_DIR:
                self._rec_files.append(path)
                while len(self._rec_files) > BLACKBOX_KEEP:
                    self._rec_files.pop(0).unlink(missing_ok=True)
        except OSError:
            pass

    def _save_debug_shot(self, frame: np.ndarray, tag: str):
        try:
            DEBUG_SHOTS_DIR.mkdir(parents=True, exist_ok=True)
            existing = sorted(DEBUG_SHOTS_DIR.glob("*.jpg"))
            for old in existing[:-59]:
                old.unlink(missing_ok=True)
            safe = re.sub(r"[^0-9A-Za-z_\-一-龥]", "_", tag)[:40]
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                buf.tofile(str(DEBUG_SHOTS_DIR / f"{time.strftime('%H%M%S')}_{safe}.jpg"))
        except Exception:
            pass

    # ------------------------------------------------------------ advice
    def _recompute_ai_locked(self):
        self._ai_version = self.tracker.version
        t = self.tracker
        engine = self.engine_getter()
        payload = t.payload()
        if engine is None or payload is None or t.next_actor != "me" or not payload["hand_cards"]:
            self.last_ai = self._empty_ai()
            return
        try:
            self.last_ai = engine.evaluate_actions(payload, sort_by=self.sort_by, top_k=6)
        except Exception as e:
            self.last_ai = self._empty_ai()
            self.last_error = f"AI 计算异常: {e}"

    # ------------------------------------------------------------ 自动打
    def _autoplay_locked(self, snap: Snapshot, buttons: Dict[str, Any]):
        t = self.tracker
        ctx = {
            "now": time.time(),
            "frame_size": snap.size,
            "buttons": buttons,
            "hand_cards": list(snap.hand_cards),
            "hand_ok": bool(snap.hand_cards) and hand_well_formed(snap),
            "phase": t.phase,
            "next_actor": t.next_actor,
            "pending": t.pending,
            "tracker_hand": list(t.hand),
            "turn_no": len(t.records),
            "recs": (self.last_ai or {}).get("recommendations") or [],
            "bid": self.bid,
            "foreground": self._game_in_front(),
        }
        plan = self.auto.plan(ctx)
        if not plan or self.hwnd is None:
            return
        self.auto.busy = True
        clicker = Clicker(self.hwnd, self.click_method)
        threading.Thread(target=self._run_clicks, args=(clicker, plan, snap.size), daemon=True).start()

    def _is_game(self, h) -> bool:
        import ctypes
        u = ctypes.windll.user32
        return bool(h) and (h == self.hwnd or u.GetAncestor(h, 2) == self.hwnd)   # GA_ROOT

    def _game_in_front(self) -> bool:
        try:
            import ctypes
            return self._is_game(ctypes.windll.user32.GetForegroundWindow())
        except Exception:
            return True

    def _run_clicks(self, clicker: Clicker, plan, frame_size):
        import ctypes
        points, _note, cooldown = plan
        u = ctypes.windll.user32
        prev = u.GetForegroundWindow()
        game_was_front = self._is_game(prev)
        try:
            for i, (x, y) in enumerate(points):
                clicker.click(x, y, frame_size)
                if i + 1 < len(points):
                    time.sleep(0.16)
        except Exception as e:
            with self.lock:
                self.last_error = f"点击失败: {e}"
        finally:
            if prev and not game_was_front and clicker.method == "post":
                # the windowed game can pull itself to the front on a click: hand the focus back
                for _ in range(5):
                    time.sleep(0.1)
                    if self._is_game(u.GetForegroundWindow()):
                        ok = give_focus_back(prev)
                        with self.lock:
                            self.auto.focus_back += 1
                            if self.auto.focus_back == 1 or not ok:
                                self.auto._note("↩ 游戏被点后自己跳到了前台，" + ("已切回你原来的窗口" if ok else "没能切回"))
                        break
            self.auto.cooldown_until = time.time() + cooldown
            self.auto.busy = False

    # ------------------------------------------------------------ 叫地主 / 加倍
    def _bid_key_locked(self) -> Optional[tuple]:
        t = self.tracker
        if t.phase == "bidding" and len(t.hand) == 17:
            return ("bid", tuple(sorted(t.hand)))
        if t.phase == "playing" and not t.records and not t.joined_midgame and t.my_pos and t.initial_hand:
            # landlord decided, nobody has played yet: the 加倍 decision
            return ("double", t.my_pos, tuple(t.initial_hand), tuple(sorted(t.init_three)))
        return None

    def _update_bid_locked(self):
        key = self._bid_key_locked()
        if key == self._bid_key:
            return
        self._bid_key = key
        engine = self.engine_getter()
        if key is None or engine is None or "douzero_WP" not in getattr(engine, "models", {}):
            self.bid = None
            return
        if self._bid_advisor is None or self._bid_advisor.engine is not engine:
            self._bid_advisor = BidAdvisor(engine)
        hand = list(key[1] if key[0] == "bid" else key[2])
        self.bid = {"stage": key[0], "status": "computing", "summary": hand_summary(hand)}
        threading.Thread(target=self._compute_bid, args=(key,), daemon=True).start()

    def _compute_bid(self, key: tuple):
        try:
            adv = self._bid_advisor
            if key[0] == "bid":
                res = adv.bid_advice(list(key[1]))
            else:
                res = adv.double_advice(key[1], list(key[2]), list(key[3]))
            res["status"] = "ready"
        except Exception as e:  # never let the advice break the monitor
            res = {"stage": key[0], "status": "error", "error": str(e)}
        with self.lock:
            if self._bid_key == key:
                self.bid = res

    # ------------------------------------------------------------ state
    def _detected_zones(self) -> Dict[str, Any]:
        s = self.last_snap
        if s is None:
            return {}
        out = {
            "my_hand": {"status": "cards" if s.hand else "empty", "cards": list(s.hand)},
            "bottom_cards": {"status": "cards" if s.bottom else "empty", "cards": list(s.bottom)},
        }
        for seat, zone in SEAT_ZONE.items():
            cards = list(s.plays.get(seat, []))
            status = "cards" if cards else ("pass" if s.passes.get(seat) else "empty")
            out[zone] = {"status": status, "cards": cards}
        return out

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            game = self.tracker.state()
            game["active"] = self.tracker.phase in ("bidding", "playing")
            game["detected_zones"] = self._detected_zones()
            s = self.last_snap
            game["seen"] = {
                "counts": dict(s.counts) if s else {},
                "counter": {str(k): v for k, v in (s.counter or {}).items()} if s else {},
                "clock": s.clock if s else None,
                "ms": round(s.timings.get("total", 0.0), 1) if s else None,
            }
            return {
                "running": self.running,
                "hwnd": self.hwnd,
                "window_title": self.window_title,
                "preset": self.preset,
                "rois": self.rois,
                "ocr_ready": self.reader.ready,
                "last_frame_ts": self.last_frame_ts,
                "last_error": self.last_error,
                "game": game,
                "ai": self.last_ai,
                "bid": self.bid,
                "auto": dict(self.auto.state(), method=self.click_method,
                             buttons=sorted(self.last_buttons)),
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self.lock:
            return self.latest_jpeg
