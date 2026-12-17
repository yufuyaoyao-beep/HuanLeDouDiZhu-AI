"""Window discovery and capture for Tencent Happy DouDiZhu (腾讯欢乐斗地主).

Uses PrintWindow(PW_RENDERFULLCONTENT) so the game is captured even when it is
covered by other windows (browser, chat, this assistant ...). Falls back to a
plain screen grab (mss) of the window's client area.
"""
import ctypes
import ctypes.wintypes
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import win32gui
    import win32ui
except ImportError:  # pragma: no cover
    win32gui = None
    win32ui = None

try:
    import mss
except ImportError:  # pragma: no cover
    mss = None

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

GAME_TITLE_KEYWORDS = ["欢乐斗地主", "斗地主"]
RECOMMENDED_KEYWORDS = ["欢乐斗地主", "斗地主", "doudizhu", "qq游戏"]
PW_RENDERFULLCONTENT = 0x2
PW_CLIENTONLY = 0x1


def _client_rect_on_screen(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    try:
        cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
        w, h = cr - cl, cb - ct
        sx, sy = win32gui.ClientToScreen(hwnd, (cl, ct))
        return int(sx), int(sy), int(w), int(h)
    except Exception:
        return None


def covered_fraction(hwnd: int) -> float:
    """Share of the window's client area hidden under other visible windows (layered windows
    such as the overlay, cloaked and minimised windows do not count)."""
    rect = _client_rect_on_screen(hwnd)
    if rect is None or rect[2] < 1 or rect[3] < 1:
        return 0.0
    x0, y0, w, h = rect
    gw, gh = 64, 36
    mask = np.zeros((gh, gw), bool)
    u = ctypes.windll.user32
    dwm = ctypes.windll.dwmapi
    r = ctypes.wintypes.RECT()
    other = u.GetWindow(hwnd, 3)                        # GW_HWNDPREV: the windows above it
    while other:
        if u.IsWindowVisible(other) and not u.IsIconic(other):
            ex = u.GetWindowLongW(other, -20) & 0xFFFFFFFF
            cloaked = ctypes.c_int(0)
            dwm.DwmGetWindowAttribute(other, 14, ctypes.byref(cloaked), 4)
            if not cloaked.value and not ex & 0x80000:       # WS_EX_LAYERED
                u.GetWindowRect(other, ctypes.byref(r))
                ax1 = int(np.clip((r.left - x0) / w * gw, 0, gw))
                ax2 = int(np.clip(np.ceil((r.right - x0) / w * gw), 0, gw))
                ay1 = int(np.clip((r.top - y0) / h * gh, 0, gh))
                ay2 = int(np.clip(np.ceil((r.bottom - y0) / h * gh), 0, gh))
                mask[ay1:ay2, ax1:ax2] = True
        other = u.GetWindow(other, 3)
    return float(mask.mean())


def list_windows() -> List[Dict[str, Any]]:
    windows: List[Dict[str, Any]] = []
    if win32gui is not None:
        def _cb(hwnd, _):
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return
            title = win32gui.GetWindowText(hwnd).strip()
            if not title:
                return
            low = title.lower()
            if "douzero" in low or "斗地主 ai 牌桌" in low:
                return
            rect = _client_rect_on_screen(hwnd)
            if rect is None or rect[2] < 240 or rect[3] < 180:
                return
            windows.append({
                "hwnd": int(hwnd),
                "title": title,
                "rect": list(rect),
                "recommended": any(k in low for k in RECOMMENDED_KEYWORDS),
            })

        try:
            win32gui.EnumWindows(_cb, None)
        except Exception:
            pass
    windows.sort(key=lambda x: (not x["recommended"], x["title"]))
    if mss is not None:
        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            windows.append({
                "hwnd": 0,
                "title": f"主显示器全屏 ({mon['width']}x{mon['height']})",
                "rect": [mon["left"], mon["top"], mon["width"], mon["height"]],
                "recommended": False,
            })
    return windows


def find_game_window() -> Optional[int]:
    """Return the hwnd of the Happy DouDiZhu client window (largest match)."""
    best = None
    best_area = 0
    for w in list_windows():
        if w["hwnd"] and any(k in w["title"] for k in GAME_TITLE_KEYWORDS):
            area = w["rect"][2] * w["rect"][3]
            if area > best_area:
                best, best_area = w["hwnd"], area
    return best


class WindowCapturer:
    """Grab a window's client area as a BGR image, even when it is covered."""

    def __init__(self, hwnd: int):
        self.hwnd = int(hwnd)
        self.use_printwindow = self.hwnd != 0 and win32gui is not None and win32ui is not None
        self.last_error = ""

    def is_alive(self) -> bool:
        if self.hwnd == 0:
            return True
        return bool(win32gui and win32gui.IsWindow(self.hwnd) and not win32gui.IsIconic(self.hwnd))

    def grab(self) -> Optional[np.ndarray]:
        if self.hwnd != 0 and not self.is_alive():
            self.last_error = "目标窗口已最小化或关闭"
            return None
        img = None
        self.grabs = getattr(self, "grabs", 0) + 1
        if not self.use_printwindow and self.hwnd and win32gui is not None and self.grabs % 40 == 0:
            self.use_printwindow = True                     # try PrintWindow again now and then
        if self.use_printwindow:
            img = self._grab_printwindow()
            if img is not None:
                self.pw_failures = 0
                self.source = "printwindow"
                return img
            # A single failed PrintWindow (window being resized/restored) is common: only give
            # up on it after many consecutive failures, otherwise covered windows get recorded.
            self.pw_failures = getattr(self, "pw_failures", 0) + 1
            if self.pw_failures >= 50:
                self.use_printwindow = False
        if self.hwnd and win32gui is not None and covered_fraction(self.hwnd) > 0.3:
            # Not drawing (WeChat's renderer can stop after its GPU process restarts) and the
            # screen there shows other windows: a screen grab would read the wrong pixels.
            self.source = "none"
            self.last_error = "游戏窗口被别的窗口挡住，而且现在没在刷新画面：把游戏窗口切到前面一下就好"
            return None
        img = self._grab_screen()
        self.source = "screen"
        return img

    def _grab_printwindow(self) -> Optional[np.ndarray]:
        hwnd = self.hwnd
        try:
            cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
            w, h = cr - cl, cb - ct
            if w < 100 or h < 100:
                return None
            hdc = win32gui.GetWindowDC(hwnd)
            mfc = win32ui.CreateDCFromHandle(hdc)
            sdc = mfc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc, w, h)
            sdc.SelectObject(bmp)
            ok = ctypes.windll.user32.PrintWindow(hwnd, sdc.GetSafeHdc(), PW_RENDERFULLCONTENT | PW_CLIENTONLY)
            arr = None
            if ok:
                arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
            win32gui.DeleteObject(bmp.GetHandle())
            sdc.DeleteDC()
            mfc.DeleteDC()
            win32gui.ReleaseDC(hwnd, hdc)
            if arr is None or float(arr[::8, ::8].std()) < 3.0:
                return None
            return arr
        except Exception as e:
            self.last_error = f"PrintWindow 失败: {e}"
            return None

    def _grab_screen(self) -> Optional[np.ndarray]:
        if mss is None:
            return None
        if self.hwnd == 0:
            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                rect = (mon["left"], mon["top"], mon["width"], mon["height"])
        else:
            rect = _client_rect_on_screen(self.hwnd)
        if rect is None or rect[2] < 100 or rect[3] < 100:
            return None
        left, top, width, height = rect
        try:
            with mss.mss() as sct:
                raw = sct.grab({"left": left, "top": top, "width": width, "height": height})
                return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()
        except Exception as e:
            self.last_error = f"截屏失败: {e}"
            return None
