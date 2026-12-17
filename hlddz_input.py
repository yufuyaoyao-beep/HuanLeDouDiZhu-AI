"""Clicks into the game window.

"post": WM_LBUTTONDOWN / WM_LBUTTONUP posted to the window. The mouse pointer does not move
         and the window may be covered; works for many Chromium windows.
"send":  the real pointer (SetCursorPos + SendInput), put back where it was afterwards. Needs
         the game visible at that spot.
Coordinates are frame pixels (the captured client area) and are scaled to the client size.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from typing import Tuple

user32 = ctypes.windll.user32

WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
MK_LBUTTON = 0x0001
MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004

user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.IsWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.SwitchToThisWindow.argtypes = [wintypes.HWND, wintypes.BOOL]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]


def _lparam(x: int, y: int) -> int:
    return ((y & 0xFFFF) << 16) | (x & 0xFFFF)


def give_focus_back(prev: int) -> bool:
    """Make `prev` the foreground window again. Posted clicks do not activate a window by
    themselves, but WeChat's windowed game can bring itself to the front when it gets one;
    the user should keep working in whatever they had in front."""
    if not prev or not user32.IsWindow(prev):
        return False
    msg = wintypes.MSG()
    user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)       # this thread needs a message queue
    fg = user32.GetForegroundWindow()
    fg_tid = user32.GetWindowThreadProcessId(fg, None)
    me = ctypes.windll.kernel32.GetCurrentThreadId()
    attached = bool(fg_tid) and fg_tid != me and bool(user32.AttachThreadInput(me, fg_tid, True))
    try:
        user32.BringWindowToTop(prev)
        user32.SetForegroundWindow(prev)
    finally:
        if attached:
            user32.AttachThreadInput(me, fg_tid, False)
    if user32.GetForegroundWindow() != prev:
        user32.SwitchToThisWindow(prev, True)
    return user32.GetForegroundWindow() == prev


class Clicker:
    def __init__(self, hwnd: int, method: str = "post"):
        self.hwnd = hwnd
        self.method = method

    def client_size(self) -> Tuple[int, int]:
        r = wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(r))
        return r.right, r.bottom

    def to_client(self, x: float, y: float, frame_size: Tuple[int, int]) -> Tuple[int, int]:
        cw, ch = self.client_size()
        fw, fh = frame_size
        if fw and fh and cw and ch:
            x, y = x * cw / fw, y * ch / fh
        return int(round(x)), int(round(y))

    def click(self, x: float, y: float, frame_size: Tuple[int, int]):
        cx, cy = self.to_client(x, y, frame_size)
        if self.method == "send":
            self._send(cx, cy)
        else:
            self._post(cx, cy)

    def _post(self, cx: int, cy: int):
        lp = _lparam(cx, cy)
        user32.PostMessageW(self.hwnd, WM_MOUSEMOVE, 0, lp)
        time.sleep(0.02)
        user32.PostMessageW(self.hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lp)
        time.sleep(0.05)
        user32.PostMessageW(self.hwnd, WM_LBUTTONUP, 0, lp)

    def _send(self, cx: int, cy: int):
        pt = wintypes.POINT(cx, cy)
        user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(pt.x, pt.y)
        time.sleep(0.02)
        user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.05)
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        time.sleep(0.02)
        user32.SetCursorPos(old.x, old.y)
