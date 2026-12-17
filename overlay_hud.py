import argparse
import ctypes
import json
import sys
import tkinter as tk
import urllib.request
from typing import Any, Dict, List, Optional

# DPI aware for crisp rendering on Windows 125%/150% displays
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

TRACKER_RANKS = [30, 20, 17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]
SHORT_LABEL = {
    30: "大", 20: "小", 17: "2", 14: "A", 13: "K", 12: "Q", 11: "J",
    10: "10", 9: "9", 8: "8", 7: "7", 6: "6", 5: "5", 4: "4", 3: "3",
}
POS_LABEL = {"landlord": "地主", "landlord_down": "地主下家", "landlord_up": "地主上家"}
NEXT_POS = {"landlord": "landlord_down", "landlord_down": "landlord_up", "landlord_up": "landlord"}
PREV_POS = {"landlord": "landlord_up", "landlord_down": "landlord", "landlord_up": "landlord_down"}


def full_deck_count() -> Dict[int, int]:
    return {r: (1 if r in (20, 30) else 4) for r in TRACKER_RANKS}


def wp_color(wp: float) -> str:
    if wp >= 65:
        return "#4ade80"
    if wp >= 45:
        return "#f6c945"
    return "#f87171"


class DouZeroOverlayHUD:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.collapsed = False
        self.sort_by = "wp"
        self.alpha = 0.92
        self._drag_x = 0
        self._drag_y = 0
        self._positioned = False
        try:
            self._prev_fg = ctypes.windll.user32.GetForegroundWindow()
        except Exception:
            self._prev_fg = 0

        self.root = tk.Tk()
        self.root.title("DouZero 斗地主浮窗")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", self.alpha)
        self.root.configure(bg="#0b1d15")

        # Outer gold-accent border frame
        self.border = tk.Frame(self.root, bg="#d9a426", padx=2, pady=2)
        self.border.pack(fill="both", expand=True)

        self.main = tk.Frame(self.border, bg="#0d1f17", padx=10, pady=8)
        self.main.pack(fill="both", expand=True)

        self._build_ui()
        self._place_initial_position()
        self._exclude_from_capture()
        self._never_take_focus()
        self._schedule_poll()

    def _never_take_focus(self):
        """The HUD must not take the keyboard focus from whatever the user is doing (a meeting,
        typing ...): WS_EX_NOACTIVATE keeps clicks on its buttons from activating it, and if
        it grabbed the focus while being created, the focus goes straight back."""
        try:
            u = ctypes.windll.user32
            self.root.update_idletasks()
            hwnd = u.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            u.SetWindowLongW(hwnd, -20, u.GetWindowLongW(hwnd, -20) | 0x08000000)   # GWL_EXSTYLE, WS_EX_NOACTIVATE

            def hand_back():
                try:
                    from hlddz_input import give_focus_back
                    if self._prev_fg and u.GetForegroundWindow() == hwnd:
                        give_focus_back(self._prev_fg)
                except Exception:
                    pass
            self.root.after(300, hand_back)
            self.root.after(1500, hand_back)
        except Exception:
            pass

    def _exclude_from_capture(self):
        """Windows 10/11: make overlay invisible to screen-capture (mss) so it NEVER blocks card recognition!"""
        try:
            self.root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

    def _bind_drag(self, widget):
        widget.bind("<ButtonPress-1>", self._on_drag_start)
        widget.bind("<B1-Motion>", self._on_drag_move)

    def _on_drag_start(self, event):
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _on_drag_move(self, event):
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def _build_ui(self):
        # === Header Bar ===
        hdr = tk.Frame(self.main, bg="#0d1f17")
        hdr.pack(fill="x", pady=(0, 6))
        self._bind_drag(hdr)

        self.dot_lbl = tk.Label(hdr, text="●", fg="#22c55e", bg="#0d1f17", font=("Microsoft YaHei", 10, "bold"))
        self.dot_lbl.pack(side="left")
        self._bind_drag(self.dot_lbl)

        self.title_lbl = tk.Label(
            hdr, text=" DouZero 实时参谋", fg="#f6c945", bg="#0d1f17", font=("Microsoft YaHei", 10, "bold")
        )
        self.title_lbl.pack(side="left")
        self._bind_drag(self.title_lbl)

        btn_style = dict(
            bg="#173326", fg="#e2e8f0", activebackground="#244c39", activeforeground="#fff",
            bd=0, padx=6, pady=1, cursor="hand2", font=("Microsoft YaHei", 8, "bold")
        )
        tk.Button(hdr, text="✕", command=self._on_close, bg="#7f1d1d", fg="#fff",
                  activebackground="#991b1b", bd=0, padx=6, pady=1, cursor="hand2",
                  font=("Microsoft YaHei", 8, "bold")).pack(side="right", padx=(3, 0))
        self.btn_collapse = tk.Button(hdr, text="—", command=self._toggle_collapse, **btn_style)
        self.btn_collapse.pack(side="right", padx=2)
        tk.Button(hdr, text="重置", command=self._reset_game, **btn_style).pack(side="right", padx=2)
        self.btn_sort = tk.Button(hdr, text="胜率", command=self._toggle_sort, **btn_style)
        self.btn_sort.pack(side="right", padx=2)
        self.auto_on = False
        self.auto_next = False
        self.btn_next = tk.Button(hdr, text="连打", command=self._toggle_next, **btn_style)
        self.btn_next.pack(side="right", padx=2)
        self.btn_auto = tk.Button(hdr, text="🤖 自动", command=self._toggle_auto, **btn_style)
        self.btn_auto.pack(side="right", padx=2)

        # === Compact Top-1 Banner (always visible, even when collapsed) ===
        self.top1_frame = tk.Frame(self.main, bg="#163527", padx=10, pady=7, highlightbackground="#f6c945", highlightthickness=1)
        self.top1_frame.pack(fill="x")
        self._bind_drag(self.top1_frame)

        self.turn_lbl = tk.Label(
            self.top1_frame, text="⏳ 等待识别牌局...", fg="#9eb8ab", bg="#163527",
            font=("Microsoft YaHei", 9, "bold"), anchor="w"
        )
        self.turn_lbl.pack(fill="x")
        self._bind_drag(self.turn_lbl)

        self.best_move_lbl = tk.Label(
            self.top1_frame, text="开启监控后自动推荐出牌", fg="#f6c945", bg="#163527",
            font=("Microsoft YaHei", 15, "bold"), anchor="w"
        )
        self.best_move_lbl.pack(fill="x", pady=(2, 0))
        self._bind_drag(self.best_move_lbl)

        self.best_wp_lbl = tk.Label(
            self.top1_frame, text="", fg="#4ade80", bg="#163527",
            font=("Microsoft YaHei", 9, "bold"), anchor="w", justify="left"
        )
        self.best_wp_lbl.pack(fill="x")
        self._bind_drag(self.best_wp_lbl)

        # 自动打 status line (shown only while auto-play is on)
        self.auto_lbl = tk.Label(
            self.main, text="", fg="#fde68a", bg="#3b2a0b", padx=8, pady=3,
            font=("Microsoft YaHei", 9, "bold"), anchor="w", justify="left", wraplength=360
        )
        self._bind_drag(self.auto_lbl)

        # === Collapsible Body ===
        self.body = tk.Frame(self.main, bg="#0d1f17")
        self.body.pack(fill="x", pady=(6, 0))

        # Alt recommendations (#2 and #3)
        self.alt_labels: List[tk.Label] = []
        for _ in range(2):
            lbl = tk.Label(
                self.body, text="", fg="#d1fae5", bg="#12291f",
                font=("Microsoft YaHei", 9), anchor="w", padx=8, pady=4
            )
            lbl.pack(fill="x", pady=(0, 3))
            self._bind_drag(lbl)
            self.alt_labels.append(lbl)

        # Counts + Identity Quick Fix Row
        info_row = tk.Frame(self.body, bg="#0d1f17")
        info_row.pack(fill="x", pady=(3, 4))
        self.counts_lbl = tk.Label(
            info_row, text="上家:17  我:0  下家:17", fg="#cbd5e1", bg="#0d1f17",
            font=("Microsoft YaHei", 9, "bold")
        )
        self.counts_lbl.pack(side="left")
        self._bind_drag(self.counts_lbl)

        for pos, txt in [("landlord_up", "上家"), ("landlord_down", "下家"), ("landlord", "地主")]:
            tk.Button(
                info_row, text=txt, command=lambda p=pos: self._set_pos(p),
                bg="#173326", fg="#fde68a", activebackground="#244c39", bd=0,
                padx=5, pady=1, cursor="hand2", font=("Microsoft YaHei", 8)
            ).pack(side="right", padx=1)

        # Mini Card Tracker (15 ranks)
        trk_wrap = tk.Frame(self.body, bg="#08150f", padx=4, pady=4)
        trk_wrap.pack(fill="x")
        self.trk_cells: Dict[int, tuple] = {}
        for col_idx, r in enumerate(TRACKER_RANKS):
            cell = tk.Frame(trk_wrap, bg="#08150f")
            cell.grid(row=0, column=col_idx, padx=1)
            lr = tk.Label(cell, text=SHORT_LABEL[r], fg="#94a3b8", bg="#08150f", font=("Microsoft YaHei", 8, "bold"), width=2)
            lr.pack()
            ln = tk.Label(cell, text="4" if r < 20 else "1", fg="#fff", bg="#08150f", font=("Microsoft YaHei", 9, "bold"), width=2)
            ln.pack()
            self.trk_cells[r] = (cell, lr, ln)

        # Latest Hand Preview
        self.hand_lbl = tk.Label(
            self.body, text="手牌：待识别", fg="#9eb8ab", bg="#0d1f17",
            font=("Microsoft YaHei", 8), anchor="w", wraplength=340, justify="left"
        )
        self.hand_lbl.pack(fill="x", pady=(4, 0))
        self._bind_drag(self.hand_lbl)

    def _place_initial_position(self):
        self.root.update_idletasks()
        win_w = max(365, self.root.winfo_reqwidth())
        scr_w = self.root.winfo_screenwidth()
        x = scr_w - win_w - 18
        y = 70
        # Try docking next to the monitored game window
        data = self._http_get("/api/vision/windows")
        if data and isinstance(data.get("windows"), list):
            target = next((w for w in data["windows"] if "欢乐斗地主" in w.get("title", "")), None)
            if target and target.get("rect"):
                gx, gy, gw, _ = target["rect"]
                right_x = gx + gw + 10
                if right_x + win_w <= scr_w - 6:
                    x = right_x
                    y = max(16, gy)
                else:
                    x = max(12, scr_w - win_w - 14)
                    y = max(16, gy)
        self.root.geometry(f"+{x}+{y}")
        self._positioned = True

    def _toggle_collapse(self):
        self.collapsed = not self.collapsed
        if self.collapsed:
            self.body.pack_forget()
            self.btn_collapse.configure(text="▢")
        else:
            self.body.pack(fill="x", pady=(6, 0))
            self.btn_collapse.configure(text="—")

    def _toggle_sort(self):
        self.sort_by = "adp" if self.sort_by == "wp" else "wp"
        self.btn_sort.configure(text="期望分" if self.sort_by == "adp" else "胜率")
        self._http_post("/api/vision/set_pos", {"sort_by": self.sort_by})

    def _reset_game(self):
        self._http_post("/api/vision/reset", {})

    def _toggle_auto(self):
        self._http_post("/api/vision/auto", {"enabled": not self.auto_on})
        self._refresh()

    def _toggle_next(self):
        self._http_post("/api/vision/auto", {"auto_next": not self.auto_next})
        self._refresh()

    def _show_auto(self, auto: Dict[str, Any]):
        self.auto_on = bool(auto.get("enabled"))
        self.auto_next = bool(auto.get("auto_next"))
        if self.auto_next:
            self.btn_next.configure(text="连打中", bg="#b45309", activebackground="#d97706")
        else:
            self.btn_next.configure(text="连打", bg="#173326", activebackground="#244c39")
        if self.auto_on:
            self.btn_auto.configure(text="🤖 自动中", bg="#b45309", activebackground="#d97706")
            log = auto.get("log") or []
            last = log[-1][9:].replace("🤖 ", "", 1) if log else ""
            self.auto_lbl.configure(text=f"🤖 {auto.get('status', '')}" + (f"   上一步：{last}" if last else ""))
            if not self.auto_lbl.winfo_manager():
                self.auto_lbl.pack(fill="x", after=self.top1_frame)
        else:
            self.btn_auto.configure(text="🤖 自动", bg="#173326", activebackground="#244c39")
            if self.auto_lbl.winfo_manager():
                self.auto_lbl.pack_forget()

    def _set_pos(self, pos: str):
        self._http_post("/api/vision/set_pos", {"my_pos": pos})

    def _on_close(self):
        self.root.destroy()

    def _http_get(self, path: str) -> Optional[Dict[str, Any]]:
        try:
            with urllib.request.urlopen(self.base_url + path, timeout=1.2) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            return None

    def _http_post(self, path: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.base_url + path, data=body, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=1.5) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            return None

    def _schedule_poll(self):
        self._refresh()
        self.root.after(450, self._schedule_poll)

    @staticmethod
    def _bid_text(bid: Dict[str, Any]):
        """(title, detail, colour) for the 叫地主 / 加倍 advice; title is '' when there is none."""
        if not bid:
            return "", "", "#94a3b8"
        summary = (bid.get("summary") or {}).get("text", "")
        what = "叫地主" if bid.get("stage") == "bid" else "加倍"
        status = bid.get("status")
        if status == "computing":
            return f"⏳ {what}评估中...", summary, "#cbd5e1"
        if status != "ready":
            return "", "", "#94a3b8"
        if bid.get("stage") == "bid":
            color = "#4ade80" if bid.get("bid") else "#94a3b8"
            detail = f"牌力{bid['level']} · 地主胜率 {bid['landlord_wp']:.0f}% / 农民 {bid['farmer_wp']:.0f}%"
            return f"🎯 {bid['advice']}", f"{detail}\n{summary}", color
        color = "#4ade80" if bid.get("wp", 0) >= 60 else "#94a3b8"
        return f"🎯 {bid['advice']}", f"开局胜率约 {bid['wp']:.0f}% · {summary}", color

    def _refresh(self):
        st = self._http_get("/api/vision/state")
        if not st:
            self.dot_lbl.configure(fg="#ef4444")
            self.turn_lbl.configure(text="⚠️ 无法连接 DouZero 本地服务")
            return

        running = bool(st.get("running"))
        self.dot_lbl.configure(fg="#22c55e" if running else "#64748b")
        self._show_auto(st.get("auto") or {})

        g = st.get("game") or {}
        ai = st.get("ai") or {}
        recs = ai.get("recommendations") or []
        active = bool(g.get("active"))
        my_pos = g.get("my_pos", "landlord")
        acting_pos = g.get("acting_pos", "landlord")
        left_pos = PREV_POS.get(my_pos, "landlord_up")
        right_pos = NEXT_POS.get(my_pos, "landlord_down")
        num_left = g.get("num_left") or {"landlord": 20, "landlord_down": 17, "landlord_up": 17}
        my_hand = g.get("my_hand") or []
        phase = g.get("phase")
        bid = st.get("bid") or {}
        bid_title, bid_detail, bid_color = self._bid_text(bid)
        is_my_turn = active and phase != "bidding" and acting_pos == my_pos

        # Update top-1 card highlight
        bg_top = "#183d2b" if is_my_turn else "#12291f"
        self.top1_frame.configure(bg=bg_top, highlightbackground="#22c55e" if is_my_turn else "#d9a426")
        self.turn_lbl.configure(bg=bg_top)
        self.best_move_lbl.configure(bg=bg_top)
        self.best_wp_lbl.configure(bg=bg_top)

        if st.get("last_error"):
            self.turn_lbl.configure(text=f"⚠️ {st['last_error']}", fg="#fca5a5")
        elif not active:
            self.turn_lbl.configure(
                text="🟢 实时监控中 · 等待发牌自动开局..." if running else "⏸ 监控已暂停（点网页开始监控）",
                fg="#9eb8ab",
            )
            self.best_move_lbl.configure(text="等待识别手牌...", fg="#f6c945")
            self.best_wp_lbl.configure(text="")
        elif phase == "bidding":
            self.turn_lbl.configure(text="🎯 叫地主阶段", fg="#f6c945")
            self.best_move_lbl.configure(text=bid_title or "⏳ 评估牌力中...", fg=bid_color)
            self.best_wp_lbl.configure(text=bid_detail, fg="#cbd5e1")
        else:
            pos_txt = ("我:" + POS_LABEL.get(my_pos, "")) if g.get("pos_confirmed") else "我:农民(待定地主)"
            if bid.get("stage") == "double" and bid_title:
                pos_txt += " · " + bid_title
            if is_my_turn:
                self.turn_lbl.configure(text=f"👉 轮到你出牌！  [{pos_txt}]", fg="#4ade80")
                if recs:
                    r0 = recs[0]
                    sign = "+" if r0["adp"] >= 0 else ""
                    self.best_move_lbl.configure(text=f"🥇 {r0['display']}", fg="#f6c945")
                    self.best_wp_lbl.configure(
                        text=f"胜率 {r0['wp']:.1f}%   期望分 {sign}{r0['adp']:.2f}   (共 {ai.get('num_legal_actions', 0)} 种出法)",
                        fg=wp_color(r0["wp"]),
                    )
                else:
                    self.best_move_lbl.configure(text="⏳ 计算最优出牌中...", fg="#cbd5e1")
                    self.best_wp_lbl.configure(text="")
            else:
                self.turn_lbl.configure(text=f"⏳ 等待【{POS_LABEL.get(acting_pos, '')}】出牌...  [{pos_txt}]", fg="#9eb8ab")
                # Show latest played move on table instead of jumping predictions
                last_pid = g.get("last_pid", "")
                last_mv = (g.get("last_move_dict") or {}).get(last_pid) or []
                if last_mv:
                    mv_txt = " ".join(SHORT_LABEL.get(c, str(c)) for c in sorted(last_mv))
                    self.best_move_lbl.configure(text=f"台面：{mv_txt}", fg="#cbd5e1")
                    self.best_wp_lbl.configure(text=f"由【{POS_LABEL.get(last_pid, '')}】打出 · 轮到你时自动推荐", fg="#94a3b8")
                elif bid.get("stage") == "double" and bid_title:
                    self.best_move_lbl.configure(text=bid_title, fg=bid_color)
                    self.best_wp_lbl.configure(text=bid_detail, fg="#cbd5e1")
                else:
                    self.best_move_lbl.configure(text="等待对手出牌...", fg="#94a3b8")
                    self.best_wp_lbl.configure(text="轮到你出牌时自动亮绿并给出推荐", fg="#64748b")

        # Alt #2 & #3 (only show when it's my turn so it never flickers!)
        medals = ["🥈", "🥉"]
        for idx, lbl in enumerate(self.alt_labels):
            if is_my_turn and len(recs) > idx + 1:
                r = recs[idx + 1]
                sign = "+" if r["adp"] >= 0 else ""
                lbl.configure(
                    text=f"{medals[idx]} {r['display']}   ·   {r['wp']:.1f}% ({sign}{r['adp']:.2f}分)",
                    fg=wp_color(r["wp"]),
                )
            else:
                lbl.configure(text=f"{medals[idx]} -", fg="#475569")

        # Counts
        bomb_num = g.get("bomb_num", 0)
        self.counts_lbl.configure(
            text=f"上家:{num_left.get(left_pos, 17)}  我:{len(my_hand)}  下家:{num_left.get(right_pos, 17)}  💣{bomb_num}"
        )

        # Mini outside card tracker
        pool = full_deck_count()
        for c in my_hand:
            if pool.get(c, 0) > 0:
                pool[c] -= 1
        played = g.get("played_cards") or {}
        for p in ("landlord", "landlord_down", "landlord_up"):
            for c in played.get(p, []):
                if pool.get(c, 0) > 0:
                    pool[c] -= 1
        for r in TRACKER_RANKS:
            n = pool.get(r, 0)
            cell, lr, ln = self.trk_cells[r]
            if n == 0:
                bg = "#08150f"
                fg_r, fg_n = "#334155", "#334155"
            elif n == 4:
                bg = "#3b2f0b"
                fg_r, fg_n = "#fde68a", "#f6c945"
            else:
                bg = "#08150f"
                fg_r, fg_n = "#94a3b8", "#f8fafc"
            cell.configure(bg=bg)
            lr.configure(bg=bg, fg=fg_r)
            ln.configure(text=str(n), bg=bg, fg=fg_n)

        # Hand text
        if my_hand:
            h_txt = " ".join(SHORT_LABEL.get(c, str(c)) for c in sorted(my_hand, reverse=True))
            self.hand_lbl.configure(text=f"手牌({len(my_hand)}): {h_txt}")
        else:
            self.hand_lbl.configure(text="手牌：待识别")

    def run(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    hud = DouZeroOverlayHUD(f"http://127.0.0.1:{args.port}")
    hud.run()


if __name__ == "__main__":
    main()
