"""Auto-play: turns the advice into clicks.

Each frame the monitor hands over what it sees (buttons, hand cards with their height, the
tracker's state, the AI's recommendations, the 叫地主 / 加倍 advice). plan() returns at most one
batch of clicks; the monitor runs it in a thread and the next decision waits until the clicks
have had time to show on screen. Every decision is re-made from the screen, so a click that did
not register is simply tried again.

* 叫地主 / 抢地主 / 加倍: follows the bid advice (hlddz_bid); 明牌 is never clicked.
* My turn: selects the cards of the AI's top move, checks on screen that exactly those cards
  are raised, then clicks 出牌. A pass clicks 不出 / 要不起.
* If the tracker is not ready in time or the selection cannot be made, it falls back to the
  game's own 提示 + 出牌 so the turn does not run out.
* Between games, only when auto_next is on: 开始游戏 / 继续游戏, the 星星保护 dialog
  (返还星星 when the dialog says it is free of ads, otherwise 放弃) and the 头衔保护 dialog
  (always 放弃, the user's choice). Anything else that pops
  up (out of beans, offers ...) is left alone: no button of it is known, so nothing is clicked.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

RAISED_Y = 690          # glyph top of a raised hand card is ~672, of a lowered one ~704 (1080 high)
SETTLE = 0.5            # seconds a situation must be on screen before acting
FALLBACK_AFTER = 9.0    # seconds of my turn without a usable recommendation -> 提示
Plan = Tuple[List[Tuple[int, int]], str, float]


class AutoPlayer:
    def __init__(self):
        self.enabled = False
        self.auto_next = False
        self.busy = False
        self.cooldown_until = 0.0
        self.status = "关闭"
        self.log: List[str] = []
        self._sit: Optional[str] = None
        self._sit_t = 0.0
        self._turn: Optional[tuple] = None
        self._target: List[int] = []
        self._target_text = ""
        self._sel_tries = 0
        self._play_tries = 0
        self._hint_steps = 0
        self._hint_clicked = False
        self._fallback = False
        self._next_tries = 0
        self._bg = False
        self.focus_back = 0        # times the game pulled itself to the front on our click

    # ------------------------------------------------------------------ public
    def set_enabled(self, on: bool):
        self.enabled = bool(on)
        self.status = "等待" if on else "关闭"
        self._sit = None
        self._note("🤖 自动打已开启" if on else "🤖 自动打已关闭")

    def state(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "auto_next": self.auto_next, "status": self.status,
                "log": list(self.log[-12:]), "focus_back": self.focus_back}

    def plan(self, c: Dict[str, Any]) -> Optional[Plan]:
        if not self.enabled or self.busy or c["now"] < self.cooldown_until:
            return None
        b = c["buttons"]
        now = c["now"]
        self._bg = not c.get("foreground", True)
        sit = self._situation(b)
        if sit is not None:
            self._sit_last = now
        elif self._sit is not None and now - getattr(self, "_sit_last", 0.0) < 1.0:
            return None          # buttons flicker during animations: hold the current situation
        if sit != self._sit:
            self._sit, self._sit_t = sit, now
            self._sel_tries = self._play_tries = self._hint_steps = self._next_tries = 0
            self._fallback = self._hint_clicked = False
        age = now - self._sit_t
        if sit is None:
            self.status = "等待"
            return None
        if age < SETTLE:
            return None
        if sit in ("bid", "rob"):
            return self._plan_bid(c, b, sit, age)
        if sit == "double":
            return self._plan_double(c, b, age)
        if sit == "broke":
            # the subsidy is claimed by watching a video ad: that is left to the user
            if not self._next_tries:
                self._next_tries = 1
                self._note("⚠ 欢乐豆不够了，出了领豆补助（要看广告），等你自己领")
            self.status = "⚠ 欢乐豆不够了：补助要看广告领取，请自己领（领完会自动接着打）"
            return None
        if sit == "share":
            # "赢豆暴击": the extra beans need a share into a WeChat group - never done for the user
            if not self.auto_next:
                self.status = "赢豆暴击弹窗（领取要分享到群，没开自动开局，等你选）"
                return None
            self._next_tries += 1
            if self._next_tries > 3 or "放弃链接" not in b:
                self.status = "⚠ 赢豆暴击弹窗点不掉，请手动点放弃"
                return None
            return self._click(b, "放弃链接", "赢豆暴击：放弃（领取要分享到群）", 2.5)
        if sit in ("star", "titleprot"):
            name = "星星保护" if sit == "star" else "头衔保护"
            if not self.auto_next:
                self.status = f"{name}弹窗（没开自动开局，等你选）"
                return None
            self._next_tries += 1
            if self._next_tries > 3:
                self.status = f"⚠ {name}弹窗点不掉，请手动处理"
                return None
            if sit == "titleprot":
                return self._click(b, "放弃", "头衔保护：放弃", 2.5)
            if "免广告" in b and "返还星星" in b:
                return self._click(b, "返还星星", "星星保护：免费返还星星", 2.5)
            return self._click(b, "放弃", "星星保护：放弃（返还要看广告）", 2.5)
        if sit in ("start", "continue"):
            label = "开始游戏" if sit == "start" else "继续游戏"
            if not self.auto_next:
                self.status = "这局结束了（没开自动开局）"
                return None
            if age > 2.0:
                self._next_tries += 1
                if self._next_tries > 3:
                    self.status = f"⚠ 点了{label}没反应，可能有弹窗挡着"
                    return None
                return self._click(b, label, "开下一局" if sit == "start" else "继续下一局", 4.0)
            self.status = "这局结束了，马上开下一局"
            return None
        if sit == "cantbeat":
            return self._click(b, "要不起", "要不起", 1.0)
        return self._plan_play(c, b, age)

    # ------------------------------------------------------------------ phases
    @staticmethod
    def _situation(b) -> Optional[str]:
        if "叫地主" in b:
            return "bid"
        if "抢地主" in b:
            return "rob"
        if "不加倍" in b or "加倍" in b:
            return "double"
        if "出牌" in b:
            return "play"
        if "要不起" in b:
            return "cantbeat"
        if "开始游戏" in b:
            return "start"
        if "领豆补助" in b or "立即领豆" in b:
            return "broke"
        if "赢豆暴击" in b or "暴击领豆" in b:
            return "share"
        if "头衔保护" in b and "放弃" in b:
            return "titleprot"
        if "星星保护" in b and ("返还星星" in b or "放弃" in b):
            return "star"
        if "继续游戏" in b:
            return "continue"
        return None

    def _plan_bid(self, c, b, sit, age) -> Optional[Plan]:
        yes, no = ("叫地主", "不叫") if sit == "bid" else ("抢地主", "不抢")
        bid = c.get("bid") or {}
        if bid.get("stage") == "bid" and bid.get("status") == "ready":
            if bid.get("bid"):
                return self._click(b, yes, f"{yes}（当地主胜率约 {bid['landlord_wp']:.0f}%）", 1.0)
            return self._click(b, no, f"{no}（当地主胜率约 {bid['landlord_wp']:.0f}%）", 1.0)
        self.status = "等叫地主评估"
        if age > 6.0:
            return self._click(b, no, f"{no}（评估没算出来）", 1.0)
        return None

    def _plan_double(self, c, b, age) -> Optional[Plan]:
        bid = c.get("bid") or {}
        if bid.get("stage") == "double" and bid.get("status") == "ready":
            adv = bid.get("advice", "")
            if adv.startswith("可以超级") and "超级加倍" in b:
                lab = "超级加倍"
            elif adv in ("建议加倍", "可以超级加倍") and "加倍" in b:
                lab = "加倍"
            else:
                lab = "不加倍"
            return self._click(b, lab, f"{lab}（胜率约 {bid['wp']:.0f}%）", 1.0)
        self.status = "等加倍评估"
        if age > 5.0:
            return self._click(b, "不加倍", "不加倍（评估没算出来）", 1.0)
        return None

    def _plan_play(self, c, b, age) -> Optional[Plan]:
        if self._fallback:
            return self._plan_hint(c, b)
        recs = c.get("recs") or []
        ready = (c["phase"] == "playing" and c["next_actor"] == "me" and not c["pending"] and recs)
        if not ready:
            self.status = "轮到我了，等识别跟上"
            if age > FALLBACK_AFTER:
                self._note("⚠ 识别没跟上，改用游戏的提示出牌")
                self._fallback = True
                return self._plan_hint(c, b)
            return None
        turn = (c["turn_no"], tuple(sorted(c["tracker_hand"])))
        if turn != self._turn:
            self._turn = turn
            self._target = list(recs[0]["cards"])
            self._target_text = recs[0].get("display") or "不出"
            self._sel_tries = self._play_tries = 0
        move = self._target
        if not move:
            if "不出" in b:
                return self._click(b, "不出", "不出", 1.0)
            if "提示" in b:
                return None       # following, the 不出 button is just mid-animation
            self._note("⚠ AI 建议不出，但现在必须出牌，改用提示")
            self._fallback = True
            return self._plan_hint(c, b)

        cards = c["hand_cards"]
        if not c["hand_ok"] or Counter(card.env for card in cards) != Counter(c["tracker_hand"]):
            self.status = "等手牌读稳"
            if age > FALLBACK_AFTER:
                self._note("⚠ 手牌读数和记录对不上，改用提示")
                self._fallback = True
                return self._plan_hint(c, b)
            return None
        raised = self._raised(cards, c["frame_size"])
        want = self._pick(cards, move, raised)
        if want is None:
            self._note(f"⚠ 手里凑不出 {self._target_text}，改用提示")
            self._fallback = True
            return self._plan_hint(c, b)
        if raised == want:
            self._play_tries += 1
            if self._play_tries > 3:
                self._note(f"⚠ {self._target_text} 点了出牌没反应，改用提示")
                self._fallback = True
                return self._plan_hint(c, b)
            return self._click(b, "出牌", f"出 {self._target_text}", 1.3)
        self._sel_tries += 1
        if self._sel_tries > 5:
            self._note(f"⚠ 选不中 {self._target_text}，改用提示")
            self._fallback = True
            return self._plan_hint(c, b)
        pts = [self._card_point(cards, i, c["frame_size"]) for i in sorted(raised ^ want)]
        self.status = f"选牌 {self._target_text}"
        return pts, "", 0.45

    def _plan_hint(self, c, b) -> Optional[Plan]:
        """The game's own choice: clear my selection, 提示, and play what it raised. When I lead
        there is no 提示 button: play the lowest single card, which is always legal."""
        cards = c["hand_cards"]
        fs = c["frame_size"]
        raised = self._raised(cards, fs) if cards else set()
        self._hint_steps += 1
        if self._hint_steps > 8:
            if "不出" in b:
                return self._click(b, "不出", "不出（提示也没出成）", 1.0)
            self.status = "⚠ 出不了牌，请手动处理"
            return None
        if "提示" not in b and "不出" not in b:            # leading
            if not cards:
                return None
            want = {len(cards) - 1}
            if raised != want:
                return [self._card_point(cards, i, fs) for i in sorted(raised ^ want)], "", 0.45
            return self._click(b, "出牌", "先出最小的单张（兜底）", 1.3)
        if not self._hint_clicked:
            if raised:                                    # clear my own half-made selection first
                return [self._card_point(cards, i, fs) for i in sorted(raised)], "", 0.45
            self._hint_clicked = True
            return self._click(b, "提示", "", 0.7)
        if raised and "出牌" in b:
            return self._click(b, "出牌", "按提示出牌", 1.3)
        if "不出" in b:
            return self._click(b, "不出", "不出（提示没给出牌）", 1.0)
        return None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _raised(cards, frame_size) -> set:
        lim = RAISED_Y * frame_size[1] / 1080.0
        return {i for i, card in enumerate(cards) if card.y1 < lim}

    @staticmethod
    def _pick(cards, move, raised) -> Optional[set]:
        want = set()
        for rank, n in Counter(move).items():
            idx = [i for i, card in enumerate(cards) if card.env == rank]
            idx.sort(key=lambda i: (i not in raised, -i))   # keep raised ones, then from the right
            if len(idx) < n:
                return None
            want.update(idx[:n])
        return want

    @staticmethod
    def _card_point(cards, i, frame_size) -> Tuple[int, int]:
        sy = frame_size[1] / 1080.0
        card = cards[i]
        step = cards[i + 1].x1 - card.x1 if i + 1 < len(cards) else 90
        return int(card.x1 + min(30, step * 0.35)), int(card.y1 + 105 * sy)

    def _click(self, b, label, note, cooldown) -> Optional[Plan]:
        btn = b.get(label)
        if btn is None:
            return None
        if note:
            self._note(f"🤖 {note}")
            self.status = note
        return [(btn.x, btn.y)], note, cooldown

    def _note(self, msg: str):
        if self._bg and msg.startswith("🤖"):
            msg += "（窗口在后台）"
        self.log.append(time.strftime("%H:%M:%S ") + msg)
        self.log = self.log[-40:]
