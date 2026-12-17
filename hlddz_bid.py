"""叫地主 / 加倍建议。

DouZero 没有叫牌模型，但它的胜率网络（douzero_WP）给出"在这个局面下，这一方最终获胜"
的估值（-1..1）。这里用它来估：

* 我当地主的胜率：底牌未知，从我没有的 37 张里抽 3 张补进手牌，取地主模型首出的最高估值，
  多次抽样取平均。
* 别人当地主时我（农民）的胜率：抽一副地主手牌，让地主模型先出一手（我是地主上家时，再让
  地主下家模型跟一手），然后取我这个位置模型的最高估值。这一步用的是我真实的 17 张牌。

叫地主的输赢是农民的两倍，所以建议按期望比较：2·(2p−1) 对 (2q−1)。
地主确定之后（加倍阶段）同样的方法给出实际位置的胜率。
"""

from __future__ import annotations

import random
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from douzero.env.env import deck as FULL_DECK
from douzero.env.env import get_obs

CARD_TEXT = {3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J",
             12: "Q", 13: "K", 14: "A", 17: "2", 20: "小王", 30: "大王"}
RANKS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30]
NEXT = {"landlord": "landlord_down", "landlord_down": "landlord_up", "landlord_up": "landlord"}
START = {"landlord": 20, "landlord_down": 17, "landlord_up": 17}


def _minus(pool: Sequence[int], cards: Sequence[int]) -> List[int]:
    c = Counter(pool)
    c.subtract(Counter(cards))
    return sorted((+c).elements())


def _is_bomb(move: Sequence[int]) -> bool:
    return (len(move) == 4 and len(set(move)) == 1) or sorted(move) == [20, 30]


# ---------------------------------------------------------------- 牌型摘要
@lru_cache(maxsize=100_000)
def _min_hands(c: Tuple[int, ...], slots: int, kick: int) -> int:
    """出完这手牌最少要几手。c 是 15 个点数（3..A, 2, 小王, 大王）的张数。
    三张/飞机留下带牌名额（slots），单张/对子记为可被带走的牌（kick），最后抵掉。"""
    i = next((k for k in range(15) if c[k]), None)
    if i is None:
        return -min(slots, kick)
    best = 99

    def take(idxs, n, ds=0, dk=0, cost=1):
        nonlocal best
        cc = list(c)
        for k in idxs:
            cc[k] -= n
        best = min(best, cost + _min_hands(tuple(cc), slots + ds, kick + dk))

    n = c[i]
    if i == 13 and c[14]:
        take([13, 14], 1)                       # 王炸
    take([i], 1, dk=1)                          # 单张
    if n >= 2:
        take([i], 2, dk=1)                      # 对子
    if n >= 3:
        take([i], 3, ds=1)                      # 三张（可带一张或一对）
    if n == 4:
        take([i], 4)                            # 炸弹
    if i <= 11:
        run = 0
        for j in range(i, 12):                  # 顺子 / 连对 / 飞机只能到 A
            if c[j] < 1:
                break
            run += 1
            if run >= 5:
                take(range(i, j + 1), 1)
        run = 0
        for j in range(i, 12):
            if c[j] < 2:
                break
            run += 1
            if run >= 3:
                take(range(i, j + 1), 2)
        run = 0
        for j in range(i, 12):
            if c[j] < 3:
                break
            run += 1
            if run >= 2:
                take(range(i, j + 1), 3, ds=run)
    return best


def hand_summary(hand: Sequence[int]) -> Dict[str, Any]:
    cnt = Counter(hand)
    bombs = [r for r in RANKS[:13] if cnt[r] == 4]
    rocket = cnt[20] and cnt[30]
    parts = []
    if rocket:
        parts.append("王炸")
    elif cnt[30]:
        parts.append("大王")
    elif cnt[20]:
        parts.append("小王")
    if cnt[17]:
        parts.append(f"2×{cnt[17]}")
    if cnt[14]:
        parts.append(f"A×{cnt[14]}")
    if bombs:
        parts.append("炸弹 " + " ".join(CARD_TEXT[r] for r in bombs))
    hands = _min_hands(tuple(cnt[r] for r in RANKS), 0, 0)
    parts.append(f"约 {hands} 手出完")
    return {
        "rocket": bool(rocket),
        "jokers": [CARD_TEXT[r] for r in (30, 20) if cnt[r]],
        "twos": cnt[17],
        "aces": cnt[14],
        "bombs": [CARD_TEXT[r] for r in bombs],
        "min_hands": hands,
        "text": " · ".join(parts),
    }


# ---------------------------------------------------------------- 胜率估计
class BidAdvisor:
    def __init__(self, engine, samples: int = 40):
        self.engine = engine
        self.samples = samples

    # one forward pass of a WP model: (best move, value in -1..1)
    def best(self, position: str, hand: Sequence[int], moves: Sequence[Tuple[str, List[int]]] = (),
             three: Sequence[int] = ()) -> Tuple[List[int], float]:
        played = {p: [] for p in START}
        last = {p: [] for p in START}
        bombs = 0
        last_pid = "landlord"
        for pos, mv in moves:
            played[pos] = played[pos] + list(mv)
            last[pos] = list(mv)
            if mv:
                last_pid = pos
                bombs += _is_bomb(mv)
        payload = {
            "position": position,
            "hand_cards": list(hand),
            "action_seq": [list(mv) for _, mv in moves],
            "played_cards": played,
            "last_move_dict": last,
            "num_cards_left_dict": {p: START[p] - len(played[p]) for p in START},
            "three_landlord_cards": list(three),
            "bomb_num": bombs,
            "last_pid": last_pid,
        }
        infoset = self.engine.build_infoset(payload)
        obs = get_obs(infoset)
        z = torch.from_numpy(obs["z_batch"]).float()
        x = torch.from_numpy(obs["x_batch"]).float()
        with self.engine.lock, torch.no_grad():
            v = self.engine.models["douzero_WP"][position].forward(z, x, return_value=True)["values"]
        v = v.reshape(-1)
        i = int(torch.argmax(v))
        return list(infoset.legal_actions[i]), float(v[i])

    @staticmethod
    def _prob(vals: List[float]) -> float:
        return max(0.0, min(1.0, (sum(vals) / len(vals) + 1.0) / 2.0))

    def landlord_rate(self, hand17: Sequence[int], rng: random.Random, n: Optional[int] = None) -> float:
        unknown = _minus(FULL_DECK, hand17)
        vals = []
        for _ in range(n or self.samples):
            b = rng.sample(unknown, 3)
            vals.append(self.best("landlord", sorted(list(hand17) + b), three=b)[1])
        return self._prob(vals)

    def farmer_rate(self, hand17: Sequence[int], rng: random.Random, position: Optional[str] = None,
                    bottom: Optional[Sequence[int]] = None, n: Optional[int] = None) -> float:
        unknown = _minus(FULL_DECK, hand17)
        vals = []
        for k in range(n or self.samples):
            pos = position or ("landlord_down", "landlord_up")[k % 2]
            b = list(bottom) if bottom else rng.sample(unknown, 3)
            rest = _minus(unknown, b)
            ll_17 = rng.sample(rest, 17)
            landlord = sorted(b + ll_17)
            mate = _minus(rest, ll_17)
            m1, _ = self.best("landlord", landlord, three=b)
            if len(m1) == 20:
                vals.append(-1.0)
                continue
            moves = [("landlord", m1)]
            if pos == "landlord_up":
                m2, _ = self.best("landlord_down", mate, moves, three=b)
                moves.append(("landlord_down", m2))
            vals.append(self.best(pos, hand17, moves, three=b)[1])
        return self._prob(vals)

    # ------------------------------------------------------------ advice
    def bid_advice(self, hand17: Sequence[int]) -> Dict[str, Any]:
        hand17 = sorted(hand17)
        rng = random.Random(hash(tuple(hand17)) & 0xFFFFFFFF)
        p = self.landlord_rate(hand17, rng)
        q = self.farmer_rate(hand17, rng)
        ev_bid, ev_pass = 2 * (2 * p - 1), 2 * q - 1
        bid = ev_bid > ev_pass
        if p >= 0.65:
            level = "强"
        elif p >= 0.45:
            level = "中"
        else:
            level = "弱"
        return {
            "stage": "bid",
            "hand": hand17,
            "landlord_wp": round(p * 100, 1),
            "farmer_wp": round(q * 100, 1),
            "level": level,
            "bid": bid,
            "advice": "建议叫/抢地主" if bid else "建议不叫",
            "reason": f"当地主胜率约 {p*100:.0f}%，当农民约 {q*100:.0f}%（地主输赢翻倍）",
            "summary": hand_summary(hand17),
        }

    def double_advice(self, position: str, hand: Sequence[int], bottom: Sequence[int]) -> Dict[str, Any]:
        hand = sorted(hand)
        if position == "landlord":
            wp = (self.best("landlord", hand, three=list(bottom))[1] + 1) / 2
        else:
            rng = random.Random(hash((tuple(hand), tuple(bottom))) & 0xFFFFFFFF)
            wp = self.farmer_rate(hand, rng, position=position, bottom=bottom or None)
        if wp >= 0.75:
            advice = "可以超级加倍"
        elif wp >= 0.6:
            advice = "建议加倍"
        else:
            advice = "不建议加倍"
        return {
            "stage": "double",
            "position": position,
            "hand": hand,
            "wp": round(wp * 100, 1),
            "advice": advice,
            "reason": f"当前位置胜率约 {wp*100:.0f}%" + ("" if bottom else "（底牌还没读到）"),
            "summary": hand_summary(hand),
        }
