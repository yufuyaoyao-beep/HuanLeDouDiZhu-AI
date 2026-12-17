"""用 DouZero 自对弈检验叫地主评估。

每副随机牌：取一家 A 的 17 张，算出叫牌时的 p（当地主胜率）和 q（当农民胜率）。
然后真的打两局：A 当地主一次，A 当农民一次（地主随机给另外两家之一），三家都用 WP 模型。
输出每副牌的 p、q 和两局结果，用来看估计准不准、按建议叫地主的期望是否更高。

用法：python _dev/bid_calib.py SEED N OUT.json
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

torch.set_num_threads(3)

from web_app import DouZeroEngine  # noqa: E402
from hlddz_bid import BidAdvisor, _minus  # noqa: E402
from douzero.env.env import deck as FULL_DECK  # noqa: E402

ORDER = ["landlord", "landlord_down", "landlord_up"]


def play(adv, hands, bottom):
    hands = {p: sorted(h) for p, h in hands.items()}
    moves = []
    pos = "landlord"
    while True:
        mv, _ = adv.best(pos, hands[pos], moves, three=bottom)
        moves.append((pos, mv))
        hands[pos] = _minus(hands[pos], mv)
        if not hands[pos]:
            return pos
        pos = ORDER[(ORDER.index(pos) + 1) % 3]


def main():
    seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = random.Random(seed)
    adv = BidAdvisor(DouZeroEngine())
    rows = []
    t0 = time.time()
    for k in range(n):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        a, b, c, bottom = deck[:17], deck[17:34], deck[34:51], deck[51:]
        est = random.Random(rng.random())
        p = adv.landlord_rate(sorted(a), est)
        q = adv.farmer_rate(sorted(a), est)
        # A is the landlord
        w1 = play(adv, {"landlord": a + bottom, "landlord_down": b, "landlord_up": c}, bottom)
        # A is a farmer: someone else takes the bottom
        a_pos = rng.choice(["landlord_down", "landlord_up"])
        other = {"landlord_down": "landlord_up", "landlord_up": "landlord_down"}[a_pos]
        w2 = play(adv, {"landlord": b + bottom, a_pos: a, other: c}, bottom)
        rows.append({"p": p, "q": q, "a_landlord_win": w1 == "landlord",
                     "a_farmer_win": w2 != "landlord", "a_pos": a_pos})
        if (k + 1) % 10 == 0:
            print(f"[{seed}] {k+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    Path(out).write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
