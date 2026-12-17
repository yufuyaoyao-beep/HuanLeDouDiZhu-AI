"""叫地主评估：速度和几手典型牌的结果。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web_app import DouZeroEngine  # noqa: E402
from hlddz_bid import BidAdvisor, hand_summary  # noqa: E402

T = {"3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13,
     "A": 14, "2": 17, "小王": 20, "大王": 30}


def parse(s):
    return sorted(T[x] for x in s.split())


HANDS = {
    "很强": "3 4 5 6 7 9 9 9 J J K A A 2 2 小王 大王",
    "中上": "3 4 5 6 7 8 9 10 Q Q K A A 2 2 2 小王",
    "rec3 实战（当了农民）": "4 4 4 4 6 7 8 8 9 10 J Q Q Q K 2 2",
    "rec4 实战（当了农民）": "4 4 5 5 5 7 7 8 8 10 10 K A A 2 2 2",
    "rec2 第2局": "3 3 3 4 5 5 7 9 J J Q A A 2 2 2 小王",
    "很弱": "3 3 4 5 6 7 7 8 9 10 10 J Q Q K K A",
}

eng = DouZeroEngine()
adv = BidAdvisor(eng)
for name, h in HANDS.items():
    hand = parse(h)
    t = time.time()
    r = adv.bid_advice(hand)
    dt = time.time() - t
    print(f"{name:<14} 地主 {r['landlord_wp']:5.1f}%  农民 {r['farmer_wp']:5.1f}%  {r['level']} {r['advice']}  "
          f"[{r['summary']['text']}]  {dt:.2f}s")

t = time.time()
for _ in range(200):
    hand_summary(parse(HANDS["中上"]))
print("summary ms", (time.time() - t) / 200 * 1000)
