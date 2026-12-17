"""Game-state tracker for Happy DouDiZhu built on the game's own ground truth.

The old tracker turned every glimpse of the play zones into a move and could never take one
back. This one only trusts numbers the game itself keeps on screen:

* who played and how many cards -> the opponents' cards-left badges and my hand,
* which cards the opponents played -> the 记牌器 counter: (54 - my starting hand - counter) is
  exactly everything the opponents have played so far,
* which cards I played -> my hand before minus my hand now, confirmed by my play zone,
* passes -> a fresh "不出" at the seat whose turn it is, or the clock moving past a seat whose
  card count did not change.

Play-zone readings are used to split a counter change between two opponents and when the
counter is not available. A move whose cards are not known yet stays "pending" (counted, cards
unknown) and the AI waits for it.
"""
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional

from douzero.env import move_detector as md

from hlddz_vision import Snapshot, fmt

POSITIONS = ["landlord", "landlord_down", "landlord_up"]
NEXT_POS = {"landlord": "landlord_down", "landlord_down": "landlord_up", "landlord_up": "landlord"}
PREV_POS = {"landlord": "landlord_up", "landlord_down": "landlord", "landlord_up": "landlord_down"}
POS_LABEL = {"landlord": "地主", "landlord_down": "地主下家", "landlord_up": "地主上家"}
SEAT_LABEL = {"me": "我", "left": "左家", "right": "右家"}
SEAT_NEXT = {"me": "right", "right": "left", "left": "me"}
SEATS = ("me", "right", "left")
OPPONENTS = ("right", "left")
RANKS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30]
FULL_DECK = Counter({r: (1 if r in (20, 30) else 4) for r in RANKS})

HAND_MID_X = 868          # centre of the glyph row of a settled hand (1920 wide)
HAND_CLAMP_X = 200        # a long hand is clamped at the left instead of centred


def _legal(cards: List[int]) -> bool:
    return bool(cards) and md.get_move_type(sorted(cards)).get("type", md.TYPE_15_WRONG) != md.TYPE_15_WRONG


def _is_bomb(cards: List[int]) -> bool:
    return bool(cards) and md.get_move_type(sorted(cards)).get("type") in (md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB)


def _sub(a: Counter, b: Counter) -> Optional[Counter]:
    """a - b as a multiset, None if b is not contained in a."""
    for k, v in b.items():
        if v > 0 and a.get(k, 0) < v:
            return None
    out = Counter(a)
    out.subtract(b)
    return +out


def _elems(c: Counter) -> List[int]:
    return sorted(c.elements())


class _Stable:
    """Value that must be read identically in `n` consecutive frames before it is trusted."""

    def __init__(self, n: int = 2):
        self.n = n
        self.hist: Deque[Any] = deque(maxlen=n)
        self.value: Any = None
        self.age = 0          # frames the stable value has been unchanged

    def push(self, v: Any) -> Any:
        self.hist.append(v)
        if len(self.hist) == self.n and all(x == self.hist[0] for x in self.hist):
            if self.hist[0] == self.value:
                self.age += 1
            else:
                self.value = self.hist[0]
                self.age = 1
        return self.value


def hand_well_formed(snap: Snapshot) -> bool:
    """True when the hand row looks complete: evenly spaced and centred (or clamped when long).
    A dialog or the 托管 bar covering part of the hand breaks one of the two."""
    xs = sorted(c.x1 for c in snap.hand_cards)
    if len(xs) <= 1:
        return True
    sx = snap.size[0] / 1920.0
    steps = [b - a for a, b in zip(xs, xs[1:])]
    med = sorted(steps)[len(steps) // 2]
    if med <= 0 or max(steps) > med * 1.35:
        return False
    mid = (xs[0] + xs[-1]) / 2.0 / sx
    return abs(mid - HAND_MID_X) <= 15 or xs[0] / sx <= HAND_CLAMP_X


class GameTracker:
    def __init__(self, log_cb=None):
        self.log_cb = log_cb
        self.logs: List[str] = []
        self.version = 0
        self.manual_pos: Optional[str] = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.phase = "idle"              # idle | bidding | playing | over
        self.landlord_seat: Optional[str] = None
        self.seat_pos: Dict[str, str] = {}
        self.start_count: Dict[str, int] = {}
        self.initial_hand: List[int] = []
        self.hand: List[int] = []        # my hand as tracked (initial - my plays)
        self.three_cards: List[int] = []
        self.init_three: List[int] = []
        self.records: List[Dict[str, Any]] = []
        self.next_actor: Optional[str] = None
        self.winner: Optional[str] = None
        self.joined_midgame = False
        self._midgame_counter_base: Optional[Dict[int, int]] = None
        self._last_counter: Optional[Dict[int, int]] = None
        self.frame = 0
        self._na_seen: Optional[str] = None   # next_actor as of _na_frame
        self._na_frame = 0
        self._s: Dict[str, _Stable] = {
            "hand": _Stable(2), "left": _Stable(2), "right": _Stable(2), "counter": _Stable(2),
            "bottom": _Stable(2), "clock": _Stable(2),
            "play_me": _Stable(2), "play_left": _Stable(2), "play_right": _Stable(2),
            "pass_me": _Stable(2), "pass_left": _Stable(2), "pass_right": _Stable(2),
        }
        self._armed = {s: False for s in SEATS}
        self._warned: set = set()
        self.version += 1

    def log(self, msg: str):
        self.logs.append(msg)
        if len(self.logs) > 80:
            self.logs = self.logs[-80:]
        self.version += 1
        if self.log_cb:
            self.log_cb(msg)

    def warn_once(self, key, msg: str):
        if key not in self._warned:
            self._warned.add(key)
            self.log(msg)

    @property
    def my_pos(self) -> Optional[str]:
        return self.seat_pos.get("me")

    @property
    def pending(self) -> bool:
        return any(r["pending"] for r in self.records)

    def seat_label(self, seat: str) -> str:
        pos = self.seat_pos.get(seat)
        tag = "(我)" if seat == "me" else ""
        return f"{POS_LABEL[pos]}{tag}" if pos else SEAT_LABEL[seat]

    # ---------------------------------------------------------------- helpers
    def _recorded_count(self, seat: str) -> int:
        return sum(r["k"] for r in self.records if r["seat"] == seat)

    def _current_counts(self) -> Dict[str, int]:
        return {s: self.start_count[s] - self._recorded_count(s) for s in SEATS}

    def _can_pass(self) -> bool:
        """A pass is legal only when someone else's move is still the one to beat."""
        return any(r["k"] > 0 for r in self.records[-2:])

    def _append(self, seat: str, k: int, cards: Optional[List[int]]):
        rec = {"seat": seat, "k": k, "cards": cards, "pending": cards is None and k > 0, "t": self.frame}
        self.records.append(rec)
        self.next_actor = SEAT_NEXT[seat]
        self._armed[seat] = False
        if k == 0:
            self.log(f"【{self.seat_label(seat)}】：不出")
        elif cards is not None:
            self._apply_cards(rec, cards)
        self.version += 1

    def _apply_cards(self, rec: Dict[str, Any], cards: List[int]):
        seat, cards = rec["seat"], sorted(cards)
        rec["cards"] = cards
        rec["pending"] = False
        if seat == "me":
            left = _sub(Counter(self.hand), Counter(cards))
            self.hand = _elems(left) if left is not None else self.hand
        if self.seat_pos.get(seat) == "landlord" and self.three_cards:
            tc = Counter(self.three_cards)
            for c in cards:
                if tc.get(c, 0) > 0:
                    tc[c] -= 1
            self.three_cards = _elems(+tc)
        bomb = " 💣" if _is_bomb(cards) else ""
        self.log(f"【{self.seat_label(seat)}】：{fmt(cards)}{bomb}")
        self.version += 1

    def _move_to(self, seat: str):
        """Advance the turn to `seat`, filling in passes for the seats in between."""
        if self.next_actor is None:
            self.next_actor = seat
            return
        guard = 0
        while self.next_actor != seat and guard < 2:
            if not self._can_pass():
                # the game says `seat` moved; our turn order was off somewhere - trust the game
                self.next_actor = seat
                return
            self._append(self.next_actor, 0, None)
            guard += 1
        self.next_actor = seat

    # ---------------------------------------------------------------- public
    def set_my_pos(self, pos: str):
        """Manual identity (for joining a game that is already being played)."""
        if pos not in POSITIONS:
            return
        self.manual_pos = pos
        self.log(f"🎯 手动指定：你是【{POS_LABEL[pos]}】")

    def update(self, snap: Snapshot) -> bool:
        """Feed one frame. Returns True when the tracked game changed."""
        v0 = self.version
        self.frame += 1
        s = self._s
        hand = s["hand"].push(tuple(snap.hand) if hand_well_formed(snap) else None)
        cnt_l = s["left"].push(snap.counts.get("left"))
        cnt_r = s["right"].push(snap.counts.get("right"))
        counter = s["counter"].push(tuple(sorted(snap.counter.items())) if snap.counter else None)
        bottom = s["bottom"].push(tuple(snap.bottom))
        clock = s["clock"].push(snap.clock)
        plays = {seat: list(s[f"play_{seat}"].push(tuple(snap.plays.get(seat, []))) or []) for seat in SEATS}
        passes = {seat: bool(s[f"pass_{seat}"].push(bool(snap.passes.get(seat)))) for seat in SEATS}
        hand_l = list(hand) if hand is not None else None
        counter_d = dict(counter) if counter else None

        # ---- new deal: 17 / 17 / 17 cards and nobody is landlord yet
        if hand_l is not None and len(hand_l) == 17 and cnt_l == 17 and cnt_r == 17:
            if self.phase != "bidding":
                self.reset()
                self.manual_pos = None      # a fresh deal is recognised by itself
                self.phase = "bidding"
                self.hand = hand_l
                self.log(f"🎬 新的一局：手牌 {fmt(hand_l)}，等待叫地主")
            elif Counter(hand_l) != Counter(self.hand):
                self.hand = hand_l
                self.version += 1

        if self.phase == "bidding":
            self._try_start_play(hand_l, cnt_l, cnt_r, counter_d, bottom)
        elif self.phase == "idle":
            self._try_join(hand_l, cnt_l, cnt_r, counter_d, bottom)

        if self.phase == "playing":
            if not self.init_three:
                self._take_bottom(bottom)
            self._track_play(hand_l, {"left": cnt_l, "right": cnt_r}, counter_d, plays, passes, clock)
        elif self.phase == "over" and self.pending:
            # the winner's last move: read it off the table, or work it out from the reveal
            self._resolve_pending(None, plays)
            if self.pending:
                self._resolve_from_reveal(plays)
        return self.version != v0

    # ------------------------------------------------------------ phases
    def _setup_positions(self, landlord_seat: str):
        self.landlord_seat = landlord_seat
        if landlord_seat == "me":
            my_pos = "landlord"
        elif landlord_seat == "right":
            my_pos = "landlord_up"       # the landlord plays right after me (下家)
        else:
            my_pos = "landlord_down"     # the landlord plays right before me (上家)
        self.seat_pos = {"me": my_pos, "right": NEXT_POS[my_pos], "left": PREV_POS[my_pos]}
        self.start_count = {seat: (20 if seat == landlord_seat else 17) for seat in SEATS}
        self.next_actor = landlord_seat

    @staticmethod
    def _start_landlord(hand_l, cnt_l, cnt_r, counter_d) -> Optional[str]:
        """Who took the bottom cards, from the counts right after the bidding.
        An opponent badge of 20 means nobody has played yet. For me, the hand reading or the
        记牌器 has to show 20: while the opponents still hold 17 each, 54 - counter is exactly
        the hand I started with, so it holds even when one card of the hand was misread."""
        if cnt_l == 20 and cnt_r == 17:
            return "left"
        if cnt_r == 20 and cnt_l == 17:
            return "right"
        if cnt_l == 17 and cnt_r == 17:
            if hand_l is not None and len(hand_l) == 20:
                return "me"
            if counter_d is not None:
                fc = _sub(FULL_DECK, Counter(counter_d))
                if fc is not None and sum(fc.values()) == 20:
                    return "me"
        return None

    def _try_start_play(self, hand_l, cnt_l, cnt_r, counter_d, bottom):
        landlord = self._start_landlord(hand_l, cnt_l, cnt_r, counter_d)
        if landlord is None:
            return
        my_size = 20 if landlord == "me" else 17
        hand = list(hand_l) if hand_l is not None and len(hand_l) == my_size else None
        # the 记牌器 shows 54 - my hand before anyone played: an exact check of my hand
        if counter_d is not None:
            from_counter = _sub(FULL_DECK, Counter(counter_d))
            if from_counter is not None and sum(from_counter.values()) == my_size:
                if hand is not None and Counter(hand) != from_counter:
                    self.log(f"🔧 手牌按记牌器校正：{fmt(hand)} → {fmt(_elems(from_counter))}")
                hand = _elems(from_counter)
        if hand is None:
            return  # wait until my hand reads right (the bottom cards are still flying in)
        self._setup_positions(landlord)
        self.initial_hand = sorted(hand)
        self.hand = sorted(hand)
        self.phase = "playing"
        self.log(f"👑 {SEAT_LABEL[landlord]}是地主 → 你是【{POS_LABEL[self.my_pos]}】，手牌 {fmt(hand)}")
        self._take_bottom(bottom)

    def _take_bottom(self, bottom):
        """Accept a bottom-card reading only if it can be true: in my hand when I am the
        landlord, otherwise among the cards I do not hold."""
        if not bottom or len(bottom) != 3 or not self.initial_hand:
            return
        pool = Counter(self.initial_hand) if self.my_pos == "landlord" else _sub(FULL_DECK, Counter(self.initial_hand))
        if pool is None or _sub(pool, Counter(bottom)) is None:
            self.warn_once(("bottom", tuple(bottom)), f"⚠ 底牌读到 {fmt(list(bottom))}，和手牌对不上，忽略")
            return
        self.init_three = list(bottom)
        # cards the landlord already played this game are no longer "unplayed bottom cards"
        self.three_cards = list(bottom)
        for r in self.records:
            if r["cards"] and self.seat_pos.get(r["seat"]) == "landlord":
                tc = Counter(self.three_cards)
                tc.subtract(Counter(r["cards"]))
                self.three_cards = _elems(+tc)
        self.log(f"🃏 底牌：{fmt(list(bottom))}")

    def _try_join(self, hand_l, cnt_l, cnt_r, counter_d, bottom):
        """Started watching in the middle of a game."""
        if not cnt_l or not cnt_r or not (hand_l or counter_d):
            return
        landlord = self._start_landlord(hand_l, cnt_l, cnt_r, counter_d)
        if landlord is not None:
            self.phase = "bidding"
            self._try_start_play(hand_l, cnt_l, cnt_r, counter_d, bottom)
            return
        if not hand_l:
            return
        if self.manual_pos is None:
            if counter_d is None and max(cnt_l, cnt_r, len(hand_l)) - min(cnt_l, cnt_r, len(hand_l)) <= 1:
                return  # cards are being dealt (all three counts rise together), not a game in progress
            self.warn_once("join", "⏳ 这局已经打到一半：下一局发牌时自动接管；想现在就用，在网页上点一下你的身份")
            return
        # manual identity mid-game: history before this point is unknown
        pos = self.manual_pos
        landlord_seat = {"landlord": "me", "landlord_up": "right", "landlord_down": "left"}[pos]
        self._setup_positions(landlord_seat)
        self.initial_hand = sorted(hand_l)
        self.hand = sorted(hand_l)
        self.start_count = {"me": len(hand_l), "left": cnt_l, "right": cnt_r}
        self.next_actor = None
        self.joined_midgame = True
        self._midgame_counter_base = dict(counter_d) if counter_d else None
        self.phase = "playing"
        self.log(f"🧩 中途接入：你是【{POS_LABEL[pos]}】，左家 {cnt_l} 张 / 右家 {cnt_r} 张（之前的出牌无法还原）")

    # ------------------------------------------------------------- playing
    def _opp_played_from_counter(self, counter_d: Dict[int, int]) -> Optional[Counter]:
        """Everything the opponents have played so far, straight from the 记牌器."""
        if self.joined_midgame:
            if not self._midgame_counter_base:
                return None
            return _sub(Counter(self._midgame_counter_base), Counter(counter_d))
        base = _sub(FULL_DECK, Counter(self.initial_hand))
        if base is None:
            return None
        return _sub(base, Counter(counter_d))

    def _detect_my_play(self, hand_l, plays, clock) -> Optional[List[int]]:
        tracked = Counter(self.hand)
        zone = plays["me"]
        zone_age = self._s["play_me"].age
        if hand_l is not None:
            d = _sub(tracked, Counter(hand_l))
            if d is not None and sum(d.values()) > 0:
                cards = _elems(d)
                if _legal(cards):
                    if zone and Counter(zone) == d:
                        return cards                                   # hand and play zone agree
                    if self.next_actor == "me" and clock in ("left", "right") \
                            and self._s["hand"].age >= 10 and self._s["clock"].age >= 4:
                        return cards                                   # hand settled, turn moved on
        if zone and self._armed["me"] and zone_age >= 3 and _legal(zone) \
                and _sub(tracked, Counter(zone)) is not None:
            return sorted(zone)                                        # fresh cards in my play zone
        return None

    def _track_play(self, hand_l, opp_counts, counter_d, plays, passes, clock):
        if counter_d:
            self._last_counter = counter_d
        counts_now = self._current_counts()
        opp_total = self._opp_played_from_counter(counter_d) if counter_d else None

        # the opponents' badges must agree with the counter (both lag a little in animations)
        counts_ok = True
        if opp_total is not None and opp_counts["left"] is not None and opp_counts["right"] is not None:
            by_counts = sum(self.start_count[s] - opp_counts[s] for s in OPPONENTS)
            counts_ok = by_counts == sum(opp_total.values())
            if not counts_ok and min(self._s["left"].age, self._s["right"].age, self._s["counter"].age) >= 8:
                counts_ok = True   # persistent disagreement: the counter is the one misread

        # a seat may act once it is its turn and its zone was cleared (a "不出" or cards seen after
        # that are new; the ones still lying there from its previous turn are not)
        for seat in SEATS:
            if self.next_actor == seat and not plays[seat] and not passes[seat]:
                self._armed[seat] = True

        # 1) new moves: opponents from their badges, me from hand + play zone
        events: Dict[str, tuple] = {}
        if counts_ok:
            for seat in OPPONENTS:
                o = opp_counts[seat]
                if o is None:
                    continue
                k = counts_now[seat] - o
                if 0 < k <= 20:
                    events[seat] = (k, None)
                elif k < 0:
                    self.warn_once((seat, "neg", o), f"⚠ {SEAT_LABEL[seat]}剩牌数 {o} 比记录的 {counts_now[seat]} 多，忽略")
        mine = self._detect_my_play(hand_l, plays, clock)
        if mine:
            events["me"] = (len(mine), mine)
        if events:
            order, seat = [], self.next_actor or next(iter(events))
            for _ in range(3):
                order.append(seat)
                seat = SEAT_NEXT[seat]
            for seat in order:
                if seat in events:
                    self._move_to(seat)
                    k, cards = events[seat]
                    self._append(seat, k, cards)

        # 2) cards of pending opponent moves
        self._resolve_pending(opp_total, plays)

        # 3) passes: a fresh "不出" at the seat whose turn it is
        na = self.next_actor
        if na is not None and passes[na] and self._armed[na] and self._can_pass():
            o = len(hand_l) if (na == "me" and hand_l is not None) else opp_counts.get(na)
            if o is None or o == self._current_counts()[na]:
                self._append(na, 0, None)

        # 4) the clock moved past seats whose card count did not change -> they passed.
        # Only with a clock read after the turn last moved: right after a move is recorded the
        # clock still shows the seat that just acted, which would look like a skip.
        na = self.next_actor
        if na != self._na_seen:
            self._na_seen, self._na_frame = na, self.frame
        if (na is not None and clock is not None and clock != na and self._s["clock"].age >= 3
                and self.frame - self._na_frame >= 3):
            counts_now = self._current_counts()
            obs = {"me": len(hand_l) if hand_l is not None else None, **opp_counts}
            path, seat = [], na
            while seat != clock and len(path) < 2:
                if obs[seat] is not None and obs[seat] != counts_now[seat]:
                    path = []
                    break
                path.append(seat)
                seat = SEAT_NEXT[seat]
            if seat == clock:
                for p in path:
                    if not self._can_pass():
                        break
                    self._append(p, 0, None)

        # 5) game over: somebody is out of cards
        counts_now = self._current_counts()
        for seat in SEATS:
            if counts_now[seat] == 0:
                self.phase = "over"
                self.winner = "landlord" if self.seat_pos[seat] == "landlord" else "farmers"
                me_won = (self.winner == "landlord") == (self.my_pos == "landlord")
                self.log(f"🏆 对局结束：{'地主' if self.winner == 'landlord' else '农民'}获胜"
                         f"（{'你赢了' if me_won else '你输了'}）")
                break

    def _resolve_pending(self, opp_total, plays):
        pend = [r for r in self.records if r["pending"]]
        if not pend:
            return
        if opp_total is not None:
            resolved = Counter()
            for r in self.records:
                if r["seat"] != "me" and not r["pending"] and r["cards"]:
                    resolved.update(r["cards"])
            delta = _sub(opp_total, resolved)
            need = sum(r["k"] for r in pend)
            if delta is not None and sum(delta.values()) == need:
                if len(pend) == 1:
                    cards = _elems(delta)
                    if _legal(cards):
                        self._apply_cards(pend[0], cards)
                        return
                else:
                    # several moves since the last good reading: split with the play zones
                    if self._split_with_zones(pend, delta, plays):
                        return
        # no usable counter (or it stays inconsistent): trust a settled play-zone reading
        for r in pend:
            zone = plays[r["seat"]]
            waited = self.frame - r["t"]
            if len(zone) == r["k"] and _legal(zone) and self._s[f"play_{r['seat']}"].age >= 2 \
                    and (opp_total is None or waited >= 12):
                self._apply_cards(r, zone)

    def _split_with_zones(self, pend, delta: Counter, plays) -> bool:
        rest = Counter(delta)
        assigned = {}
        unknown = []
        for r in pend:
            zone = plays[r["seat"]]
            if len(zone) == r["k"] and _sub(rest, Counter(zone)) is not None and _legal(zone):
                assigned[id(r)] = zone
                rest = _sub(rest, Counter(zone))
            else:
                unknown.append(r)
        if len(unknown) > 1:
            return False
        if unknown:
            cards = _elems(rest)
            if not _legal(cards) or len(cards) != unknown[0]["k"]:
                return False
            assigned[id(unknown[0])] = cards
        for r in pend:
            self._apply_cards(r, assigned[id(r)])
        return True

    def _resolve_from_reveal(self, plays):
        """At the end the losers' hands are shown face up: the winner's last move is what the
        last counter reading still had outstanding minus the other opponent's revealed hand."""
        pend = [r for r in self.records if r["pending"]]
        if len(pend) != 1 or not self._last_counter:
            return
        r = pend[0]
        other = "left" if r["seat"] == "right" else "right"
        left_other = self._current_counts()[other]
        zone = plays[other]
        if len(zone) != left_other:
            return
        outstanding = _sub(Counter(self._last_counter), Counter(zone))
        if outstanding is None:
            return
        # cards still outstanding but not in the revealed hand = the winner's last move
        # (bottom cards the landlord still held are part of `outstanding` too)
        cards = _elems(outstanding)
        if len(cards) == r["k"] and _legal(cards):
            self._apply_cards(r, cards)

    # ------------------------------------------------------------- export
    def _history(self):
        played = {p: [] for p in POSITIONS}
        last_move = {p: [] for p in POSITIONS}
        seq, bombs, last_pid = [], 0, "landlord"
        for r in self.records:
            pos = self.seat_pos[r["seat"]]
            cards = list(r["cards"] or [])
            seq.append(cards)
            last_move[pos] = cards
            if cards:
                played[pos].extend(cards)
                last_pid = pos
                if _is_bomb(cards):
                    bombs += 1
        return played, last_move, seq, bombs, last_pid

    def payload(self) -> Optional[Dict[str, Any]]:
        """DouZero input for my position, or None while something is still unresolved."""
        if self.phase != "playing" or not self.my_pos or self.pending:
            return None
        played, last_move, seq, bombs, last_pid = self._history()
        counts = self._current_counts()
        return {
            "position": self.my_pos,
            "hand_cards": list(self.hand),
            "action_seq": seq,
            "played_cards": played,
            "last_move_dict": last_move,
            "num_cards_left_dict": {self.seat_pos[s]: counts[s] for s in SEATS},
            "three_landlord_cards": list(self.three_cards),
            "bomb_num": bombs,
            "last_pid": last_pid,
        }

    def state(self) -> Dict[str, Any]:
        """Game dict in the shape web_ui.html / overlay_hud.py expect."""
        num_left = {"landlord": 20, "landlord_down": 17, "landlord_up": 17}
        played = {p: [] for p in POSITIONS}
        last_move = {p: [] for p in POSITIONS}
        seq, bombs, last_pid = [], 0, "landlord"
        if self.seat_pos:
            counts = self._current_counts()
            for s in SEATS:
                num_left[self.seat_pos[s]] = counts[s]
            played, last_move, seq, bombs, last_pid = self._history()
        acting = self.seat_pos.get(self.next_actor) if self.next_actor else None
        return {
            "active": self.phase in ("bidding", "playing", "over"),
            "phase": self.phase,
            "my_pos": self.my_pos or "landlord_down",
            "pos_confirmed": bool(self.seat_pos),
            "acting_pos": acting or "landlord",
            "acting_seat": self.next_actor,
            "my_hand": list(self.hand),
            "three_cards": list(self.three_cards),
            "init_three_cards": list(self.init_three),
            "num_left": num_left,
            "played_cards": played,
            "last_move_dict": last_move,
            "action_seq": seq,
            "last_pid": last_pid,
            "bomb_num": bombs,
            "game_over": self.phase == "over",
            "winner": self.winner,
            "logs": list(self.logs),
            "pending": self.pending,
        }
