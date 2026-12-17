import json
import os
import random
import socket
import subprocess
import sys
import threading
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from douzero.dmc.models import model_dict
from douzero.env import move_detector as md
from douzero.env import move_selector as ms
from douzero.env.env import deck as FULL_DECK
from douzero.env.env import get_obs
from douzero.env.game import InfoSet, bombs
from douzero.env.move_generator import MovesGener
from screen_recognizer import AutoMonitor, ROI_PRESETS, list_windows

BASE_DIR = Path(__file__).resolve().parent
BASELINES_DIR = BASE_DIR / "baselines"
HTML_PATH = BASE_DIR / "web_ui.html"

ENV_TO_STR = {
    3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "8", 9: "9", 10: "10", 11: "J", 12: "Q",
    13: "K", 14: "A", 17: "2", 20: "小王", 30: "大王",
}

POSITIONS = ["landlord", "landlord_down", "landlord_up"]

MOVE_TYPE_NAMES = {
    md.TYPE_0_PASS: "不出 / 过",
    md.TYPE_1_SINGLE: "单张",
    md.TYPE_2_PAIR: "对子",
    md.TYPE_3_TRIPLE: "三不带",
    md.TYPE_4_BOMB: "炸弹",
    md.TYPE_5_KING_BOMB: "王炸",
    md.TYPE_6_3_1: "三带一",
    md.TYPE_7_3_2: "三带一对",
    md.TYPE_8_SERIAL_SINGLE: "顺子",
    md.TYPE_9_SERIAL_PAIR: "连对",
    md.TYPE_10_SERIAL_TRIPLE: "飞机(不带)",
    md.TYPE_11_SERIAL_3_1: "飞机带单",
    md.TYPE_12_SERIAL_3_2: "飞机带对",
    md.TYPE_13_4_2: "四带二单",
    md.TYPE_14_4_22: "四带二对",
    md.TYPE_15_WRONG: "非法牌型",
}


def format_cards_text(cards):
    if not cards:
        return "不出 / 过"
    sorted_cards = sorted(cards)
    return " ".join(ENV_TO_STR.get(c, str(c)) for c in sorted_cards)


def describe_move(cards):
    if not cards:
        return "不出 / 过"
    sorted_cards = sorted(cards)
    info = md.get_move_type(sorted_cards)
    mtype = info.get("type", md.TYPE_15_WRONG)
    type_name = MOVE_TYPE_NAMES.get(mtype, "牌型")
    if mtype == md.TYPE_5_KING_BOMB:
        return "王炸 (小王 大王)"
    return f"{type_name} · {format_cards_text(sorted_cards)}"


def get_legal_actions(hand_cards, rival_move):
    """Return all legal moves (sorted lists of env card ints) for hand_cards against rival_move."""
    hand = sorted(hand_cards)
    rival_move = sorted(rival_move) if rival_move else []
    mg = MovesGener(hand)

    rival_type = md.get_move_type(rival_move)
    rival_move_type = rival_type["type"]
    rival_move_len = rival_type.get("len", 1)
    moves = []

    if rival_move_type == md.TYPE_0_PASS:
        moves = mg.gen_moves()
    elif rival_move_type == md.TYPE_1_SINGLE:
        moves = ms.filter_type_1_single(mg.gen_type_1_single(), rival_move)
    elif rival_move_type == md.TYPE_2_PAIR:
        moves = ms.filter_type_2_pair(mg.gen_type_2_pair(), rival_move)
    elif rival_move_type == md.TYPE_3_TRIPLE:
        moves = ms.filter_type_3_triple(mg.gen_type_3_triple(), rival_move)
    elif rival_move_type == md.TYPE_4_BOMB:
        moves = ms.filter_type_4_bomb(
            mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), rival_move
        )
    elif rival_move_type == md.TYPE_5_KING_BOMB:
        moves = []
    elif rival_move_type == md.TYPE_6_3_1:
        moves = ms.filter_type_6_3_1(mg.gen_type_6_3_1(), rival_move)
    elif rival_move_type == md.TYPE_7_3_2:
        moves = ms.filter_type_7_3_2(mg.gen_type_7_3_2(), rival_move)
    elif rival_move_type == md.TYPE_8_SERIAL_SINGLE:
        moves = ms.filter_type_8_serial_single(
            mg.gen_type_8_serial_single(repeat_num=rival_move_len), rival_move
        )
    elif rival_move_type == md.TYPE_9_SERIAL_PAIR:
        moves = ms.filter_type_9_serial_pair(
            mg.gen_type_9_serial_pair(repeat_num=rival_move_len), rival_move
        )
    elif rival_move_type == md.TYPE_10_SERIAL_TRIPLE:
        moves = ms.filter_type_10_serial_triple(
            mg.gen_type_10_serial_triple(repeat_num=rival_move_len), rival_move
        )
    elif rival_move_type == md.TYPE_11_SERIAL_3_1:
        moves = ms.filter_type_11_serial_3_1(
            mg.gen_type_11_serial_3_1(repeat_num=rival_move_len), rival_move
        )
    elif rival_move_type == md.TYPE_12_SERIAL_3_2:
        moves = ms.filter_type_12_serial_3_2(
            mg.gen_type_12_serial_3_2(repeat_num=rival_move_len), rival_move
        )
    elif rival_move_type == md.TYPE_13_4_2:
        moves = ms.filter_type_13_4_2(mg.gen_type_13_4_2(), rival_move)
    elif rival_move_type == md.TYPE_14_4_22:
        moves = ms.filter_type_14_4_22(mg.gen_type_14_4_22(), rival_move)

    if rival_move_type not in (md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB):
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    if len(rival_move) != 0:
        moves = moves + [[]]

    dedup = []
    seen = set()
    for m in moves:
        sm = sorted(m)
        key = tuple(sm)
        if key not in seen:
            seen.add(key)
            dedup.append(sm)
    return dedup


def can_beat_move(move, rival_move):
    """Validate whether `move` is a legal DouDizhu combination and beats `rival_move`."""
    move = sorted(move) if move else []
    rival_move = sorted(rival_move) if rival_move else []

    if not move:
        if not rival_move:
            return False, "当前你是首出，不能选择「不出 / 过」"
        return True, "不出 / 过"

    m_info = md.get_move_type(move)
    m_type = m_info["type"]
    if m_type == md.TYPE_15_WRONG:
        return False, "这不是合法的斗地主牌型"

    if not rival_move:
        return True, describe_move(move)

    r_info = md.get_move_type(rival_move)
    r_type = r_info["type"]

    if m_type == md.TYPE_5_KING_BOMB:
        return True, describe_move(move)
    if r_type == md.TYPE_5_KING_BOMB:
        return False, "对方出了王炸，任何牌都压不过"
    if m_type == md.TYPE_4_BOMB:
        if r_type != md.TYPE_4_BOMB:
            return True, describe_move(move)
        if m_info["rank"] > r_info["rank"]:
            return True, describe_move(move)
        return False, "炸弹点数必须大于对方的炸弹"

    if m_type != r_type:
        return False, f"牌型不匹配（需要 {MOVE_TYPE_NAMES.get(r_type, '同牌型')} 或炸弹）"

    if m_info.get("len", 1) != r_info.get("len", 1):
        return False, "顺子/连对/飞机长度必须与上家一致"

    if m_info["rank"] > r_info["rank"]:
        return True, describe_move(move)
    return False, "点数必须大于上家出的牌"


class DouZeroEngine:
    def __init__(self):
        self.models = {}
        self.lock = threading.Lock()
        self._load_all()

    def _load_single(self, model_set, position):
        path = BASELINES_DIR / model_set / f"{position}.ckpt"
        if not path.exists():
            return None
        net = model_dict[position]()
        state = net.state_dict()
        pretrained = torch.load(str(path), map_location="cpu", weights_only=False)
        pretrained = {k: v for k, v in pretrained.items() if k in state}
        state.update(pretrained)
        net.load_state_dict(state)
        net.eval()
        return net

    def _load_all(self):
        for mset in ["douzero_WP", "douzero_ADP", "sl"]:
            self.models[mset] = {}
            for pos in POSITIONS:
                net = self._load_single(mset, pos)
                if net is not None:
                    self.models[mset][pos] = net
        print("[DouZeroEngine] Models loaded:", {k: list(v.keys()) for k, v in self.models.items()})

    def build_infoset(self, payload):
        position = payload["position"]
        hand_cards = sorted(int(c) for c in payload["hand_cards"])
        action_seq = [[int(c) for c in a] for a in payload.get("action_seq", [])]

        # Determine rival_move (last non-pass move unless two consecutive passes)
        rival_move = []
        if len(action_seq) >= 1:
            if len(action_seq[-1]) > 0:
                rival_move = sorted(action_seq[-1])
            elif len(action_seq) >= 2 and len(action_seq[-2]) > 0:
                rival_move = sorted(action_seq[-2])

        # Override rival_move explicitly if provided (e.g. mid-game or custom endgame)
        if payload.get("override_last_move") is not None and len(action_seq) == 0:
            rival_move = sorted(int(c) for c in payload["override_last_move"])

        legal_actions = get_legal_actions(hand_cards, rival_move)

        played_cards = {
            pos: sorted(int(c) for c in payload.get("played_cards", {}).get(pos, []))
            for pos in POSITIONS
        }
        last_move_dict = {
            pos: sorted(int(c) for c in payload.get("last_move_dict", {}).get(pos, []))
            for pos in POSITIONS
        }

        # Compute other_hand_cards: either provided directly, or remaining cards in 54-card deck
        if payload.get("other_hand_cards") is not None:
            other_hand_cards = sorted(int(c) for c in payload["other_hand_cards"])
        else:
            counter = Counter(FULL_DECK)
            for c in hand_cards:
                if counter[c] > 0:
                    counter[c] -= 1
            for pos in POSITIONS:
                for c in played_cards[pos]:
                    if counter[c] > 0:
                        counter[c] -= 1
            other_hand_cards = []
            for c in sorted(counter.keys()):
                other_hand_cards.extend([c] * counter[c])

        # Clamp num_cards_left_dict to DouZero's one-hot bounds
        raw_left = payload.get("num_cards_left_dict", {})
        num_left = {
            "landlord": max(1, min(20, int(raw_left.get("landlord", 20)))),
            "landlord_up": max(1, min(17, int(raw_left.get("landlord_up", 17)))),
            "landlord_down": max(1, min(17, int(raw_left.get("landlord_down", 17)))),
        }
        num_left[position] = max(
            1, min(20 if position == "landlord" else 17, len(hand_cards))
        )

        # Last two moves formatted the same way as GameEnv.get_last_two_moves()
        last_two = [[], []]
        for mv in action_seq[-2:]:
            last_two.insert(0, mv)
            last_two = last_two[:2]
        if len(action_seq) == 0 and rival_move:
            last_two = [rival_move, []]

        three_landlord_cards = sorted(int(c) for c in payload.get("three_landlord_cards", []))
        bomb_num = max(0, min(14, int(payload.get("bomb_num", 0))))
        last_pid = payload.get("last_pid", "landlord")

        infoset = InfoSet(position)
        infoset.player_hand_cards = hand_cards
        infoset.other_hand_cards = other_hand_cards
        infoset.legal_actions = legal_actions
        infoset.num_cards_left_dict = num_left
        infoset.three_landlord_cards = three_landlord_cards
        infoset.card_play_action_seq = action_seq if action_seq else ([rival_move] if rival_move else [])
        infoset.last_move = rival_move
        infoset.last_two_moves = last_two
        infoset.last_move_dict = last_move_dict
        infoset.played_cards = played_cards
        infoset.last_pid = last_pid
        infoset.bomb_num = bomb_num
        infoset.all_handcards = {}
        return infoset

    def evaluate_actions(self, payload, sort_by="wp", top_k=12):
        infoset = self.build_infoset(payload)
        position = infoset.player_position
        legal_actions = infoset.legal_actions

        if not legal_actions:
            return {
                "num_legal_actions": 0,
                "recommendations": [],
                "overall_wp": None,
                "rival_move": infoset.last_move,
            }

        obs = get_obs(infoset)
        z_batch = torch.from_numpy(obs["z_batch"]).float()
        x_batch = torch.from_numpy(obs["x_batch"]).float()

        with self.lock, torch.no_grad():
            wp_vals = None
            adp_vals = None
            sl_vals = None

            if position in self.models.get("douzero_WP", {}):
                wp_vals = (
                    self.models["douzero_WP"][position]
                    .forward(z_batch, x_batch, return_value=True)["values"]
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
            if position in self.models.get("douzero_ADP", {}):
                adp_vals = (
                    self.models["douzero_ADP"][position]
                    .forward(z_batch, x_batch, return_value=True)["values"]
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
            if sort_by == "sl" and position in self.models.get("sl", {}):
                sl_vals = (
                    self.models["sl"][position]
                    .forward(z_batch, x_batch, return_value=True)["values"]
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

        items = []
        for idx, act in enumerate(legal_actions):
            wp_raw = float(wp_vals[idx]) if wp_vals is not None else 0.0
            # DouZero-WP predicts expected reward in [-1, 1] -> convert to win probability [0, 100]%
            wp_pct = round(max(0.0, min(100.0, (wp_raw + 1.0) * 50.0)), 1)
            adp_val = round(float(adp_vals[idx]), 2) if adp_vals is not None else 0.0
            sl_val = round(float(sl_vals[idx]), 3) if sl_vals is not None else None
            items.append(
                {
                    "cards": act,
                    "display": describe_move(act),
                    "text": format_cards_text(act),
                    "wp": wp_pct,
                    "wp_raw": round(wp_raw, 4),
                    "adp": adp_val,
                    "sl": sl_val,
                    "is_bomb": act in bombs,
                }
            )

        if sort_by == "adp":
            items.sort(key=lambda x: (x["adp"], x["wp"]), reverse=True)
        elif sort_by == "sl" and sl_vals is not None:
            items.sort(key=lambda x: (x["sl"], x["wp"]), reverse=True)
        else:
            items.sort(key=lambda x: (x["wp_raw"], x["adp"]), reverse=True)

        return {
            "num_legal_actions": len(legal_actions),
            "recommendations": items[:top_k],
            "overall_wp": items[0]["wp"] if items else None,
            "overall_adp": items[0]["adp"] if items else None,
            "rival_move": infoset.last_move,
            "other_hand_count": len(infoset.other_hand_cards),
        }


ENGINE = None
MONITOR = None
OVERLAY_PROC = None
OVERLAY_LOCK = threading.Lock()
SERVER_PORT = 8765


def is_overlay_open() -> bool:
    global OVERLAY_PROC
    with OVERLAY_LOCK:
        return OVERLAY_PROC is not None and OVERLAY_PROC.poll() is None


def open_overlay() -> bool:
    global OVERLAY_PROC
    with OVERLAY_LOCK:
        if OVERLAY_PROC is not None and OVERLAY_PROC.poll() is None:
            return True
        script = BASE_DIR / "overlay_hud.py"
        if not script.exists():
            return False
        creationflags = 0x08000000 if os.name == "nt" else 0
        OVERLAY_PROC = subprocess.Popen(
            [sys.executable, str(script), "--port", str(SERVER_PORT)],
            cwd=str(BASE_DIR),
            creationflags=creationflags,
        )
        return True


def close_overlay() -> bool:
    global OVERLAY_PROC
    with OVERLAY_LOCK:
        if OVERLAY_PROC is not None and OVERLAY_PROC.poll() is None:
            try:
                OVERLAY_PROC.terminate()
            except Exception:
                pass
        OVERLAY_PROC = None
        return False


def deal_random_game():
    d = FULL_DECK.copy()
    random.shuffle(d)
    three = sorted(d[17:20])
    return {
        "landlord": sorted(d[:20]),
        "landlord_down": sorted(d[20:37]),
        "landlord_up": sorted(d[37:54]),
        "three_landlord_cards": three,
    }


class RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_bytes):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def _send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]
        if path_only in ("/", "/index.html"):
            self._send_html(HTML_PATH.read_bytes())
        elif path_only == "/api/health":
            self._send_json({"ok": True, "models": list(ENGINE.models.keys())})
        elif path_only == "/api/vision/windows":
            self._send_json({"windows": list_windows(), "presets": list(ROI_PRESETS.keys())})
        elif path_only == "/api/vision/state":
            st = MONITOR.get_state()
            st["overlay_open"] = is_overlay_open()
            self._send_json(st)
        elif path_only == "/api/vision/frame":
            jpg = MONITOR.get_latest_jpeg()
            if jpg is None:
                self.send_error(404, "No frame yet")
            else:
                self._send_bytes(jpg, "image/jpeg")
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json({"error": f"Invalid JSON: {e}"}, status=400)
            return

        try:
            if self.path == "/api/deal":
                self._send_json(deal_random_game())
            elif self.path == "/api/validate_move":
                move = [int(c) for c in payload.get("move", [])]
                rival_move = [int(c) for c in payload.get("rival_move", [])]
                ok, msg = can_beat_move(move, rival_move)
                self._send_json(
                    {
                        "valid": ok,
                        "message": msg,
                        "is_bomb": sorted(move) in bombs,
                        "display": describe_move(move) if ok else "",
                    }
                )
            elif self.path == "/api/analyze":
                sort_by = payload.get("sort_by", "wp")
                top_k = int(payload.get("top_k", 12))
                res = ENGINE.evaluate_actions(payload, sort_by=sort_by, top_k=top_k)
                self._send_json(res)
            elif self.path == "/api/ai_move":
                model_choice = payload.get("model", "wp")
                res = ENGINE.evaluate_actions(payload, sort_by=model_choice, top_k=5)
                best = res["recommendations"][0] if res["recommendations"] else None
                self._send_json({"best": best, "top": res["recommendations"]})
            elif self.path == "/api/vision/start":
                hwnd = int(payload.get("hwnd", 0))
                title = str(payload.get("title", ""))
                sort_by = str(payload.get("sort_by", "wp"))
                MONITOR.start(hwnd=hwnd, title=title, sort_by=sort_by)
                if payload.get("open_overlay", True):
                    open_overlay()
                st = MONITOR.get_state()
                st["overlay_open"] = is_overlay_open()
                self._send_json(st)
            elif self.path == "/api/vision/stop":
                MONITOR.stop()
                if payload.get("close_overlay", False):
                    close_overlay()
                st = MONITOR.get_state()
                st["overlay_open"] = is_overlay_open()
                self._send_json(st)
            elif self.path == "/api/vision/overlay":
                action = str(payload.get("action", "toggle"))
                if action == "open":
                    open_overlay()
                elif action == "close":
                    close_overlay()
                else:
                    if is_overlay_open():
                        close_overlay()
                    else:
                        open_overlay()
                self._send_json({"overlay_open": is_overlay_open()})
            elif self.path == "/api/vision/scan_once":
                hwnd = payload.get("hwnd")
                self._send_json(MONITOR.scan_once(hwnd=int(hwnd) if hwnd is not None else None))
            elif self.path == "/api/vision/rois":
                if payload.get("preset") in ROI_PRESETS and "rois" not in payload:
                    MONITOR.apply_preset(payload["preset"])
                elif isinstance(payload.get("rois"), dict):
                    MONITOR.set_rois(payload["rois"], preset=payload.get("preset", "custom"))
                self._send_json(MONITOR.get_state())
            elif self.path == "/api/vision/reset":
                MONITOR.reset_game(my_pos=payload.get("my_pos"))
                self._send_json(MONITOR.get_state())
            elif self.path == "/api/vision/auto":
                MONITOR.set_auto(enabled=payload.get("enabled"), auto_next=payload.get("auto_next"),
                                 method=payload.get("method"))
                self._send_json(MONITOR.get_state())
            elif self.path == "/api/vision/set_pos":
                if payload.get("my_pos"):
                    MONITOR.set_my_pos(payload["my_pos"])
                if payload.get("sort_by"):
                    with MONITOR.lock:
                        MONITOR.sort_by = payload["sort_by"]
                        MONITOR._recompute_ai_locked()
                self._send_json(MONITOR.get_state())
            else:
                self._send_json({"error": "Unknown endpoint"}, status=404)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send_json({"error": str(e)}, status=500)


def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    global ENGINE, MONITOR, SERVER_PORT
    print("正在加载 DouZero 官方预训练模型 (WP / ADP / SL)...")
    ENGINE = DouZeroEngine()
    print("正在初始化屏幕识牌引擎 (模板识别 + 记牌器校验)...")
    MONITOR = AutoMonitor(lambda: ENGINE)
    host = "0.0.0.0"
    base_port = int(os.environ.get("PORT", "8765"))
    server = None
    port = base_port
    for offset in range(20):
        try:
            port = base_port + offset
            server = ThreadingHTTPServer((host, port), RequestHandler)
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError(f"端口 {base_port}~{base_port+19} 均被占用")
    SERVER_PORT = port
    lan_ip = get_lan_ip()
    url = f"http://127.0.0.1:{port}"
    print(f"\n==================================================")
    print(f"  斗地主 AI 工作台已启动！")
    print(f"  本机打开: {url}")
    print(f"  手机/平板同WiFi打开: http://{lan_ip}:{port}")
    print(f"==================================================\n")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")


if __name__ == "__main__":
    main()
