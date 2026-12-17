# 欢乐斗地主识别 · 开发工具

2026-12-16 重写。识别链路：

| 模块 | 作用 |
|---|---|
| `hlddz_capture.py` | 找游戏窗口，用 PrintWindow 截图（窗口被挡住也能截，最小化不行） |
| `hlddz_glyphs.py` | 牌面字形：局部对比度提墨迹 → 32×32 掩膜 → 最近邻分类（`hlddz_assets/glyphs.npz`） |
| `hlddz_digits.py` | 记牌器 15 格数字、左右家剩牌数（`hlddz_assets/digits.npz`） |
| `hlddz_sprites.py` | 闹钟（轮到谁）和"不出"贴图的模板匹配 |
| `hlddz_vision.py` | 每帧输出 Snapshot：手牌、三家桌面牌、不出、闹钟、剩牌数、记牌器、底牌 |
| `hlddz_tracker.py` | 状态追踪：剩牌数减少 = 有人出牌；出了什么由记牌器差值（对手）/手牌差值（我）确定；桌面读数用来拆分和兜底 |
| `screen_recognizer.py` | AutoMonitor，对接 `web_app.py` / `web_ui.html` / `overlay_hud.py`（接口和 JSON 不变） |
| `hlddz_bid.py` | 叫地主 / 加倍建议：用 douzero_WP 胜率网络抽样估算当地主、当农民的胜率，外加牌型摘要（王、2、A、炸弹、最少几手出完） |

## 自动打

| 模块 | 作用 |
|---|---|
| `hlddz_buttons.py` | 认按钮：叫地主/不叫/抢地主/不抢/加倍/超级加倍/不加倍/出牌/不出/提示/要不起/开始游戏/明牌（白字掩膜模板，`hlddz_assets/buttons.npz`，由 `make_buttons.py` 从 rec5 裁出） |
| `hlddz_input.py` | 点击：默认往游戏窗口发鼠标消息（不动鼠标，窗口被挡也行）；环境变量 `HLDDZ_CLICK=send` 改成真鼠标点击 |
| `hlddz_autoplay.py` | 决策：叫地主/加倍按建议；出牌先选牌，画面上核对抬起的牌和 AI 建议完全一致才点出牌；识别跟不上或选不中时改用游戏的「提示」；明牌从不点 |
| `hlddz_buttons.py` 里的 `ScreenButtonReader` | 局间按钮：继续游戏、星星保护弹窗（星星保护/免广告/返还星星/放弃）。这些是黄底或浅蓝底的深色字，按灰度模板在固定位置附近找（半分辨率 960×540），再查按钮底色，被弹窗压暗的按钮不算。模板 `hlddz_assets/screen_buttons.npz` 由 `make_screen_buttons.py` 从 `_dev\frames\screens` 里的截图裁出 |

开关：网页「🤖 自动打」按钮和「自动开下一局」勾选框；悬浮窗「🤖 自动」和「连打」按钮；或 `POST /api/vision/auto {"enabled": true, "auto_next": false}`。

连打（auto_next）开着时，一局结束后：结算页「继续游戏」出现 2 秒后点；房间里的「开始游戏」也点；星星保护弹窗写着"免广告"就点返还星星，否则点放弃；头衔保护弹窗一律点放弃（用户要求）。同一个按钮点 3 次没反应就停下并在状态里报警。赢了以后的「赢豆暴击 · 分享到群额外赢豆」只点旁边的"放弃"（领取要往微信群里分享，不替用户发）。豆子输光弹出「送你欢乐豆补助」时只认不点（领取要看视频广告），状态显示"欢乐豆不够了"，用户领完后结算页回来就自动接着打。别的弹窗（礼包、充值、闲置太久被请出房间）一律不点。

自动打每出一条 ⚠（选不中改用提示、点不动、豆子不够）都会把当时的画面存到 `_dev\frames\stuck\时分秒_warn.jpg`。`_dev\stuck_watch.py [端口] [分钟] [秒]` 在后台盯着：画面多少秒没变化、⚠ 状态不消、识别报错不消，就存一帧并退出（退出码 2），"豆子不够"算正常暂停。

窗口在后台：截图用 PrintWindow，游戏窗口被别的窗口完全盖住也照常出画面（2026-12-16 实测）；最小化不行。但 19:14 微信小游戏的 GPU 进程重启过一次之后，游戏窗口被盖住时 PrintWindow 只给空白图；以前这时会退回去截屏幕那块区域，读到的是盖在上面的别的窗口。现在 `hlddz_capture` 会先算游戏窗口被挡住多少（`covered_fraction`），挡住超过 30% 就不截屏，报"游戏窗口被别的窗口挡住，而且现在没在刷新画面"，把游戏切到前面一下就恢复。点击是发给窗口的鼠标消息，不需要焦点；后台时点的每一步在日志里带"（窗口在后台）"，方便核对。微信把游戏开成普通窗口（非全屏）后，疑似收到点击会自己跳到前台：每批点击后 0.5 秒内若游戏抢了前台，就用 `hlddz_input.give_focus_back` 切回原来的窗口，次数记在 `auto.focus_back`，第一次会在日志里写"↩ 游戏被点后自己跳到了前台…"。悬浮窗带 WS_EX_NOACTIVATE，点它的按钮、重新打开它都不会抢焦点。

测试：
- `_dev\auto_dryrun.py DIR OUT.jpg [起 止] [--next]`：录像空跑，打印每一步打算点哪里，并把点击位置画在图上；`--next` 打开连打
- `_dev\watch_auto.py [端口] [秒]`：跟着实战打印牌局和自动打日志，出 ⚠ 时存一帧到 `_dev\frames\watch`
- `_dev\frames\rec6`：2026-12-16 新手场两局（一局地主输、一局农民超级加倍赢）+ 闲置被请出房间的弹窗 + 结算页
- `_dev\click_test.py [post|send]`：等到对手回合，把我最小的一张牌点起来再放下，确认游戏认这种点击（不会出牌）

## 实战画面自动保留

监控时会自动把最近 1500 帧有变化的画面存到 `_dev\frames\live`（旧的自动删除）。哪局识别出错，直接回放：

```
.venv\Scripts\python.exe _dev\replay.py _dev\frames\live
```

## 叫地主建议

- `_dev\bid_test.py`：几手典型牌的评估结果和耗时（约 0.3 秒/手）
- `_dev\bid_calib.py SEED N OUT.json`：DouZero 自对弈检验。2026-12-16 跑了 400 副牌：分段看估计值和实际胜率相差约 5 个百分点以内；照建议叫地主平均每局 +0.30 分，总不叫 +0.15，总叫 −0.26（地主输赢按 2 倍算）
- `_dev\bid_replay.py DIR`：把录像喂给监控，看叫地主 / 加倍建议什么时候出现

## 常用命令（在 `E:\素材6\DouZero` 下）

录像（画面有变化才存帧）：

```
.venv\Scripts\python.exe _dev\record.py _dev\frames\recN 1800 6
```

或者让网页服务边跑边录：启动前设环境变量 `HLDDZ_RECORD_DIR=E:\素材6\DouZero\_dev\frames\recN`。

回放测试（打印追踪器记下的每一步；`--no-counter` 模拟没有记牌器道具；`--verbose` 打印每帧读数）：

```
.venv\Scripts\python.exe _dev\replay.py _dev\frames\rec4
.venv\Scripts\python.exe _dev\replay.py _dev\frames\rec4 --no-counter
```

单帧读数：`_dev\read_test.py DIR 帧号,帧号`；带真实 AI 的端到端：`_dev\monitor_test.py DIR 起 止`。

## 回归数据

`_dev/frames/rec2`（3 局：中途接入 1 局 + 农民输 2 局）、`rec3`（农民赢，底牌含大王）、`rec4`（左家地主、托管打完）。
改动识别或追踪逻辑后，四份回放的出牌序列应与改动前一致，且有/无记牌器结果相同。

## 模板重建

- 牌面字形：`harvest.py` → `cluster_labels.json` / `overrides.json` → `label.py build` → `build_protos.py`（每类聚成 16 个代表样本）
- 剩牌数字：`add_badge_samples.py DIR 起 止`（用发牌动画 1→17 的顺序自动标注）
- 闹钟/不出贴图：`make_sprites.py`
