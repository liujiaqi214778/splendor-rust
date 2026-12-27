[English](README.md) | **简体中文**

# 德州扑克（Texas Hold'em）— 规则、下注与命令

---

## 1. 规则说明（支持 2–10 人）

- **赛制**：无限注德州扑克 SNG / 局数赛（2–10 人）。默认起始筹码 `1000`（盲注 `5/10`，即 100 BB），筹码归零淘汰；打到仅剩 1 人或达到 `max_hands` 时按筹码结算。
- **盲注与行动顺序**：
  - **2 人单挑（Heads-Up）**：庄家位（`BTN`）同时是小盲（`SB`），翻牌前**先**行动，翻牌后**后**行动。
  - **3–10 人桌**：`BTN` 顺时针下家为 `SB`、再下家为 `BB`；翻牌前枪口位（`BB` 下家）先行动，翻牌后 `BTN` 下家先行动。
- **核心下注规则**：
  - **阶段**：`PREFLOP` -> `FLOP`（3 张）-> `TURN`（1 张）-> `RIVER`（1 张）-> `SHOWDOWN`。
  - **最小加注 & 短码全下**：每条街最小加注从 `1 BB` 起并随最大加注增量更新；不足最小加注额的短码 All-in **不**为已行动玩家重新开放加注。
  - **主池/边池 & 奇数筹码**：多人不同筹码 All-in 自动切分主池与多层边池独立比牌，平分余数筹码从 `BTN` 顺时针首位赢家起分配。
  - **隐藏信息隔离**：底牌仅发送给本人，对手与观战者全程不可见，仅在摊牌（Showdown）时公开。

---

## 2. 对局命令

> 所有命令均支持 `<cmd> -h` 查看详细帮助。

| 命令 | 简写 | 示例 | 说明 |
| :--- | :---: | :--- | :--- |
| `fold` | `f` | `f` | 弃牌（若可免费过牌则自动过牌） |
| `check` / `call` | `c` / `x` | `c` | 过牌或跟注当前下注额 |
| `raise <amt>` | `r` / `b` | `r 40` | 下注或加注**至**本街总下注额 `<amt>` |
| `allin` | `a` | `a` | 全下所有剩余筹码 |
| `board` / `auto` | — | `auto 1` / `auto off` | 重绘牌桌或开启/关闭 Bot 托管 |

开局前房间配置：`set timeout <sec|off>` · `set starting_chips <100-100000>` · `set small_blind <1-5000>` · `set max_hands <0-10000>`。

大厅建房：`create TexasHoldem`（支持别名 `create holdem` / `create poker`），或在原生 GUI 大厅点击 **`+ Hold'em`**。

---

## 3. 引擎源码结构

| 文件 | 职责 |
| :--- | :--- |
| [`models.rs`](models.rs) | 牌面（`0..52`）、`Street`、`PlayerSeat`、`HoldemMove`、`SidePot`、`HoldemState` |
| [`eval.rs`](eval.rs) | 纯 Rust `u64` 位运算 5/6/7 张牌力评估器（单次 ~20ns） |
| [`rules.rs`](rules.rs) | 2–10 人盲注、最小加注、短码全下、多层边池、奇数筹码与 SNG 结算 |
| [`encoding.rs`](encoding.rs) | 279 维视角隔离特征编码、8 档离散下注抽象与 `NeuralState` |
| [`bots.rs`](bots.rs) | 内置 Random、CallStation 与 Chen+48次蒙特卡洛胜率 Heuristic 基准 Bot |
| [`training.rs`](training.rs) | 接入通用 DeepMind R-NaD 自博弈框架（`crates/engine/rnad.rs`） |
| [`lib.rs`](lib.rs) | `HoldemFactory` 与 `HoldemMatch`（JSON 动作解析、事件、视角裁剪） |
