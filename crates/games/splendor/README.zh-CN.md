[English](README.md) | **简体中文**

# 《璀璨宝石（Splendor）》规则、状态机与命令

![Splendor Visual Reference](../../../docs/assets/splendor_gui_concept.jpg)

---

## 1. 官方规则速览

- **目标**：任意玩家回合末达到 `winning_score`（默认 `15` 分，可设 `5–30`）即进入 **最后一轮（Final Round）**，确保所有玩家回合数相同。总分最高者胜，同分时 **已购发展卡更少者胜**。
- **开局配置**：

| 人数 | 基础宝石（`W/U/G/R/B`） | 黄金（`Y`） | 贵族 | 场上发展卡 |
| :---: | :---: | :---: | :---: | :---: |
| **2 人** | 各 4 枚 | 5 | 3 张 | 1/2/3 级各 4 张 |
| **3 人** | 各 5 枚 | 5 | 4 张 | 1/2/3 级各 4 张 |
| **4 人** | 各 7 枚 | 5 | 5 张 | 1/2/3 级各 4 张 |

- **主阶段行动（四选一）**：
  1. **拿 3 枚不同颜色宝石**（银行不足 3 色时拿取所有剩余颜色；受 10 枚上限约束）。
  2. **拿 2 枚同色宝石**（需银行该色 `>= 4` 且当前筹码 `<= 8`）。
  3. **保留 1 张牌（+1 黄金）**：明牌或盲扣 1–3 级牌库顶（最多保留 3 张，盲扣牌对他人隐藏）。
  4. **购买 1 张牌**：场上明牌或保留牌；已购卡牌提供永久折扣，差额可用黄金（`Y`）1:1 抵扣。
- **回合末子阶段**：
  - `DISCARD_GEMS`：筹码超过 10 枚时弃至 10 枚。
  - `CHOOSE_NOBLE`：仅按永久卡牌加成判定贵族拜访（每回合最多 1 位；满足 1 位自动领取，满足 `>= 2` 位自选）。

![Splendor Turn State Machine](../../../docs/assets/splendor_turn_flow.svg)

---

## 2. 颜色代码与对局命令

| 标记 | 输入简写 | 宝石 |
| :---: | :---: | :--- |
| `W` / `U` / `G` / `R` / `B` | `w` / `u` / `g` / `r` / `b` | 白 / 蓝 / 绿 / 红 / 黑 |
| `Y` | `y` / `gold` | 黄金万能币（不可直接 `take`） |

> 所有命令均支持 `<cmd> -h` 查看帮助。

| 命令 | 简写 | 示例 | 说明 |
| :--- | :---: | :--- | :--- |
| `take <colors...>` | `t` | `t w u g` / `t r r` | 拿取 3 异色或 2 同色基础宝石 |
| `buy <tier> <slot>` | `b` | `b 2 1` | 购买场上明牌（`tier` 1–3，`slot` 1–4） |
| `reserve <tier> [slot]` | `u` | `u 3 2` / `u 2` | 保留明牌或盲扣牌库顶 + 1 黄金 |
| `redeem [1-3]` | `r` | `r 1` | 购买保留牌 `R1`–`R3`（默认 `1`） |
| `discard <colors...>` | `d` | `d r y` | 弃回多余筹码（`DISCARD_GEMS`） |
| `noble <idx>` | `n` | `n 2` | 选择拜访贵族（`CHOOSE_NOBLE`） |
| `pass` / `board` / `auto` | `p` | `auto 1` / `auto off` | 跳过、重绘棋盘或开关对局托管 |

开局前房间设置：`set timeout <sec|off>` · `set target_score <5-30>`。

---

## 3. 引擎源码结构

| 文件 | 职责 |
| :--- | :--- |
| [`cards.json`](../../../docs/assets/splendor/cards.json) | 编译期内嵌的 90 张标准发展卡（40/30/20）与 10 张贵族卡 |
| [`models.rs`](models.rs) | `Card`、`Noble`、`PlayerState`、`SplendorState`、`SplendorMove`、`compute_payment` |
| [`rules.rs`](rules.rs) | 单一真源纯规则（`apply_move`）与 72 维合法动作掩码（`legal_mask_with_perm`） |
| [`lib.rs`](lib.rs) | `SplendorFactory` 与 `SplendorMatch`（`GameMatch` JSON 适配、事件、暗牌脱敏） |
| [`encoding.rs`](encoding.rs) | 541 维编码器、72 动作表、5! 颜色对称、胜负收益、`determinize` 与 `NeuralState` |
| [`bots.rs`](bots.rs) | 内置 0-ply、1-ply 与 Heuristic-MCTS 基线 |
| [`training.rs`](training.rs) | 通用 Gumbel AlphaZero 的 `SearchState` & `TrainingGame` 接入 |
