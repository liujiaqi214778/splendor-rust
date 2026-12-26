[English](README.md) | **简体中文**

# Splendor Rust — 多语言联机桌游框架

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB.svg)](client-py/pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](PROTOCOL.md)
[![AI](https://img.shields.io/badge/AI-ONNX%20%2B%20MCTS%20%2B%20Ollama%20%2B%20MCP-purple.svg)](training/splendor/README.md)

基于 **Rust（Tokio + Rayon + Serde）** 构建的高并发联机桌游服务端与游戏引擎框架，内置完整官方 2–4 人规则的 **《璀璨宝石（Splendor）》**，支持三类服务端托管 AI Bot（内置启发式、**专用神经网络 ONNX + Determinized MCTS**、本地 Ollama 大模型）、对局中实时托管（`auto`）以及互通的 Rust / Python 双客户端。

> **文档导航**：
> - **[命令行完整手册（服务端管理 + 玩家指令）](cli-cmd.md)** — 启动参数、管理员控制台、大厅/对局与 `auto` 托管命令
> - **[《璀璨宝石》规则与棋盘图解](crates/engine/src/splendor/README.zh-CN.md)**（[English](crates/engine/src/splendor/README.md)）
> - **[专用 AI 训练管线与论文引用](training/splendor/README.md)** — BC 预热 + Maskable PPO + PyO3 + ONNX/MCTS 实测基准
> - **[架构设计](ARCHITECTURE.md)** | **[通信协议](PROTOCOL.md)** | **[扩展新游戏指南](ADDING_A_GAME.md)** | **[MCP 接入指南](client-py/MCP_README.md)**

---

## 核心特性

- **高并发 Rust 服务端（`crates/server`）与纯逻辑引擎（`crates/engine`）**：Tokio 多线程异步网络、房间级 `Mutex` 锁隔离、无阻塞写队列、回合计时器与独立 Rayon `ComputePool` 重计算卸载池。
- **专用神经网络 + MCTS 对战 AI（`training/splendor/`、`models/splendor_ppo_{2,4}.onnx`）**：
  - 训练与推理共用同一份 Rust 特征编码与合法动作掩码（541 维规范化观测、72 维动作空间、5! 颜色置换对称），通过 **PyO3 + Rayon**（`crates/engine-py`）高速采样，零特征漂移。
  - 支持 2–4 人参数化训练（**BC 预热 + Maskable PPO + 分座位异构 PFSP 自博弈 + 零和排名退火**），采用实体对齐 DeepSets 架构与 4 座位价值向量头。
  - 服务端通过纯 Rust **`tract-onnx`** + **Determinized PUCT MCTS**（动态 FPU + 温度平滑，单步约 44 ms，零 C++ 依赖）原生推理：**`splendor_ppo_2`** 2 人局对 1-ply 胜率 **84%**；**`splendor_ppo_4`** 4 人局对 3× 1-ply 胜率 **74%**（同水平基准 25%）。
- **观战模式与固定编号座位**：`cd <room_id>` 进入任意房间（含进行中的对局，盲扣牌严格隐藏）默认位于观众席；房内 `cd 1..4` 落座/换座（GUI 点击 `Sit Here`），`cd 0` 等其他数字退回观众席；全 Bot 局观众可直接 `ready` 启动观战表演赛。
- **本地大模型与桌面 Agent 接入**：自动发现本地 **Ollama** 模型（见 [LLM/Ollama/README.md](LLM/Ollama/README.md)），并提供标准 stdio **MCP Server**（`boardgame-mcp`）供桌面 AI 客户端联机陪玩。
- **双端互通客户端（v2.0 TCP/JSON 协议）**：
  - **Rust 客户端（`crates/client-rs`）**：默认零依赖纯命令行；可选编译基于 **`iced`** 的原生桌面 GUI（`--features gui -- --gui`）。
  - **Python 客户端（`client-py/`）**：支持纯 CLI（`--mode cli`）、交互式 **Textual TUI**（`--tui`）与 **MCP Server**（`boardgame-mcp`）。

---

## 快速开始

### 1. 启动 Rust 服务端

```bash
cargo build --release
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104
```

*（启动时自动扫描内置 `heuristic`、`models/` 下的本地 ONNX 模型及运行中的 Ollama 模型；更多参数与管理员命令见 [cli-cmd.md](cli-cmd.md)。）*

### 2. 启动客户端

```bash
# Rust 客户端（默认 CLI，或开启原生 `iced` GUI）：
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui

# Python 客户端（CLI 或 Textual TUI）：
cd client-py && uv sync
uv run client.py --host 127.0.0.1 --port 26104 --name bob --tui
```

### 3. 最小联机示例（挑战已训练的神经网络 + MCTS Bot）

```text
[Lobby | alice] > bot list                      # 查看可用模型：0: heuristic, 1: splendor_ppo_2, 2: splendor_ppo_4, ...
[Lobby | alice] > cd 0                          # 进入 0 号房（默认进入观众席）
[Room #0 | SPECTATING] > cd 1                   # 落座 1 号位（cd 0 退回观众席）
[Room #0 | Seat 1 | WAITING] > bot add 1        # 加入 splendor_ppo_2（自动准备）
[Room #0 | Seat 1 | WAITING] > ready            # 立即开局！
[Splendor | YOUR TURN] > t w u g                # 拿取宝石（对局中可随时 `auto 1` 托管观战）
```

完整服务端管理命令、大厅/房间命令、对局命令与托管命令请参阅 **[cli-cmd.md](cli-cmd.md)**。

---

## 运行测试

```bash
# Rust 单元测试与异步服务端集成测试（含 ONNX+MCTS 与 Mock Ollama）
cargo test --workspace

# Python CLI / Textual TUI / MCP <-> Rust Server 跨语言端到端测试
cargo build -p boardgame-server && cd client-py && uv run pytest -v
```

---

## License & 免责声明

本项目基于 **[MIT License](LICENSE)** 开源。

> **免责声明**：本项目为非官方实现，仅用于个人技术学习与联机桌游框架演示。*Splendor（璀璨宝石）* 商标、规则与原始游戏设计版权归 Space Cowboys / Asmodee 所有。
