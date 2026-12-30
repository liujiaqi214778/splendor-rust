[English](../README.md) | **简体中文**

# Splendor Rust

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](../Cargo.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](PROTOCOL.md)
[![AI](https://img.shields.io/badge/AI-Gumbel%20AlphaZero%20%2B%20Transformer%20%2B%20ONNX-purple.svg)](../training/splendor/README.md)

基于 **Rust（Tokio + Rayon + `tract-onnx`）** 与 **PyTorch** 构建的简洁联机桌游框架与强化学习实验项目，聚焦三个核心主题：

1. **异步服务端框架（`crates/server`）**：完全游戏无关的 TCP/JSON 服务端、房间级 `Mutex` 隔离、无阻塞写队列、回合计时器、观战/座位管理与无锁 Bot 调度（支持 MCTS 与直采混合策略）。
2. **纯逻辑游戏引擎与游戏库（`crates/engine`、`crates/games/{splendor,holdem}`）**：纯同步 `GameMatch` / `GameFactory` Trait、通用 **Gumbel AlphaZero**（`gumbel_mcts.rs`）与 **R-NaD**（`rnad.rs`），以及独立的 2–4 人 **《璀璨宝石》** 与 2–10 人 **德州扑克** crate。
3. **强化学习训练与推理（`crates/engine-py`、`training/{splendor,holdem}/`）**：共用 `boardgame_engine_py` PyO3 胶水层驱动批量 **Gumbel AlphaZero**（璀璨宝石）与 **DeepMind R-NaD**（德州扑克），导出 ONNX 后由纯 Rust `tract-onnx` 直接推理。

![Architecture](assets/architecture.svg)

---

## 文档导航

| 文档 | 内容 |
|---|---|
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | 服务端架构、并发模型、`GameMatch` / `NeuralState` 接口与无锁 Bot 管线 |
| **[《璀璨宝石》指南](../crates/games/splendor/README.zh-CN.md)**（[English](../crates/games/splendor/README.md)） | 官方 2–4 人规则、回合状态机与对局命令 |
| **[德州扑克指南](../crates/games/holdem/README.zh-CN.md)**（[English](../crates/games/holdem/README.md)） | 2–10 人无限注德州扑克规则、边池机制与对局命令 |
| **[璀璨宝石 AI（Gumbel AZ）](../training/splendor/README.md)** · **[德州扑克 AI（R-NaD）](../training/holdem/README.md)** | 从零自博弈 Gumbel AlphaZero 与 DeepMind R-NaD 训练、ONNX 导出与基准测试 |
| **[ADDING_A_GAME.md](ADDING_A_GAME.md)** | 接入新游戏的极简清单（规则 + 可选 ONNX/MCTS） |
| **[PROTOCOL.md](PROTOCOL.md)** · **[cli-cmd.md](cli-cmd.md)** | v2.0 通信协议、服务端参数、管理员控制台与客户端命令 |
| **[Ollama 指南](../LLM/Ollama/README.md)** · **[MCP 指南](../client-py/MCP_README.md)** | 本地 Ollama 大模型 Bot 与桌面 AI Agent（MCP）接入 |

---

## ONNX 模型库（Model Zoo）

预训练 Splendor ONNX 权重托管在 Hugging Face：**[liujiaqi0724/splendor-models](https://huggingface.co/liujiaqi0724/splendor-models)**（元数据与 SHA-256 校验信息保存在 [`models/splendor/`](../models/splendor/)）。

| 模型 | 游戏 / 算法 | 参数量 | 体积 | 基准表现（`vs Strong1Ply` / Elo） |
|---|---|---:|---:|---|
| `splendor_az_p2_8m_3h` | 璀璨宝石 2P · Gumbel AZ (8M, 3h) | 8.27M | 31 MB | **98.4%** · EstElo **1762** |
| `splendor_az_p2_8m` | 璀璨宝石 2P · Gumbel AZ (8M) | 8.27M | 31 MB | 95.3% · EstElo 1385 |
| `splendor_az_p2_3m` | 璀璨宝石 2P · Gumbel AZ (3M) | 3.00M | 11 MB | 81.0% · EstElo 1252 |
| `splendor_az_p2_1m` | 璀璨宝石 2P · Gumbel AZ (1M, M5) | 0.96M | 3.7 MB | 73.4% · EstElo 1177 |
| `splendor_ppo_2` / `splendor_ppo_4` | 璀璨宝石 2P / 4P · 旧版 PPO | 0.82M | 3.2 MB | 73.5% / 72.5% |

```bash
# 一键下载全部模型到 models/（纯 Python 标准库，零额外依赖）：
python3 models/download.py

# 查看清单或只下载指定模型（国内可加 HF_ENDPOINT=https://hf-mirror.com 加速）：
python3 models/download.py --list
python3 models/download.py splendor_az_p2_8m_3h
```

---

## 快速开始

### 1. 启动服务端

```bash
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104
```

启动时自动发现内置 `heuristic`、`models/<game>/*.onnx` 本地神经网络模型（`splendor_ppo_2`、`splendor_ppo_4`、`splendor_az_*`）及运行中的本地 Ollama 模型。

### 2. 启动客户端

```bash
# Rust CLI（加 `--features gui -- --gui` 启动原生 iced 桌面端）
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice

# Python CLI
cd client-py && uv sync
uv run client.py --host 127.0.0.1 --port 26104 --name bob
```

### 3. 挑战训练好的神经网络 + MCTS Bot

```text
[Lobby | alice] > bot list               # 0: heuristic, 1: splendor_ppo_2, 2: splendor_ppo_4
[Lobby | alice] > cd 0                   # 进入 0 号房（默认进入观众席）
[Room #0 | SPECTATING] > cd 1            # 落座 1 号位（cd 0 退回观众席）
[Room #0 | Seat 1 | WAITING] > bot add 1 # 加入 splendor_ppo_2（自动准备）
[Room #0 | Seat 1 | WAITING] > ready     # 开局
[Splendor | YOUR TURN] > t w u g         # 拿取宝石（对局中可随时 `auto 1` 托管）
```

---

## 运行测试

```bash
cargo test --workspace
cargo build -p boardgame-server && cd client-py && uv run pytest -v
```

## License

**[MIT License](../LICENSE)**。本项目为非官方学习实现，*Splendor（璀璨宝石）* 商标归 Space Cowboys / Asmodee 所有。
