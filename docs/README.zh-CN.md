[English](../README.md) | **简体中文**

# Splendor Rust

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](../Cargo.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](PROTOCOL.md)
[![AI](https://img.shields.io/badge/AI-Gumbel%20AlphaZero%20%2B%20Transformer%20%2B%20ONNX-purple.svg)](../training/splendor/README.md)

基于 **Rust（Tokio + Rayon + `tract-onnx`）** 与 **PyTorch** 构建的简洁联机桌游框架与强化学习实验项目，聚焦三个核心主题：

1. **异步服务端框架（`crates/server`）**：完全游戏无关的 TCP/TLS JSON 服务端，内置连接级防护与限流、Session Token 鉴权与断线重连宽限、房间级 `Mutex` 隔离、有界写队列、支持同时/回合制行动的计时器、观战/座位管理与无锁 Bot 调度。
2. **纯逻辑游戏引擎与游戏库（`crates/engine`、`crates/games/{splendor,holdem}`）**：纯同步 `GameMatch` / `GameFactory` Trait、通用 **Gumbel AlphaZero**（`gumbel_mcts.rs`）与 **R-NaD**（`rnad.rs`），以及独立的 2–4 人 **《璀璨宝石》** 与 2–10 人 **德州扑克** crate。
3. **统一 Rust 客户端（`crates/client-rs`）与强化学习训练推理（`crates/engine-py`、`training/{splendor,holdem}/`）**：单一 Rust 二进制覆盖终端 CLI、原生 `iced` 桌面 GUI 与游戏无关 `rmcp` MCP 服务；PyO3 胶水层驱动批量 Gumbel AlphaZero 与 DeepMind R-NaD 训练，导出 ONNX 后由纯 Rust `tract-onnx` 直接推理。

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
| **[PROTOCOL.md](PROTOCOL.md)** · **[TLS.md](TLS.md)** · **[cli-cmd.md](cli-cmd.md)** | v2.0 通信协议、TLS 证书配置、服务端参数、管理员控制台与客户端命令 |
| **[Ollama 指南](../LLM/Ollama/README.md)** · **[MCP 指南](MCP.md)** | 本地 Ollama 大模型 Bot 与游戏无关的 Rust MCP 服务（`boardgame-client --mcp`） |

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
# 服务端启动时会自动校验/下载内置 ONNX 模型到 ~/.cache/boardgame-server/models
# （国内可设 HF_ENDPOINT=https://hf-mirror.com，也可用服务端管理员命令 `model status|pull|add|rm` 管理）。
# 如需在源码目录单独预下载到 ./models/<game>/，仍可使用零依赖脚本：
python3 models/download.py --list
python3 models/download.py splendor_az_p2_8m_3h
```

---

## 快速开始

### 1. 启动服务端

```bash
# 明文 TCP（本地开发；启动时自动校验/下载内置 ONNX 到 ~/.cache/boardgame-server/models 并探测一次 Ollama）
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104

# 禁用启动自动拉取/探测（纯由管理员通过 `model` / `ollama` / `refresh` 命令管理）
cargo run --release -p boardgame-server -- --no-auto-models

# 可选 TLS 加密 + 自定义断线重连宽限（详见 docs/TLS.md）
cargo run --release -p boardgame-server -- --host 0.0.0.0 --port 26104 \
  --tls-cert cert.pem --tls-key key.pem --reconnect-grace 60
```

所有官方 `models/<game>/*.meta.json` 已在编译期静态嵌入服务端二进制并标记 `(built-in)`；启动时后台检查缓存 SHA-256（损坏自动改名隔离并重下，失败记入管理员告警）。客户端 `bot.list` 严格只读内存列表，不触发磁盘扫描或 Ollama 探测。

### 2. 启动客户端（CLI / GUI / MCP）

```bash
# Rust 终端 CLI（TLS 可加 `--tls` / `--tls-ca cert.pem`，断线续连可加 `--token <tok>`）
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice

# 原生 iced 桌面 GUI
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui

# 游戏无关的 MCP stdio 服务（供桌面 AI Agent 接入，详见 docs/MCP.md）
cargo run --release -p boardgame-client -- --mcp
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
cargo clippy --workspace --all-targets
cargo check -p boardgame-client --features gui
cargo test --workspace
```

## License

**[MIT License](../LICENSE)**。本项目为非官方学习实现，*Splendor（璀璨宝石）* 商标归 Space Cowboys / Asmodee 所有。
