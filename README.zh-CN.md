[English](README.md) | **简体中文**

# Splendor Rust — 多语言联机桌游框架（Rust 服务端 + Rust/Python 双客户端 + 本地 Ollama / MCP Bot）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB.svg)](client-py/pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](PROTOCOL.md)
[![MCP](https://img.shields.io/badge/AI%20Agent-MCP%20%2B%20Ollama-purple.svg)](client-py/MCP_README.md)

基于 **Rust（Tokio + Rayon + Serde）** 重构的高并发联机桌游服务端与游戏引擎框架，内置完整官方规则的 **《璀璨宝石（Splendor）》**，支持服务端托管的内置/本地 Ollama 大模型 Bot，并为未来重计算游戏（如 MCTS + ONNX）预留独立线程池卸载 API（`ComputePool`）。

客户端提供两种完全互通的版本（共享 v2.0 TCP/JSON 协议）：
- **Rust 客户端（`crates/client-rs`）**：默认零依赖单二进制纯命令行客户端；编译时指定 `--features gui` 可启用基于 **`iced`** 的原生桌面 GUI（运行时加 `--gui`）；
- **Python 瘦客户端（`client-py/`）**：独立复用的 Python 客户端，支持默认命令模式（`--mode cli`）、可交互全屏 **Textual TUI** 模式（`--tui`），以及标准 **MCP Server**（`boardgame-mcp`）。

> **《璀璨宝石》规则与棋盘图解**见 **[crates/engine/src/splendor/README.zh-CN.md](crates/engine/src/splendor/README.zh-CN.md)**（[English](crates/engine/src/splendor/README.md)）；架构设计与 Bot 托管原理见 **[ARCHITECTURE.md](ARCHITECTURE.md)**；通信协议见 **[PROTOCOL.md](PROTOCOL.md)**；扩展新游戏开发指南见 **[ADDING_A_GAME.md](ADDING_A_GAME.md)**。

---

## 快速开始

### 1. 服务端启动 Ollama（可选：用于房间内直接添加本地大模型 Bot）

若只需内置启发式 Bot（`id = 0`）或纯真人联机，可跳过此步。若想在房间里用 `bot add` 添加本地大模型 Bot，请先启动 Ollama 并拉取至少一个模型（详细安装命令见 [LLM/Ollama/README.md](LLM/Ollama/README.md)）：

```bash
# 终端 A：启动本地 Ollama 服务（默认监听 http://127.0.0.1:11434）
OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" ollama serve

# 拉取一个本地模型（16 GB 统一内存推荐 qwen3:8b 或 qwen2.5:7b）
ollama pull qwen3:8b
```

### 2. 编译与启动 Rust 服务端

```bash
# 编译整个 Rust Workspace（同时产出 boardgame-server 与 boardgame-client）
cargo build --release

# 启动服务端（默认监听 127.0.0.1:26104，自动扫描本机 http://127.0.0.1:11434 已部署的 Ollama 模型）
cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104
# 或直接运行单文件二进制：
./target/release/boardgame-server --host 127.0.0.1 --port 26104 --rooms 4
```

可选参数：
- `--host` / `--port`：监听地址与端口（默认 `127.0.0.1:26104`，局域网联机用 `0.0.0.0`）
- `--rooms`：启动时预创建的默认房间数（默认 `4`）
- `--turn-timeout`：全局覆盖默认回合时限（秒，默认 `0` 无限制）
- `--cpu-threads`：指定给重计算游戏使用的独立 `ComputePool` 线程数
- `--ollama-url`：Ollama HTTP 服务地址（默认 `http://127.0.0.1:11434`，所有服务端模型发现与推理请求均走该地址）
- `--ollama-timeout`：Ollama Bot 单步推理超时时间（秒，默认 `30`，超时自动降级启发式选招）

服务端启动后，可在当前终端直接使用管理员命令（无需另开终端）：
- `report` / `report -h`：查看 `report` 子命令帮助
  - `report p` / `report player`：查看在线玩家与连接统计
  - `report b` / `report bot`：查看 Ollama 后端在线状态与已发现的 Bot 模型列表
  - `report r` / `report room`：查看所有房间状态、座位（含 `[BOT:model]`）与对局信息
  - `report a` / `report all`：输出完整综合报告
- `ollama <list|ps|pull <model>|rm <model>|show <model>>`：直接管理模型（自动绑定 `--ollama-url`）
- `lock` / `unlock` / `kick <user...>` / `kickall` / `quit`

### 3. 启动客户端（Rust CLI 与 Python CLI/TUI 可混合同房联机）

**方式 A：Rust 客户端（默认纯命令行，可选编译 `iced` 原生桌面 GUI）**
```bash
# 纯命令行编译（默认不编入任何 GUI 依赖，单文件极简快速）：
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice

# 原生桌面 GUI 编译（通过 `--features gui` 开启，启动时加 `--gui`）：
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui
# 也可省略 `--name`，启动后在登录窗口填写服务器与昵称：
cargo run -p boardgame-client --features gui -- --gui
```

**方式 B：Python 瘦客户端（支持 Textual 可交互 TUI）**
```bash
cd client-py
uv sync
# 纯命令模式：
uv run client.py --host 127.0.0.1 --port 26104 --name bob
# 可交互 Textual TUI 模式：
uv run client.py --host 127.0.0.1 --port 26104 --name bob --tui
```

### 4. 在房间内直接添加 Bot 陪玩（无需关心后端类型）

进房前或进房后，随时查看服务端当前可用的全部 Bot（包含内置 `0: heuristic` 与自动发现的本地 Ollama 模型 `1..N`）：

```text
[Lobby | alice] > bot list          # 查看服务端可用模型列表 (<ID, BOT NAME, DESCRIPTION>)
[Lobby | alice] > cd 0              # 进入 0 号房
[Room #0 | alice (WAITING)] > bot add 1       # 按 ID 加入模型 Bot（也可写 bot add qwen3:8b 或 bot add 0）
[Room #0 | alice (WAITING)] > ready           # Bot 默认已准备，人类点 ready 立刻开局！
```

> 在 Textual TUI 模式（`--tui`）的等待房间面板里，也可以直接点击 **`List Bots`** / **`+ Add Bot`** / **`- Rm Bot`** 按钮操作。

### 5. 用桌面 AI Agent（MCP）陪玩

无需手动启动 MCP Server（由桌面 AI 客户端按配置自动拉起）。

1. **配置 MCP（仅需配置一次）**：在桌面 AI 客户端（Antigravity `~/.gemini/config/mcp_config.json`、Claude Desktop 或 Cursor）的 MCP 配置中添加：
   ```json
   {
     "mcpServers": {
       "splendor-boardgame": {
         "command": "<path/to/splendor-rust>/client-py/.venv/bin/boardgame-mcp",
         "args": []
       }
     }
   }
   ```
   刷新 MCP Servers 列表（若未显示则重启客户端）。
2. **启动游戏服务端，你自己进 0 号房并准备**。
3. **在桌面 AI 客户端新开一个对话，直接发送指令开打**：
   > 调用 `splendor-boardgame` 工具连接 `127.0.0.1:26104`，以 `AI_Bot` 加入 `0` 号房并准备，然后循环调用 `wait_for_turn` 和 `submit_move` 陪我下完一整局《璀璨宝石》（可偶尔用 `send_chat` 互动），结束后调用 `leave_and_disconnect`。

---

## 常用命令（Rust CLI 与 Python CLI 完全一致）

> 提示：**任意命令都支持 `<cmd> -h`**（如 `bot -h`、`set -h`、`take -h`、`cd -h`）查看该命令的详细用法与示例。

- **大厅 / 房间**：
  - `refresh` / `ls` — 刷新在线玩家与房间列表
  - `create [game]` — 创建并加入新房间（默认 `Splendor`）
  - `join` / `cd <room_id>` — 加入等待中的房间（`cd ..` 返回大厅）
  - `info [room_id]` — 查看房间座位、Bot、设置与准备状态
  - `set [timeout 60 | timeout off | target_score 15]` — 查看或修改开局前房间参数
  - `bot list` — 查看服务端自动发现的可用 Bot 列表（`<id, bot_name>`）
  - `bot add <id|name>` — 向当前等待房间添加 Bot（自动准备）
  - `bot rm [bot_name]` — 移除指定 Bot（省略名字则移除最后一个 Bot）
  - `ready` — 切换准备状态
  - `leave` / `quit` — 离开当前房间或退出对局
  - `chat <msg>` / `send <user> <msg>` — 房间/大厅聊天与私聊
  - `help` / `exit` — 查看命令总览 / 断开退出
- **《璀璨宝石》对局**（完整规则、棋盘图解与命令手册见 [Splendor 玩法说明](crates/engine/src/splendor/README.zh-CN.md)）：
  - `take/t <colors>`、`buy/b <tier> <slot>`、`reserve/u <tier> [slot]`、`redeem/r [1-3]`、`discard/d <colors>`、`noble/n <idx>`、`pass/p`、`auto <id|name|off>`（对局中实时托管/取消托管）、`board`、`leave/quit`

---

## 运行测试

```bash
# 1. 运行全部 Rust 单元测试与异步服务端集成测试（含 Mock Ollama HTTP 发现/重试/微上下文测试）
cargo test

# 2. 运行 Python Textual TUI / CLI / MCP <-> Rust Server 跨语言端到端联机测试
cargo build -p boardgame-server
cd client-py && uv run pytest -v
```

---

## 开发计划（Roadmap）

- [ ] **训练类 AlphaZero 专用桌游 AI 模型（`MCTS + Self-Play RL/DL + ONNX`）并接入 Bot 体系**
  - 设计标准盘面张量编码，直接复用 `GameMatch::legal_actions` 作为策略/价值网络（Policy + Value Network）的合法动作掩码（Action Mask）。
  - 搭建自博弈强化学习训练管线（PUCT 蒙特卡洛树搜索 + PyTorch 神经网络迭代训练），导出量化后的 **ONNX** 轻量模型权重。
  - 在 `crates/server` 中实现 `OnnxMctsBot`（实现统一 `BotAgent` trait），将 MCTS 搜索与 ONNX Runtime（`ort`）推理卸载到 `ComputePool`（Rayon 独立线程池），不阻塞网络协程，并通过 `BotCatalog` 透明接入 `bot list` / `bot add`。
- [x] **原生 Rust 桌面端 GUI 客户端（`boardgame-client --features gui`）**
  - 基于 **`iced`** 实现编译期可选的原生桌面 GUI（`--features gui` 编译、`--gui` 启动；默认编译保持零 GUI 依赖的纯 CLI 单二进制）。
  - 支持暗金风格 Splendor 棋盘、宝石银行点选、可买发展卡高亮、等待房间 Bot 管理、实时战报与聊天。
  - *后续精修*：SVG 宝石图标、发牌/拿币过渡动画与对局回放器。

---

## License & 免责声明

本项目代码基于 **[MIT License](LICENSE)** 开源。

> **免责声明**：本项目为非官方实现，仅用于个人技术学习与联机桌游框架演示。*Splendor（璀璨宝石）* 商标、规则与原始游戏设计版权归其原版权方（Space Cowboys / Asmodee）所有。
