# Splendor Rust — 多语言联机桌游框架（Rust 服务端 + Rust/Python 双客户端）

基于 **Rust（Tokio + Rayon + Serde）** 重构的高并发联机桌游服务端与游戏引擎框架，内置完整官方规则的 **《璀璨宝石（Splendor）》**，并为未来的重计算游戏（如 AI 搜索/博弈引擎）预留了独立的线程池卸载 API（`ComputePool`）。

客户端提供两种完全互通的版本（共享 v2.0 TCP/JSON 协议）：
- **Rust CLI 客户端（`crates/client-rs`）**：零依赖单二进制纯命令行客户端；
- **Python 瘦客户端（`client-py/`）**：独立复用的 Python 客户端，支持默认命令模式（`--mode cli`）与可交互全屏 **Textual TUI** 模式（`--tui`）。

> 架构设计、重计算线程池 API 与协议细节请参见 **[ARCHITECTURE.md](ARCHITECTURE.md)** 与 **[PROTOCOL.md](PROTOCOL.md)**。

---

## 快速开始

### 1. 编译与启动 Rust 服务端

```bash
# 编译整个 Rust Workspace（同时产出 boardgame-server 与 boardgame-client）
cargo build --release

# 启动服务端（默认监听 127.0.0.1:26104，开局默认不限回合时长）
cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104
# 或直接运行单文件二进制：
./target/release/boardgame-server --host 127.0.0.1 --port 26104 --rooms 4
```

可选参数：
- `--host` / `--port`：监听地址与端口（默认 `127.0.0.1:26104`，局域网联机用 `0.0.0.0`）
- `--rooms`：启动时预创建的默认房间数（默认 `4`）
- `--turn-timeout`：全局覆盖默认回合时限（秒，默认 `0` 无限制）
- `--cpu-threads`：指定给重计算游戏使用的独立 `ComputePool` 线程数

### 2. 启动客户端（Rust CLI 与 Python CLI/TUI 可混合同房联机！）

**方式 A：Rust 纯命令行客户端（单文件免环境）**
```bash
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice
# 或直接运行：./target/release/boardgame-client --host 127.0.0.1 --port 26104 --name alice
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

### 3. 用桌面 AI Agent（MCP）陪玩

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
2. **启动游戏服务端，你自己进 0 号房并准备**：
   ```bash
   # 终端 1：启动 Rust 服务端
   cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104

   # 终端 2：你自己连入 0 号房并点 Ready
   cd client-py && uv run client.py --host 127.0.0.1 --port 26104 --name alice --tui
   ```
3. **在桌面 AI 客户端新开一个对话，直接发送指令开打**：
   > 调用 `splendor-boardgame` 工具连接 `127.0.0.1:26104`，以 `AI_Bot` 加入 `0` 号房并准备，然后循环调用 `wait_for_turn` 和 `submit_move` 陪我下完一整局《璀璨宝石》（可偶尔用 `send_chat` 互动），结束后调用 `leave_and_disconnect`。

---

## 常用命令（Rust CLI 与 Python CLI 完全一致）

- 大厅 / 房间：`refresh` / `ls`、`create [game]`、`join` / `cd <room_id>`、`info [room_id]`、`set [timeout 60 | timeout off | target_score 15]`、`ready`、`leave` / `quit`、`chat <msg>`、`send <user> <msg>`、`exit`
- 《璀璨宝石》对局：`take/t <colors>`、`buy/b <tier> <slot>`、`reserve/u <tier> [slot]`、`redeem/r [1-3]`、`discard/d <colors>`、`noble/n <idx>`、`pass/p`、`board`、`leave/quit`

---

## 运行测试

```bash
# 1. 运行全部 Rust 单元测试与异步服务端集成测试
cargo test

# 2. 运行 Python Textual TUI <-> Rust Server 跨语言端到端联机测试
cargo build -p boardgame-server
cd client-py && uv run pytest -v
```
