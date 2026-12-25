# `client-py/` — 独立复用的 Python 瘦客户端（CLI + Textual TUI）

本目录是完全独立的 Python 客户端（由 `uv` + Python 3.14 管理），仅包含 `protocol/` 与 `client/`，**不含服务端和游戏规则代码**，可直接连接 Rust `boardgame-server`（支持纯命令行模式与 Textual 可交互全屏 TUI 模式）。

## 使用方式

```bash
cd client-py
uv sync

# 默认纯命令模式连接 Rust 服务端
uv run client.py --host 127.0.0.1 --port 26104 --name alice

# 可交互 Textual TUI 模式连接 Rust 服务端
uv run client.py --host 127.0.0.1 --port 26104 --name alice --tui
```

## 跨语言联机集成测试

在仓库根目录先执行 `cargo build`，再运行：

```bash
cd client-py
uv run pytest -v
```

## MCP Server 模式（让桌面 AI 客户端直接连入玩游戏）

本目录已内置标准 MCP Server（`boardgame-mcp`），配置方法与对战步骤详见 **[MCP_README.md](MCP_README.md)**。
