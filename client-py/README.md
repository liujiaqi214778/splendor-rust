# `client-py/` — Standalone Reusable Python Thin Client (CLI + Textual TUI + MCP)

This directory contains a completely standalone Python client (managed by `uv` + Python 3.14) comprising only `protocol/` and `client/` — **no server or game rule logic** — connecting directly to the Rust `boardgame-server` in either pure CLI mode or interactive full-screen Textual TUI mode.

## Usage

```bash
cd client-py
uv sync

# Default pure CLI mode against the Rust server
uv run client.py --host 127.0.0.1 --port 26104 --name alice

# Interactive Textual TUI mode against the Rust server
uv run client.py --host 127.0.0.1 --port 26104 --name alice --tui
```

## Cross-Language Integration Tests

Build the Rust server from the repository root (`cargo build`), then run:

```bash
cd client-py
uv run pytest -v
```

## MCP Server Mode (Play with Desktop AI Agents)

This package includes a standard stdio MCP Server (`boardgame-mcp`). See **[MCP_README.md](MCP_README.md)** for configuration and match instructions.
