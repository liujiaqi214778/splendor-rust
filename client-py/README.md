# `client-py/` — Python Thin Client (CLI, Textual TUI & MCP)

Standalone Python client (`protocol/` + `client/`) with zero game-rule logic, connecting directly to `boardgame-server` over Wire Protocol v2.0.

## Usage

```bash
cd client-py && uv sync
uv run client.py --host 127.0.0.1 --port 26104 --name alice        # CLI
uv run client.py --host 127.0.0.1 --port 26104 --name alice --tui  # Textual TUI
```

## Tests & MCP

```bash
# Build Rust server first (`cargo build -p boardgame-server`)
uv run pytest -v
```

For desktop AI agent play via stdio MCP (`boardgame-mcp`), see **[MCP_README.md](MCP_README.md)**.
