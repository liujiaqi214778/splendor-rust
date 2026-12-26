**English** | [简体中文](README.zh-CN.md)

# Splendor Rust — Polyglot Online Board Game Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB.svg)](client-py/pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](PROTOCOL.md)
[![MCP](https://img.shields.io/badge/AI%20Agent-MCP%20%2B%20Ollama-purple.svg)](client-py/MCP_README.md)

A high-concurrency online board game server and pure game engine framework built with **Rust (Tokio + Rayon + Serde)**, featuring the complete official rules of **Splendor**, server-hosted built-in & local Ollama LLM bots, and a dedicated CPU thread-pool offload API (`ComputePool`) for compute-heavy games (such as future MCTS + ONNX bots).

Two fully interoperable clients share the same v2.0 TCP/JSON wire protocol:
- **Rust Client (`crates/client-rs`)**: zero-dependency single-binary pure CLI by default; opt-in native desktop GUI powered by **`iced`** via `--features gui` + `--gui`;
- **Python Thin Client (`client-py/`)**: standalone reusable Python client supporting CLI mode (`--mode cli`), interactive full-screen **Textual TUI** mode (`--tui`), and a standard **MCP Server** (`boardgame-mcp`).

> See **[Splendor Rules & Board Guide](crates/engine/src/splendor/README.md)** ([中文版](crates/engine/src/splendor/README.zh-CN.md)) for full gameplay rules; **[ARCHITECTURE.md](ARCHITECTURE.md)** for architecture, bot hosting, and `ComputePool` design; **[PROTOCOL.md](PROTOCOL.md)** for the wire protocol; **[ADDING_A_GAME.md](ADDING_A_GAME.md)** for adding new board games; **[CONTRIBUTING.md](CONTRIBUTING.md)** for contribution guidelines; and **[CHANGELOG.md](CHANGELOG.md)** for release history.

---

## Quick Start

### 1. Start Ollama on the Server (Optional: for Local LLM Bots)

Skip this step if you only need the built-in heuristic bot (`id = 0`) or human-vs-human play. To enable local LLM bots via `bot add`, start Ollama and pull at least one model (see [LLM/Ollama/README.md](LLM/Ollama/README.md) for full setup instructions):

```bash
# Terminal A: start local Ollama server (listens on http://127.0.0.1:11434 by default)
OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" ollama serve

# Pull a local model (qwen3:8b or qwen2.5:7b recommended for 16 GB unified memory)
ollama pull qwen3:8b
```

### 2. Build & Start the Rust Server

```bash
# Build the entire Rust workspace (produces both boardgame-server and boardgame-client)
cargo build --release

# Start the server (listens on 127.0.0.1:26104, auto-discovers models from http://127.0.0.1:11434)
cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104
# Or run the standalone binary directly:
./target/release/boardgame-server --host 127.0.0.1 --port 26104 --rooms 4
```

Optional flags:
- `--host` / `--port`: bind address & port (default `127.0.0.1:26104`; use `0.0.0.0` for LAN play)
- `--rooms`: number of pre-created rooms on startup (default `4`)
- `--turn-timeout`: global default turn timeout in seconds (default `0` = unlimited)
- `--cpu-threads`: worker thread count for `ComputePool`
- `--ollama-url`: Ollama HTTP server URL (default `http://127.0.0.1:11434`; all server-side model discovery and inference go through this URL)
- `--ollama-timeout`: per-move Ollama inference timeout in seconds (default `30`; falls back to heuristic on timeout)

Interactive Server Admin Console commands (run directly in the server terminal):
- `report` / `report -h`: show `report` subcommand help
  - `report p` / `report player`: online players & connection stats
  - `report b` / `report bot`: Ollama backend status & discovered bot models
  - `report r` / `report room`: room statuses, seats (with `[BOT:model]`), and active games
  - `report a` / `report all`: full combined server report
- `ollama <list|ps|pull <model>|rm <model>|show <model>>`: manage models directly (auto-bound to `--ollama-url`)
- `lock` / `unlock` / `kick <user...>` / `kickall` / `quit`

### 3. Start a Client (Rust CLI & Python CLI/TUI Can Play in the Same Room)

**Option A: Rust Client (Pure CLI by default, or opt-in Native `iced` Desktop GUI)**
```bash
# Pure CLI build (default: tiny binary, no GUI dependencies compiled):
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice

# Native desktop GUI build (compile with `--features gui`, launch with `--gui`):
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui
# Or omit `--name` to enter host/port/username in the Login window:
cargo run -p boardgame-client --features gui -- --gui
```

**Option B: Python Thin Client (CLI + Interactive Textual TUI)**
```bash
cd client-py
uv sync
# Pure CLI mode:
uv run client.py --host 127.0.0.1 --port 26104 --name bob
# Interactive Textual TUI mode:
uv run client.py --host 127.0.0.1 --port 26104 --name bob --tui
```

### 4. Add Server-Hosted Bots in Any Waiting Room

List available server models (built-in `0: heuristic` + auto-discovered models `1..N`) and add them by ID or name:

```text
[Lobby | alice] > bot list                    # View available models (<ID, BOT NAME, DESCRIPTION>)
[Lobby | alice] > cd 0                        # Enter Room #0
[Room #0 | alice (WAITING)] > bot add 1       # Add bot by ID (or `bot add qwen3:8b`, `bot add 0`)
[Room #0 | alice (WAITING)] > ready           # Bots are auto-ready; match starts immediately!
```

> In Textual TUI mode (`--tui`), you can also use the **`List Bots`**, **`+ Add Bot`**, and **`- Rm Bot`** buttons directly in the waiting room pane.

### 5. Play Against a Desktop AI Agent (MCP)

No need to launch the MCP server manually—your desktop AI client spawns it automatically over stdio (see [client-py/MCP_README.md](client-py/MCP_README.md) for details):

1. **Configure MCP (one-time setup)** in your desktop AI client (Antigravity `~/.gemini/config/mcp_config.json`, Claude Desktop, or Cursor):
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
   Refresh your MCP Servers list (or restart the client).
2. **Start the Rust server, join Room #0, and mark yourself ready**.
3. **Send a prompt to your desktop AI client**:
   > Use the `splendor-boardgame` MCP tools to connect to `127.0.0.1:26104` as `AI_Bot`, join Room #0, and ready up. Loop `wait_for_turn` and `submit_move` to play a full game of Splendor with me (chat occasionally with `send_chat`), and call `leave_and_disconnect` when finished.

---

## Common Commands (Identical in Rust CLI & Python CLI)

> Tip: **Every command supports `<cmd> -h`** (e.g. `bot -h`, `set -h`, `take -h`, `cd -h`) for detailed usage and examples.

- **Lobby / Room**:
  - `refresh` / `ls` — refresh online players and room list
  - `create [game]` — create and join a new room (default `Splendor`)
  - `join` / `cd <room_id>` — join a waiting room (`cd ..` returns to lobby)
  - `info [room_id]` — show room seats, bots, settings, and ready states
  - `set [timeout 60 | timeout off | target_score 15]` — inspect or update pre-game room settings
  - `bot list` — list available bot models (`<id, bot_name, description>`)
  - `bot add <id|name>` — add a bot to the current waiting room (auto-ready)
  - `bot rm [bot_name]` — remove a bot (omitting name removes the last bot)
  - `ready` — toggle ready state
  - `leave` / `quit` — leave the current room or forfeit the active match
  - `chat <msg>` / `send <user> <msg>` — room/lobby chat and private whisper
  - `help` / `exit` — command overview / disconnect and quit
- **Splendor Gameplay** (see [full rules, board diagram & commands](crates/engine/src/splendor/README.md)):
  - `take/t <colors>`, `buy/b <tier> <slot>`, `reserve/u <tier> [slot]`, `redeem/r [1-3]`, `discard/d <colors>`, `noble/n <idx>`, `pass/p`, `auto <id|name|off>` (live bot delegation / auto-play), `board`, `leave/quit`

---

## Running Tests

```bash
# 1. Run all Rust unit & async server integration tests (including mock Ollama discovery/retry/micro-context)
cargo test

# 2. Run Python Textual TUI / CLI / MCP <-> Rust Server cross-language E2E tests
cargo build -p boardgame-server
cd client-py && uv run pytest -v
```

---

## Roadmap

- [ ] **AlphaZero-Style Dedicated AI Bot (`MCTS + Self-Play RL/DL + ONNX`)**
  - Encode canonical game states as fixed-shape tensors and reuse `GameMatch::legal_actions` as the Policy/Value network's legal action mask.
  - Build a self-play reinforcement learning pipeline (PUCT Monte Carlo Tree Search + PyTorch Policy/Value network training) and export quantized **ONNX** models.
  - Integrate an `OnnxMctsBot` implementing `BotAgent` in `crates/server`, running tree search and ONNX Runtime (`ort`) inference offloaded onto `ComputePool` (Rayon) so it slots cleanly into `bot list` / `bot add` with zero Tokio blocking.
- [x] **Native Rust Desktop GUI Client (`boardgame-client --features gui`)**
  - Implemented opt-in native desktop GUI powered by **`iced`** (compile with `--features gui`, launch with `--gui`; default build stays pure CLI with zero GUI dependencies).
  - Features dark-velvet & brushed-gold Splendor board UI, clickable gem bank, affordable-card highlights, room/bot management, live event feed, and chat.
  - *Next polish*: SVG jewel artwork, animated card deal/token transitions, and match replay viewer.

---

## License & Disclaimer

This project is licensed under the **[MIT License](LICENSE)**.

> **Disclaimer**: This is an unofficial open-source implementation created for personal learning and multiplayer board game framework demonstration. *Splendor* trademarks, rules, and original game design belong to Space Cowboys / Asmodee.
