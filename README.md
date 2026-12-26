**English** | [简体中文](README.zh-CN.md)

# Splendor Rust — Polyglot Online Board Game Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB.svg)](client-py/pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](PROTOCOL.md)
[![AI](https://img.shields.io/badge/AI-ONNX%20%2B%20MCTS%20%2B%20Ollama%20%2B%20MCP-purple.svg)](training/splendor/README.md)

A high-concurrency online board game server and pure game engine built with **Rust (Tokio + Rayon + Serde)**, featuring official 2–4 player **Splendor**, three tiers of server-hosted AI bots (built-in Heuristic, **dedicated Neural ONNX + Determinized MCTS**, and local Ollama LLMs), live in-match bot delegation (`auto`), and interoperable Rust & Python clients.

> **Documentation**:
> - **[CLI Command Reference (Admin & Player)](cli-cmd.md)** — full flags, admin console, lobby, gameplay, and `auto` delegation commands
> - **[Splendor Rules & Board Guide](crates/engine/src/splendor/README.md)** ([中文版](crates/engine/src/splendor/README.zh-CN.md))
> - **[Splendor AI Training Pipeline](training/splendor/README.md)** — BC warm-start + Maskable PPO + PyO3 + ONNX/MCTS benchmarks & citations
> - **[ARCHITECTURE.md](ARCHITECTURE.md)** | **[PROTOCOL.md](PROTOCOL.md)** | **[ADDING_A_GAME.md](ADDING_A_GAME.md)** | **[MCP Guide](client-py/MCP_README.md)**

---

## Key Features

- **Async Rust Server (`crates/server`) & Pure Engine (`crates/engine`)**: Tokio multi-threaded networking, per-room `Mutex` isolation, non-blocking write queues, turn timers, and a dedicated Rayon `ComputePool` for CPU-heavy bot search.
- **Dedicated Neural + MCTS AI (`training/splendor/`, `models/splendor_ppo_{2,4}.onnx`)**:
  - Single-source-of-truth Rust encoder (`541`-dim canonical state, `72`-dim legal action mask, $5!$ color symmetry) exposed to Python via **PyO3 + Rayon** (`crates/engine-py`) for zero train/serve drift.
  - Parameterized 2–4 player training (**BC warm-start + Maskable PPO + Per-Seat PFSP Self-Play + Zero-Mean/Rank Shaping**) using an Entity-Aligned DeepSets Actor-Critic with a 4-seat value vector head.
  - Served natively inside Rust via pure-Rust **`tract-onnx`** + **Determinized PUCT MCTS** (dynamic FPU, prior temperature smoothing, ~44 ms/move, zero C++ deps): **`splendor_ppo_2`** hits **84% win rate** vs. 1-ply in 2P; **`splendor_ppo_4`** hits **74% win rate** vs. 3× 1-ply (baseline 25%) in 4P.
- **Spectator Mode & Numbered Seats**: Entering any room (`cd <room_id>`) lands in the spectator area (even for live `PLAYING` matches with blind-reserved cards hidden); sit in Seat `1–4` via `cd 1..4` (or GUI `Sit Here`), return to spectators via `cd 0`, or launch Bot-vs-Bot exhibition matches to watch.
- **Local LLM Bots & Desktop AI Agents**: Auto-discovers local **Ollama** models (`--ollama-url`, see [LLM/Ollama/README.md](LLM/Ollama/README.md)) and ships a stdio **MCP Server** (`boardgame-mcp`) for desktop AI agents.
- **Interoperable Clients (Wire Protocol v2.0)**:
  - **Rust Client (`crates/client-rs`)**: zero-dependency CLI by default; opt-in native desktop GUI powered by **`iced`** (`--features gui -- --gui`).
  - **Python Client (`client-py/`)**: CLI (`--mode cli`), interactive **Textual TUI** (`--tui`), and **MCP Server** (`boardgame-mcp`).

---

## Quick Start

### 1. Start the Rust Server

```bash
cargo build --release
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104
```

*(Auto-discovers built-in `heuristic`, local ONNX models in `models/`, and any running local Ollama models. See [cli-cmd.md](cli-cmd.md) for `--models-dir`, `--mcts-sims`, `--ollama-url`, and admin console commands.)*

### 2. Connect a Client

```bash
# Rust CLI (default) or opt-in native `iced` GUI:
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui

# Python CLI or Textual TUI:
cd client-py && uv sync
uv run client.py --host 127.0.0.1 --port 26104 --name bob --tui
```

### 3. Example Session (Play Against a Trained Neural+MCTS Bot)

```text
[Lobby | alice] > bot list                      # 0: heuristic, 1: splendor_ppo_2, 2: splendor_ppo_4, ...
[Lobby | alice] > cd 0                          # Enter Room #0 (spectator area)
[Room #0 | SPECTATING] > cd 1                   # Take Seat #1 (cd 0 returns to spectators)
[Room #0 | Seat 1 | WAITING] > bot add 1        # Add splendor_ppo_2 (auto-ready)
[Room #0 | Seat 1 | WAITING] > ready            # Start match!
[Splendor | YOUR TURN] > t w u g                # Take gems (or `auto 1` to delegate live)
```

For the complete admin console, lobby, Splendor gameplay, and delegation command reference, see **[cli-cmd.md](cli-cmd.md)**.

---

## Running Tests

```bash
# Rust unit & async server integration tests (incl. ONNX+MCTS & mock Ollama)
cargo test --workspace

# Python CLI / Textual TUI / MCP <-> Rust Server E2E tests
cargo build -p boardgame-server && cd client-py && uv run pytest -v
```

---

## License & Disclaimer

Licensed under the **[MIT License](LICENSE)**.

> **Disclaimer**: Unofficial open-source implementation for learning and multiplayer framework demonstration. *Splendor* trademarks and rules belong to Space Cowboys / Asmodee.
