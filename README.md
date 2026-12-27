**English** | [简体中文](docs/README.zh-CN.md)

# Splendor Rust

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](docs/PROTOCOL.md)
[![AI](https://img.shields.io/badge/AI-Gumbel%20AlphaZero%20%2B%20Transformer%20%2B%20ONNX-purple.svg)](training/splendor/README.md)

A minimal, high-concurrency board game framework and AI lab built in **Rust (Tokio + Rayon + `tract-onnx`)** and **PyTorch**. Built to teach three things clearly:

1. **Async Server Framework (`crates/server`)**: Game-agnostic TCP/JSON server, per-room `Mutex` isolation, non-blocking write queues, turn timers, spectator/seat management, and lock-free bot dispatch (MCTS & direct policy sampling).
2. **Pure Game Engine & Games (`crates/engine`, `crates/games/{splendor,holdem}`)**: Game-agnostic `GameMatch` / `GameFactory` traits, **Gumbel AlphaZero (`gumbel_mcts.rs`)**, **R-NaD (`rnad.rs`)**, plus official 2–4P **Splendor** and 2–10P **No-Limit Texas Hold'em** crates.
3. **RL Training & Serving (`crates/engine-py`, `training/{splendor,holdem}/`)**: Shared `boardgame_engine_py` PyO3 glue driving batched **Gumbel AlphaZero** (Splendor) and **DeepMind R-NaD** (Texas Hold'em), exported to ONNX for pure-Rust `tract-onnx` serving.

![Architecture](docs/assets/architecture.svg)

---

## Documentation

| Doc | Scope |
|---|---|
| **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Server framework, concurrency, `GameMatch` / `NeuralState` API, and lock-free bot pipeline |
| **[Splendor Guide](crates/games/splendor/README.md)** ([中文](crates/games/splendor/README.zh-CN.md)) | Official 2–4P Splendor rules, turn state machine, and in-game commands |
| **[Texas Hold'em Guide](crates/games/holdem/README.md)** ([中文](crates/games/holdem/README.zh-CN.md)) | 2–10P No-Limit Texas Hold'em rules, side pots, and in-game commands |
| **[Splendor AI (Gumbel AZ)](training/splendor/README.md)** · **[Hold'em AI (R-NaD)](training/holdem/README.md)** | From-scratch Gumbel AlphaZero (`1m`/`3m`/`8m`) & DeepMind R-NaD, ONNX export & benchmarks |
| **[ADDING_A_GAME.md](docs/ADDING_A_GAME.md)** | Minimal checklist to plug in a new board game (rules + optional ONNX/MCTS) |
| **[PROTOCOL.md](docs/PROTOCOL.md)** · **[cli-cmd.md](docs/cli-cmd.md)** | Wire protocol v2.0, server flags, admin console, and CLI commands |
| **[Ollama Guide](LLM/Ollama/README.md)** · **[MCP Guide](client-py/MCP_README.md)** | Local LLM bots via Ollama and desktop AI agents via MCP |

---

## Quick Start

### 1. Start the Server

```bash
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104
```

Auto-discovers built-in `heuristic`, local `models/*.onnx` neural bots (`splendor_ppo_2`, `splendor_ppo_4`), and any running local Ollama models.

### 2. Connect a Client

```bash
# Rust CLI (or add `--features gui -- --gui` for native iced GUI)
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui

# Python CLI
cd client-py && uv sync
uv run client.py --host 127.0.0.1 --port 26104 --name bob
```

### 3. Play Against a Trained Neural+MCTS Bot

```text
[Lobby | alice] > bot list               # 0: heuristic, 1: splendor_ppo_2, 2: splendor_ppo_4
[Lobby | alice] > cd 0                   # Enter Room #0 (spectator area)
[Room #0 | SPECTATING] > cd 1            # Take Seat #1 (cd 0 returns to spectators)
[Room #0 | Seat 1 | WAITING] > bot add 1 # Add splendor_ppo_2 (auto-ready)
[Room #0 | Seat 1 | WAITING] > ready     # Start match
[Splendor | YOUR TURN] > t w u g         # Take gems (or `auto 1` to delegate live)
```

---

## Verification

```bash
cargo test --workspace
cargo build -p boardgame-server && cd client-py && uv run pytest -v
```

## License

**[MIT License](LICENSE)**. Unofficial open-source implementation for learning; *Splendor* trademarks belong to Space Cowboys / Asmodee.
