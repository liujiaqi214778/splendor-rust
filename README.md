**English** | [简体中文](docs/README.zh-CN.md)

# Splendor Rust

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Protocol](https://img.shields.io/badge/Protocol-TCP%2FJSON%20v2.0-green.svg)](docs/PROTOCOL.md)
[![AI](https://img.shields.io/badge/AI-Gumbel%20AlphaZero%20%2B%20Transformer%20%2B%20ONNX-purple.svg)](training/splendor/README.md)

A minimal, high-concurrency board game framework and AI lab built in **Rust (Tokio + Rayon + `tract-onnx`)** and **PyTorch**. Built to teach three things clearly:

1. **Async Server Framework (`crates/server`)**: Game-agnostic TCP/TLS JSON server with connection hardening, session-token reconnect, per-room `Mutex` isolation, bounded write queues, per-actor turn timers (sequential & simultaneous), spectator/seat management, and lock-free bot dispatch (MCTS & direct policy sampling).
2. **Pure Game Engine & Games (`crates/engine`, `crates/games/{splendor,holdem}`)**: Game-agnostic `GameMatch` / `GameFactory` traits, **Gumbel AlphaZero (`gumbel_mcts.rs`)**, **R-NaD (`rnad.rs`)**, plus official 2–4P **Splendor** and 2–10P **No-Limit Texas Hold'em** crates.
3. **Unified Rust Client (`crates/client-rs`) & RL Lab (`crates/engine-py`, `training/{splendor,holdem}/`)**: One Rust client binary for Terminal CLI, native `iced` GUI, and game-agnostic `rmcp` MCP stdio server; PyO3 `boardgame_engine_py` glue driving batched Gumbel AlphaZero & DeepMind R-NaD exported to ONNX for pure-Rust `tract-onnx` serving.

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
| **[PROTOCOL.md](docs/PROTOCOL.md)** · **[TLS.md](docs/TLS.md)** · **[cli-cmd.md](docs/cli-cmd.md)** | Wire protocol v2.0, TLS certificate setup, server flags, admin console, and CLI commands |
| **[Ollama Guide](LLM/Ollama/README.md)** · **[MCP Guide](docs/MCP.md)** | Local LLM bots via Ollama and game-agnostic desktop AI agents (`boardgame-client --mcp`) |

---

## Quick Start

### 1. Start the Server

```bash
# Plaintext TCP (local dev; auto-verifies/caches built-in ONNX models into ~/.cache/boardgame-server/models)
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104

# Skip startup ONNX downloads & Ollama probing (manage models strictly via admin `model` / `ollama` commands)
cargo run --release -p boardgame-server -- --no-auto-models

# Optional TLS + custom reconnect grace window (see docs/TLS.md)
cargo run --release -p boardgame-server -- --host 0.0.0.0 --port 26104 \
  --tls-cert cert.pem --tls-key key.pem --reconnect-grace 60
```

Built-in `.meta.json` manifests are embedded directly into `boardgame-server` at compile time. Unless `--no-auto-models` is passed, the server verifies cached built-in ONNX models on startup (quarantining corrupt files and re-downloading missing/corrupt weights, respecting `HF_ENDPOINT` and `--models-dir` / `BOARDGAME_MODELS_DIR`) and probes local Ollama once. Clients' `bot.list` calls are strictly read-only against the in-memory registry; only the server admin can add, pull, refresh, or remove models.

### 2. Connect a Client (CLI / GUI / MCP)

```bash
# Rust Terminal CLI (add `--tls` / `--tls-ca cert.pem` for TLS, `--token <tok>` to resume a match)
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice

# Native iced desktop GUI
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui

# Game-agnostic MCP stdio server for desktop AI agents (see docs/MCP.md)
cargo run --release -p boardgame-client -- --mcp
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

## ONNX Model Zoo

Pre-trained Splendor ONNX weights are hosted on Hugging Face: **[liujiaqi0724/splendor-models](https://huggingface.co/liujiaqi0724/splendor-models)** (metadata & SHA-256 checksums tracked alongside weights under [`models/splendor/`](models/splendor/)).

| Model | Game / Mode | Params | Size | Eval (`vs Strong1Ply` / Elo) |
|---|---|---:|---:|---|
| `splendor_az_p2_8m_3h` | Splendor 2P · Gumbel AZ (8M, 3h) | 8.27M | 31 MB | **98.4%** · EstElo **1762** |
| `splendor_az_p2_8m` | Splendor 2P · Gumbel AZ (8M) | 8.27M | 31 MB | 95.3% · EstElo 1385 |
| `splendor_az_p2_3m` | Splendor 2P · Gumbel AZ (3M) | 3.00M | 11 MB | 81.0% · EstElo 1252 |
| `splendor_az_p2_1m` | Splendor 2P · Gumbel AZ (1M, M5) | 0.96M | 3.7 MB | 73.4% · EstElo 1177 |
| `splendor_ppo_2` / `splendor_ppo_4` | Splendor 2P / 4P · Legacy PPO | 0.82M | 3.2 MB | 73.5% / 72.5% |

```bash
# Built-in models auto-sync into ~/.cache/boardgame-server/models on server startup
# (set HF_ENDPOINT=https://hf-mirror.com if needed, or manage via admin `model status|pull|add|rm`).
# You can also pre-download into ./models/<game>/ with the standalone stdlib script:
python3 models/download.py --list
python3 models/download.py --verify
python3 models/download.py splendor_az_p2_8m_3h
```

---

## Verification

```bash
cargo clippy --workspace --all-targets
cargo check -p boardgame-client --features gui
cargo test --workspace
```

## License

**[MIT License](LICENSE)**. Unofficial open-source implementation for learning; *Splendor* trademarks belong to Space Cowboys / Asmodee.
