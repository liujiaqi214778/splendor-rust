# Architecture (`splendor-rust`)

> Related docs: **[ADDING_A_GAME.md](ADDING_A_GAME.md)** · **[PROTOCOL.md](PROTOCOL.md)** · **[MCP.md](MCP.md)** · **[AI Training & MCTS](../training/splendor/README.md)**

## 1. System Overview

The codebase enforces a strict crate separation:

- **`crates/utils`**: Zero-dependency foundational data structures (e.g., stack-allocated `Copy` `InlineVec` in `vec.rs`).
- **`crates/protocol`**: 4-byte length-prefixed UTF-8 JSON framing (`req` / `res` / `evt`), transport-generic over `AsyncRead`/`AsyncWrite` (plaintext TCP or TLS).
- **`crates/engine`**: Pure synchronous, zero-`tokio` game-agnostic traits (`GameMatch` / `GameFactory` / `NeuralState` / `SearchState` / `TrainingGame` / `RnadGame`), 2022 Gumbel AlphaZero MCTS (`gumbel_mcts.rs`, `training.rs`), DeepMind R-NaD (`rnad.rs`), and shared MCTS math utilities (`mcts.rs`).
- **`crates/games/<game>`**: Standalone game rule & AI crates (e.g., `crates/games/splendor` with compile-time static `cards.rs`, `crates/games/holdem`).
- **`crates/server`**: Game-agnostic Tokio async server library (`GameServer`, optional `tokio-rustls` TLS, connection hardening, `lobby/` with injected `GameRegistry`, session tokens & reconnect grace period, per-room `room/`, `ClientHandle`, `bot/` with `BotCatalog`/`BotAgent`, isolated Rayon `ComputePool` in `compute.rs`). Concrete built-in games are wired only in the feature-gated composition root (`crates/server/games.rs`, Cargo feature `builtin-games`, enabled by default for the `boardgame-server` binary).
- **`crates/client-rs`**: Single unified Rust client binary (`boardgame-client`) supporting three modes over the same async `NetworkClient` (plaintext TCP / TLS + 25s active `ping` heartbeat + session token reconnect): interactive CLI with pluggable `GameCliRegistry` (`cli_plugin.rs`), native desktop GUI (`iced`, `--features gui`, pluggable `gui/plugin.rs`), and a game-agnostic stdio MCP server (`rmcp`, `--mcp`).

![System Architecture](assets/architecture.svg)

### Module Dependencies

```mermaid
flowchart TD
    utils["crates/utils (InlineVec, etc.)"]
    proto["crates/protocol"]
    engine["crates/engine (pure sync, no tokio)"]
    splendor["crates/games/splendor"]
    holdem["crates/games/holdem"]
    server["crates/server (+ compute.rs, tls.rs)"]
    client_rs["crates/client-rs (CLI / iced GUI / rmcp MCP)"]
    engine_py["crates/engine-py (PyO3)"]
    train_common["training/common/{utils,model}.py"]
    train_sp["training/splendor"]
    train_hd["training/holdem"]

    splendor --> utils
    splendor --> engine
    holdem --> engine

    server --> proto
    server --> engine
    server -.->|builtin-games| splendor
    server -.->|builtin-games| holdem

    client_rs --> proto

    engine_py --> engine
    engine_py --> splendor
    engine_py --> holdem

    train_sp --> engine_py
    train_sp --> train_common
    train_hd --> engine_py
    train_hd --> train_common
```

---

## 2. Concurrency & Isolation

| Mechanism | File | Why |
|---|---|---|
| **Connection Hardening & Optional TLS** | `crates/server/lib.rs`, `crates/server/tls.rs` | Enforces global & unauthenticated connection `Semaphore` caps, `login_timeout` (10s), `idle_timeout` (90s, paired with client 25s `ping`), per-connection `TokenBucket` rate limits (`ERR_RATE_LIMIT`), and optional `tokio-rustls` TLS (`--tls-cert` / `--tls-key`). |
| **Session Token & Reconnect Grace** | `crates/server/lobby/`, `crates/server/room/` | `auth.login` issues a 256-bit random `session_token`. Unexpected mid-match TCP drops hold the seat for `--reconnect-grace` seconds (default 60s) without forfeiting; reconnecting with the valid token cancels the grace timer, reattaches the socket, and replays `game.state` (impostors are rejected with `AUTH_FAILED`). |
| **Partitioned IO/CPU Threads** | `crates/server/main.rs`, `crates/server/compute.rs` | Physical cores are split via `default_thread_partition` (`io + cpu == N`) so Tokio IO workers and Rayon compute threads never oversubscribe $2\times N$. |
| **Per-Room `Mutex` + Cached Summary** | `crates/server/room/` | Each `Room` owns an isolated `tokio::sync::Mutex` and publishes an immutable `Arc<RoomSummary>` cache; lobby listings read cached summaries without contending with active matches. |
| **Read-Concurrent `LobbyManager`** | `crates/server/lobby/` | Uses a short-lived synchronous `RwLock<LobbyInner>` (never held across `.await`), enforced default pagination, and empty dynamic-room GC. |
| **Bounded Outbound Queue** | `crates/server/session.rs` | Each TCP connection splits into reader/writer tasks backed by a bounded `mpsc::Sender` (`256` frames) with non-blocking `try_send` and immediate slow-consumer eviction via `Notify`. |
| **Synchronous Rule Engine** | `crates/engine/base.rs` | `GameMatch::apply_action` is pure and synchronous (µs-level), so room locks are never held across `.await`. |
| **Bounded `ComputePool`** | `crates/server/compute.rs` | Heavy CPU work (ONNX load + MCTS) runs via `compute.spawn_cpu(...)` with `Semaphore(num_threads)` admission control and cancellation-aware queueing. |
| **Per-Actor Generation-Guarded Tasks** | `crates/server/room/` | Independent per-actor turn timers (`timer_tasks`) and bot tasks (`bot_tasks`) validate unique generation IDs on completion, supporting both sequential and simultaneous-action games without cancelling other pending actors or leaking stale moves. |

---

## 3. Framework-to-Engine API (`crates/engine/base.rs`)

The engine exposes three small traits:

1. **`GameFactory`**: Metadata (`name`, `min_players`, `max_players`, `heuristic_bot_description`), pre-game config parsing, and `create_match(...)`.
2. **`GameMatch`**: Pure synchronous match state machine:
   - Required: `game_name`, `player_order`, `current_actors`, `legal_actions`, `apply_action`, `handle_timeout`, `remove_player`, `get_view`, `is_over`, `get_result`.
   - Optional LLM/heuristic hooks (with safe defaults): `bot_rules_prompt`, `bot_prompt_summary`, `heuristic_pick`.
   - Optional neural search hook: `neural_state(&self) -> Option<Box<dyn NeuralState>>`.
3. **`NeuralState`**: Game-agnostic interface for ONNX + Gumbel MCTS / policy sampling (`obs_dim`, `action_dim`, `encode_obs`, `legal_mask`, `step_action`, `terminal_values`, `action_to_json`, `determinize`, `clone_state`). Any game implementing `NeuralState` automatically works with `OnnxMctsBot` and `gumbel_mcts::run_determinized_gumbel_mcts`.

---

## 4. Game-Agnostic Bot Pipeline (`crates/server/bot/`)

![Bot Pipeline](assets/bot_pipeline.svg)

- **`BotCatalog` & Embedded Model Zoo (`crates/server/bot/`, `model_zoo.rs`, `build.rs`)**: All tracked `models/<game>/*.meta.json` manifests are embedded at compile time via `include_str!` (badged `(built-in)`). Unless `--no-auto-models` is set, startup asynchronously verifies cached built-in `.onnx` weights in `$BOARDGAME_MODELS_DIR` / `~/.cache/boardgame-server/models` (quarantining hash-mismatched files to `*.corrupt.<ts>` and re-downloading atomically via `HF_ENDPOINT`), loads persisted custom models, and probes Ollama once. Client `bot.list` calls are strictly **read-only memory snapshots** (zero disk/network I/O); only the server admin can add (`model add`), pull (`model pull`), remove (`model rm`), or refresh models. ONNX weights load once per file via single-flight `OnceCell` on `ComputePool` and are shared across all rooms via `Arc<OnnxMctsBot>`.
- **`HeuristicBot`**: Uses `GameMatch::heuristic_pick`. Serves as `id=0` (zero-IO fast path) and universal error fallback.
- **`OnnxMctsBot`**: Dynamically reads `[1, obs_dim]` / `[1, action_dim]` from the ONNX graph via pure-Rust `tract-onnx`, checks `NeuralState` compatibility, and runs either `gumbel_mcts::run_determinized_gumbel_mcts` (default, e.g. Splendor) or direct temperature-softmax `"policy_sample"` (e.g. Hold'em R-NaD) on `ComputePool`.
- **`OllamaBot`**: Sends compact `board_summary`, last 6 events, numbered `legal_actions`, and a 1-sentence rolling `last_plan` memo with JSON Schema `format` (`{thought, plan, choice, chat}`). Retries once on out-of-range `choice`, then falls back to `HeuristicBot`.
- **Live Delegation (`game.delegate` / `auto`)**: Attaches an optional `DelegatedBot` to a human `RoomSeat`. The human keeps receiving `game.state` live while the bot plays their turns; `auto off` cancels any in-flight bot task immediately.
- **Empty-Room Cleanup**: When the last human leaves or disconnects (after any active match reconnect grace window expires), active timers and bot tasks are aborted, all bots are cleared, and dynamically created rooms are garbage-collected.

---

## 5. Unified Rust Client & MCP (`crates/client-rs`)

![Client Event Flow](assets/client_event_flow.svg)

- **`NetworkClient` (`crates/client-rs/net.rs`)**: Generic over plaintext `TcpStream` and `tokio-rustls` `TlsStream`, correlates RPC responses via per-request `oneshot` channels, dispatches push events via `mpsc`, and runs an active 25s `ping` heartbeat after login.
- **Game-Agnostic MCP (`crates/client-rs/mcp.rs`)**: Embedded `rmcp` stdio server (`boardgame-client --mcp`) exposing 11 tools. Consumes server-pushed `legal_actions` and `rules_prompt` so desktop AI agents can play any game via `submit_move(choice=<index>)` (see **[MCP.md](MCP.md)**).

---

## 6. Admin Console (`crates/server/lib.rs`)

Available interactively on the server TTY:
- `report [-h | p | b | r | a]` — players, bots (active list + ONNX cache status/warnings + Ollama status), rooms, or full summary (including `ComputePool` active/queued jobs)
- `model <status | pull [all|<name>] [--force] | add --meta <path> | add <game> <path|url> [opts] [desc] | rm <name>>` — inspect, download, register (auto-detecting params/size/dims), or remove ONNX models
- `refresh [force]` — re-verify cached ONNX files (evicting changed/corrupt entries, or all cached plans with `force`) and re-probe Ollama `/api/tags`
- `ollama <args...>` — forwards non-interactive CLI commands (`list`, `ps`, `pull`, `rm`, `show`) with `OLLAMA_HOST` bound to `--ollama-url` (auto-refreshes Ollama list after `pull`/`rm`)
- `lock` / `unlock` / `kick <user...>` / `kickall` / `quit`
