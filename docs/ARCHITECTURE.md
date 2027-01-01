# Architecture (`splendor-rust`)

> Related docs: **[ADDING_A_GAME.md](ADDING_A_GAME.md)** · **[PROTOCOL.md](PROTOCOL.md)** · **[AI Training & MCTS](../training/splendor/README.md)**

## 1. System Overview

The codebase enforces a strict crate separation:

- **`crates/utils`**: Zero-dependency foundational data structures (e.g., stack-allocated `Copy` `InlineVec` in `vec.rs`).
- **`crates/protocol`**: 4-byte length-prefixed UTF-8 JSON framing (`req` / `res` / `evt`).
- **`crates/engine`**: Pure synchronous, zero-`tokio` game-agnostic traits (`GameMatch` / `GameFactory` / `NeuralState` / `SearchState` / `TrainingGame` / `RnadGame`), 2022 Gumbel AlphaZero MCTS (`gumbel_mcts.rs`, `training.rs`), DeepMind R-NaD (`rnad.rs`), and shared MCTS math utilities (`mcts.rs`).
- **`crates/games/<game>`**: Standalone game rule & AI crates (e.g., `crates/games/splendor` with compile-time static `cards.rs`, `crates/games/holdem`).
- **`crates/server`**: Game-agnostic Tokio async server (`LobbyManager`, per-room `Room`, `ClientHandle`, `BotCatalog`, `BotAgent`, isolated Rayon `ComputePool` in `compute.rs`), registering built-in game factories in `lobby.rs`.

![System Architecture](assets/architecture.svg)

### Module Dependencies

```mermaid
flowchart TD
    utils["crates/utils (InlineVec, etc.)"]
    proto["crates/protocol"]
    engine["crates/engine (pure sync, no tokio)"]
    splendor["crates/games/splendor"]
    holdem["crates/games/holdem"]
    server["crates/server (+ compute.rs)"]
    client_rs["crates/client-rs (CLI / iced GUI)"]
    engine_py["crates/engine-py (PyO3)"]
    train_common["training/common/{utils,model}.py"]
    train_sp["training/splendor"]
    train_hd["training/holdem"]
    py_proto["client-py/protocol"]
    py_client["client-py/client (CLI / MCP)"]

    splendor --> utils
    splendor --> engine
    holdem --> engine

    server --> proto
    server --> engine
    server --> splendor
    server --> holdem

    client_rs --> proto

    engine_py --> engine
    engine_py --> splendor
    engine_py --> holdem

    train_sp --> engine_py
    train_sp --> train_common
    train_hd --> engine_py
    train_hd --> train_common

    py_client --> py_proto
```

---

## 2. Concurrency & Isolation

| Mechanism | File | Why |
|---|---|---|
| **Partitioned IO/CPU Threads** | `crates/server/main.rs`, `crates/server/compute.rs` | Physical cores are split via `default_thread_partition` (`io + cpu == N`) so Tokio IO workers and Rayon compute threads never oversubscribe $2\times N$. |
| **Per-Room `Mutex` + Cached Summary** | `crates/server/room.rs` | Each `Room` owns an isolated `tokio::sync::Mutex` and publishes an immutable `Arc<RoomSummary>` cache; lobby listings read cached summaries without contending with active matches. |
| **Read-Concurrent `LobbyManager`** | `crates/server/lobby.rs` | Uses a short-lived synchronous `RwLock<LobbyInner>` (never held across `.await`), enforced default pagination, and empty dynamic-room GC. |
| **Bounded Outbound Queue** | `crates/server/session.rs` | Each TCP connection splits into reader/writer tasks backed by a bounded `mpsc::Sender` (`256` frames) with non-blocking `try_send` and immediate slow-consumer eviction via `Notify`. |
| **Synchronous Rule Engine** | `crates/engine/base.rs` | `GameMatch::apply_action` is pure and synchronous (µs-level), so room locks are never held across `.await`. |
| **Bounded `ComputePool`** | `crates/server/compute.rs` | Heavy CPU work (ONNX load + MCTS) runs via `compute.spawn_cpu(...)` with `Semaphore(num_threads)` admission control and cancellation-aware queueing. |
| **Per-Actor Generation-Guarded Tasks** | `crates/server/room.rs` | Independent per-actor turn timers (`timer_tasks`) and bot tasks (`bot_tasks`) validate unique generation IDs on completion, supporting both sequential and simultaneous-action games without cancelling other pending actors or leaking stale moves. |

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

## 4. Game-Agnostic Bot Pipeline (`crates/server/bot.rs`)

![Bot Pipeline](assets/bot_pipeline.svg)

- **`BotCatalog`** warms up once on startup (offloaded directory scan + Ollama `GET /api/tags`) and refreshes explicitly via admin commands (`refresh [force]`, `report b`, or post-`ollama pull/rm`). ONNX weights load once per file via single-flight `OnceCell` on `ComputePool` and are shared across all rooms via `Arc<OnnxMctsBot>`, with file-fingerprint invalidation on refresh. Client-facing `bot.list` returns only `{id, name, description}` — backend status is admin-only (`report b`).
- **`HeuristicBot`**: Uses `GameMatch::heuristic_pick`. Serves as `id=0` (zero-IO fast path) and universal error fallback.
- **`OnnxMctsBot`**: Dynamically reads `[1, obs_dim]` / `[1, action_dim]` from the ONNX graph via pure-Rust `tract-onnx`, checks `NeuralState` compatibility, and runs either `gumbel_mcts::run_determinized_gumbel_mcts` (default, e.g. Splendor) or direct temperature-softmax `"policy_sample"` (e.g. Hold'em R-NaD) on `ComputePool`.
- **`OllamaBot`**: Sends compact `board_summary`, last 6 events, numbered `legal_actions`, and a 1-sentence rolling `last_plan` memo with JSON Schema `format` (`{thought, plan, choice, chat}`). Retries once on out-of-range `choice`, then falls back to `HeuristicBot`.
- **Live Delegation (`game.delegate` / `auto`)**: Attaches an optional `DelegatedBot` to a human `RoomSeat`. The human keeps receiving `game.state` live while the bot plays their turns; `auto off` cancels any in-flight bot task immediately.
- **Empty-Room Cleanup**: When the last human leaves or disconnects, active timers and bot tasks are aborted, all bots are cleared, and dynamically created rooms are garbage-collected.

---

## 5. Admin Console (`crates/server/lib.rs`)

Available interactively on the server TTY:
- `report [-h | p | b | r | a]` — players, bots (live ONNX + Ollama status), rooms, or full summary (including `ComputePool` active/queued jobs)
- `refresh [force]` — re-scan `models/<game>/*.onnx` (evicting changed/deleted weights, or all cached plans with `force`) and re-probe Ollama `/api/tags`
- `ollama <args...>` — forwards non-interactive CLI commands (`list`, `ps`, `pull`, `rm`, `show`) with `OLLAMA_HOST` bound to `--ollama-url` (auto-refreshes catalog after `pull`/`rm`)
- `lock` / `unlock` / `kick <user...>` / `kickall` / `quit`
