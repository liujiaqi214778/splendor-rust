# Architecture (`splendor-rust`)

> Related docs: **[ADDING_A_GAME.md](ADDING_A_GAME.md)** · **[PROTOCOL.md](PROTOCOL.md)** · **[AI Training & MCTS](../training/splendor/README.md)**

## 1. System Overview

The codebase enforces a strict crate separation:

- **`crates/protocol`**: 4-byte length-prefixed UTF-8 JSON framing (`req` / `res` / `evt`).
- **`crates/engine`**: Pure, 100% game-agnostic engine traits (`GameMatch` / `GameFactory` / `NeuralState` / `SearchState` / `TrainingGame`), Determinized PUCT & Gumbel MCTS (`mcts.rs`, `gumbel_mcts.rs`, `training.rs`), and isolated Rayon `ComputePool`.
- **`crates/games/<game>`**: Standalone game rule & AI crates (e.g., `crates/games/splendor`), with static assets under `docs/assets/<game>/`.
- **`crates/server`**: Game-agnostic Tokio async server (`LobbyManager`, per-room `Room`, `ClientHandle`, `BotCatalog`, `BotAgent`), registering built-in game factories in `lobby.rs`.

![System Architecture](assets/architecture.svg)

---

## 2. Concurrency & Isolation

| Mechanism | File | Why |
|---|---|---|
| **Per-Room `Mutex`** | `crates/server/room.rs` | Each `Room` owns an isolated `tokio::sync::Mutex`. Match updates in Room A never block the lobby or Room B. |
| **Non-Blocking Outbound Queue** | `crates/server/session.rs` | Each TCP connection splits into reader/writer tasks; broadcasts enqueue to `mpsc::UnboundedSender` so slow sockets never stall room locks. |
| **Synchronous Rule Engine** | `crates/engine/base.rs` | `GameMatch::apply_action` is pure and synchronous (µs-level), so room locks are never held across `.await`. |
| **Dedicated `ComputePool`** | `crates/engine/compute.rs` | Heavy CPU work (ONNX + MCTS) runs via `compute.spawn_cpu(...)` on an isolated Rayon thread pool, keeping Tokio IO responsive. |
| **Generation-Guarded Tasks** | `crates/server/room.rs` | Turn timers (`timer_gen`) and bot tasks (`bot_gen`) validate generation numbers on completion, preventing stale actions after timeouts, leaves, or `auto off`. |

---

## 3. Framework-to-Engine API (`crates/engine/base.rs`)

The engine exposes three small traits:

1. **`GameFactory`**: Metadata (`name`, `min_players`, `max_players`), pre-game config parsing, and `create_match(...)`.
2. **`GameMatch`**: Pure synchronous match state machine:
   - Required: `game_name`, `player_order`, `current_actors`, `legal_actions`, `apply_action`, `handle_timeout`, `remove_player`, `get_view`, `is_over`, `get_result`.
   - Optional LLM/heuristic hooks (with safe defaults): `bot_rules_prompt`, `bot_prompt_summary`, `heuristic_pick`.
   - Optional neural search hook: `neural_state(&self) -> Option<Box<dyn NeuralState>>`.
3. **`NeuralState`**: Game-agnostic interface for ONNX + MCTS (`obs_dim`, `action_dim`, `encode_obs`, `legal_mask`, `step_action`, `terminal_values`, `action_to_json`, `determinize`, `clone_state`). Any game implementing `NeuralState` automatically works with `OnnxMctsBot` and `mcts::run_determinized_mcts`.

---

## 4. Game-Agnostic Bot Pipeline (`crates/server/bot.rs`)

![Bot Pipeline](assets/bot_pipeline.svg)

- **`BotCatalog`** scans built-in `0: heuristic`, local `models/*.onnx` (caching `Arc<OnnxMctsBot>` per file), and Ollama `GET /api/tags`. Client-facing `bot.list` returns only `{id, name, description}` — backend status is admin-only (`report b`).
- **`HeuristicBot`**: Uses `GameMatch::heuristic_pick`. Serves as `id=0` and universal error fallback.
- **`OnnxMctsBot`**: Dynamically reads `[1, obs_dim]` / `[1, action_dim]` from the ONNX graph via pure-Rust `tract-onnx`, checks `NeuralState` compatibility, and runs `mcts::run_determinized_mcts` on `ComputePool`.
- **`OllamaBot`**: Sends compact `board_summary`, last 6 events, numbered `legal_actions`, and a 1-sentence rolling `last_plan` memo with JSON Schema `format` (`{thought, plan, choice, chat}`). Retries once on out-of-range `choice`, then falls back to `HeuristicBot`.
- **Live Delegation (`game.delegate` / `auto`)**: Attaches an optional `DelegatedBot` to a human `RoomSeat`. The human keeps receiving `game.state` live while the bot plays their turns; `auto off` cancels any in-flight bot task immediately.
- **Empty-Room Cleanup**: When the last human leaves or disconnects, active timers and bot tasks are aborted and all bots are cleared.

---

## 5. Admin Console (`crates/server/lib.rs`)

Available interactively on the server TTY:
- `report [-h | p | b | r | a]` — players, bots (ONNX + Ollama status), rooms, or full summary
- `ollama <args...>` — forwards non-interactive CLI commands (`list`, `ps`, `pull`, `rm`, `show`) with `OLLAMA_HOST` bound to `--ollama-url`
- `lock` / `unlock` / `kick <user...>` / `kickall` / `quit`
