---
name: boardgame-ai-bot
description: >-
  Guide for designing, training, serving, and evaluating board game AI bots
  (game-agnostic BotCatalog per-game filtering, HeuristicBot, OllamaBot, pure-Rust
  tract-onnx OnnxMctsBot with Gumbel AlphaZero MCTS or R-NaD policy_sample,
  PyO3 boardgame_engine_py rollouts, and HF Model Zoo metadata). Use when adding
  bot backends, tuning search/RL training, exporting ONNX models, or debugging
  inference strength and latency.
---

# Board Game AI Bot & RL Development (`splendor-rust`)

Follow these principles when developing server bots (`crates/server/bot/`), search/RL engines (`crates/engine/`), or Python trainers (`training/<game>/`).

## 1. Strict Game-Agnostic Server & Per-Game Catalog

- `crates/server/bot/` MUST remain **100% game-agnostic**—never import game crates into `crates/server/bot/` (outside `#[cfg(all(test, feature = "builtin-games"))]`). All game knowledge comes from `GameMatch` hooks (`legal_actions`, `bot_rules_prompt`, `bot_prompt_summary`, `heuristic_pick`, `neural_state`).
- **Per-Game Filtering**: Rooms MUST query `BotCatalog::list_available_for_game(Some(game))` and `create_bot_for_game(target, Some(game))`. `heuristic` (`id=0`) and Ollama LLMs are universal; ONNX models are filtered strictly by `meta.game` (or filename prefix `splendor*` / `holdem*`) so cross-game ONNX bots never appear in the wrong room.
- **Payload Privacy**: Never leak server infrastructure (`ollama_url`, online status, backend `kind`, local file paths) into client RPC payloads (`bot.list`, `room.bot_add`). Expose diagnostics only in admin commands.

## 2. Two-Phase Lock-Free Turn Dispatch

- **Never hold `Room`'s `Mutex` during AI inference, MCTS, or HTTP calls.**
- Phase 1 (locked, µs): Snapshot `BotTurnContext` (populate `neural_state` only if `needs_neural_state()`, prompts only if `needs_prompt()`) + `bot_gen`, then drop the lock.
- Phase 2 (unlocked, async): `tokio::spawn` calling `agent.decide(ctx, &compute).await` (CPU-heavy inference runs inside `compute.spawn_cpu(...)`).
- Phase 3 (re-locked): Verify `guard.bot_gen == expected_gen` and `status == Playing` before applying the move. Abort in-flight bot tasks on leave, forfeit, timeout, or empty room (when the last human leaves, clear all bots immediately).

## 3. `OnnxMctsBot` Serving Modes & Model Zoo

- Pure-Rust `tract-onnx` loads ONNX models from `$BOARDGAME_MODELS_DIR` / `~/.cache/boardgame-server/models` (or `--models-dir`). Built-in `models/<game>/*.meta.json` manifests are embedded via `crates/server/build.rs` (`include_str!`, badged `(built-in)`), verified/auto-downloaded at startup unless `--no-auto-models` is set (quarantining corrupt files as `*.corrupt.<ts>` before re-downloading), and managed exclusively by admin commands (`model status|pull|add|rm`, `refresh`). Client `bot.list` is strictly read-only against the in-memory registry.
- **Metadata Convention**: Track sibling metadata alongside weights in `models/<game>/<stem>.meta.json` (includes `game`, `obs_dim`, `parameters`, `description`, `sha256`, `size_bytes`, optional `download_url`, `inference_mode`, `temperature`). Admin `model add <game> <path|url>` auto-inspects file size, exact initializer parameter count, and I/O dims via `tract-onnx`.
- **Two Inference Modes** (controlled by `meta.json`):
  1. **Default — 2022 Gumbel AlphaZero MCTS** (`crates/engine/gumbel_mcts.rs::run_determinized_gumbel_mcts`):
     - Used for low-hidden-info / tactical planning games (e.g., Splendor).
     - Shares a single root forward pass across determinizations, evaluates batched leaves in parallel via Rayon (`eval_batch`), keeps `>= 32` sims per determinized world, and pools scores **only across surviving Sequential Halving finalists** (`k <= 1` worlds with low sims must never pool unvisited pruned actions).
     - Legacy 2017 PUCT (`crates/engine/mcts.rs`) is retained only as an unused reference; do not re-enable it for serving.
  2. **`"inference_mode": "policy_sample"`** (`<1ms`, zero MCTS):
     - Single forward pass + legal-masked temperature softmax sampling (`temperature`, default `1.0`).
     - Required for strong imperfect-information / bluffing games (e.g., Texas Hold'em R-NaD), where determinized MCTS leaks private cards and destroys mixed-strategy Nash equilibria.

## 4. RL Training Architecture (`crates/engine/` + `crates/engine-py/` + `training/<game>/`)

- **Keep Rust Engines Generic & Glue Thin**:
  - `crates/engine/training.rs` (`TrainingGame`, `GumbelSelfPlayEngine`, `BatchedEvalEngine`) powers Gumbel AlphaZero.
  - `crates/engine/rnad.rs` (`RnadGame`, `RnadRolloutEngine`, `RnadEvalEngine`) powers DeepMind R-NaD (V-trace + NeuRD + EMA target + periodic anchor sync).
  - `crates/engine-py/` (`boardgame_engine_py`) is thin PyO3 glue only—never duplicate game or search logic there.
- **Game Trainers (`training/<game>/`)**: Flat layout (`train.py`, optional `replay_buffer.py` / `self_play.py` / `rollout.py`, `model.py`, `export_onnx.py`, `evaluate.py`, `pyproject.toml`, `README.md`).
  - Use **double-buffered 3-stream FP16 self-play** (`2x` engine pools overlapping Rust CPU rollouts with `h2d_stream` / default `compute_stream` / `d2h_stream`, adaptive enqueue-before-sync, zero-copy FP16 pinned transfers, and end-of-iteration batched `ReplayBuffer.push`).
  - Enable `torch.compile(..., mode="reduce-overhead")` **only on CUDA**; keep Apple Silicon MPS eager.
  - Naming convention: `<game>_<algo>_p<N>_<params>.onnx` with integer `k`/`m`/`b` suffix (e.g., `splendor_az_p2_3m.onnx`), checkpoints in gitignored `training/<game>/checkpoints/<run_id>/`.
  - `export_onnx.py` writes `.onnx` and sibling `.meta.json` (including `sha256` and `size_bytes`) into `models/<game>/`.

## 5. `OllamaBot` Design Rules

- **Multiple-Choice Legal Actions**: Constrain output via native JSON Schema `format` (`{thought, plan, choice, chat}`) picking an integer `choice` in `0..legal_actions.len()`.
- **Micro-Context**: Compact `board_summary` + max 6 `recent_events` + rolling 1-sentence `last_plan` memo.
- **Fault Tolerance**: Retry once on out-of-bounds `choice`; fall back immediately to `HeuristicBot::pick_best(&ctx)` on HTTP/timeout/parse failure.

## 6. Verification & Strength-Regression Checklist

- **Unit & Integration**: `cargo test -p boardgame-server` and `cargo test -p boardgame-client`.
- **Mandatory Win-Rate Regression Check**: Whenever touching `gumbel_mcts.rs`, `crates/server/bot/` inference, or ONNX export, legality & speed tests alone are **NOT enough**—always verify search strength does not regress (e.g., MCTS beats `TEST_MCTS_SIMS=0` and stronger models beat weaker models via duplicate-deal benchmark):

  ```bash
  TEST_ONNX_MODEL=models/splendor_az_p2_8m.onnx TEST_MCTS_SIMS=64 BENCH_GAMES=100 BENCH_OPP=models/splendor_az_p2_3m.onnx \
    cargo test --release -p boardgame-server onnx_tests -- --nocapture
  ```

  For Hold'em `policy_sample`: `TEST_HOLDEM_ONNX_MODEL=... cargo test --release -p boardgame-server test_holdem_policy_sample_onnx_bot -- --nocapture`.
