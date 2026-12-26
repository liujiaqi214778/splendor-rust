---
name: boardgame-ai-bot
description: >-
  Guide for designing, extending, and evaluating server-hosted board game AI bots
  (BotCatalog, BotAgent, HeuristicBot, OllamaBot JSON Schema + micro-context, and
  future MCTS/ONNX bots via ComputePool). Use when adding a new bot backend, tuning
  heuristics or LLM prompts, or debugging bot scheduling and fallback behavior.
---

# Board Game AI Bot Development (`splendor-rust`)

Follow these principles when developing or tuning bots in `crates/server/src/bot.rs` and `crates/engine/`.

## 1. Strict Game-Agnostic Server Layer
- `crates/server/src/bot.rs` MUST remain **100% game-agnostic**. Never hardcode game-specific rules, colors, or board JSON parsing in `crates/server`.
- Game-specific knowledge belongs in `GameMatch` hooks (`legal_actions`, `bot_rules_prompt`, `bot_prompt_summary`, `heuristic_pick`).
- Never leak server-side inference infrastructure (e.g., Ollama URL, online status, backend kind) into client-facing RPC payloads (`bot.list`, `room.bot_add`). Expose backend health only in server admin commands (`report`, `ollama`).

## 2. Two-Phase Lock-Free Turn Dispatch
- **Never hold `Room`'s `Mutex` while running AI inference or HTTP requests.**
- Phase 1 (locked, microseconds): Extract `BotTurnContext` and snapshot `bot_gen`, then drop the lock.
- Phase 2 (unlocked, async): `tokio::spawn` calling `agent.decide(ctx, &compute).await`.
- Phase 3 (re-locked): Verify `guard.bot_gen == expected_gen` and `status == Playing` before applying the move. Cancel in-flight tasks on room leave, forfeit, or timeout.
- **Empty-Room Cleanup**: When the last human leaves a room, abort active bot tasks and clear all bots immediately.

## 3. LLM Bot (`OllamaBot`) Design Rules
- **Multiple-Choice Legal Actions**: Always constrain the LLM to select an integer `choice` in `0..legal_actions.len()` via native JSON Schema `format` (`{thought, plan, choice, chat}`). Never ask small local models to synthesize raw game commands.
- **Stateless + Micro-Context**: Keep prompts small and constant-size:
  1. Compact `board_summary` from `GameMatch::bot_prompt_summary`.
  2. Bounded recent event log (`recent_events`, max 6 items).
  3. Rolling 1-sentence `last_plan` memo stored per `OllamaBot` instance.
- **Fault Tolerance**: Retry once with explicit valid range if `choice` is out of bounds; on network/HTTP/timeout error, fall back immediately to `HeuristicBot::pick_best(&ctx)` so matches never stall.

## 4. Adding Future MCTS / DL / ONNX Bots
- Implement `BotAgent` and offload tree search / ONNX inference inside `compute.spawn_cpu(...)` (or `spawn_cpu_timeout(...)`) using the injected `ComputePool`.
- Reuse `GameMatch::legal_actions` as the policy network's legal action mask.
- Register the new backend in `BotCatalog` so players still select it uniformly via `bot list` and `bot add <id|name>`.

## 5. Verification Checklist
- Run `cargo test -p boardgame-server` (includes mock Ollama `/api/tags`, out-of-range retry, `Your Previous Plan` persistence, client payload privacy, and empty-room cleanup).
- Run `cd client-py && uv run pytest -v` to verify cross-language CLI/TUI/MCP bot integration.
