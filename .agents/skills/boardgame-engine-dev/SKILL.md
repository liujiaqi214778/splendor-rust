---
name: boardgame-engine-dev
description: >-
  Guide and engineering checklist for adding or refactoring turn-based board game
  engines in this Rust + Python workspace (GameMatch, GameFactory, legal_actions,
  hidden-information view cropping, ComputePool CPU offloading, and dual CLI/TUI clients).
  Use when implementing a new board game, modifying game rules, or adding client renderers.
---

# Board Game Engine Development (`splendor-rust`)

Follow these rules whenever adding a new board game or modifying an existing game engine in this repository.

## 1. Core Architectural Invariants
- **Pure Engine Isolation (`crates/engine`)**: Game rules MUST remain pure and transport-agnostic—never import Tokio networking, TCP, or room state into `crates/engine`.
- **Single Source of Truth**: All validation, state transitions, tie-breakers, and hidden-information redaction live in `crates/engine/src/<game>/`. Clients (`crates/client-rs`, `client-py`) are thin renderers and command parsers only.
- **Zero-Blocking Heavy Compute**: Never block Tokio async workers with CPU-intensive rules or search. Offload any computation > 2ms via `compute.spawn_cpu(...)` / `compute.spawn_cpu_timeout(...)` from `ComputePool`.

## 2. Implementing a New Game (`GameMatch` + `GameFactory`)
Refer to `ADDING_A_GAME.md` and `crates/engine/src/base.rs`:
1. **State & Determinism**: Accept `seed: Option<u64>` in `create_match` and use `StdRng::seed_from_u64` for reproducible tests.
2. **Atomic `apply_action`**: Validate completely before mutating state; return `Err(RuleError)` on illegal moves without partial state corruption.
3. **Sub-phases**: Model multi-step turns (e.g., discard overflow, choose reward) via an explicit `TurnPhase` enum so `current_actors()` stays pinned to the active player until resolved.
4. **Hidden Information (`get_view`)**: Always crop private cards/hands when `viewer_id != Some(owner)` and `!is_over`.
5. **Action Enumeration (`legal_actions`)**: Return every legal `LegalAction { action, label }` for `player_id`. Every returned `action` MUST succeed when passed to `apply_action`.
6. **Bot Hooks (Optional with Safe Fallbacks)**:
   - Override `bot_rules_prompt` for concise rules/strategy guidance.
   - Override `bot_prompt_summary` for a token-efficient board representation (otherwise falls back to `get_view` JSON).
   - Override `heuristic_pick` for fast rule-based play and LLM timeout fallback (otherwise falls back to index `0`).
7. **Registration**: Register the new `GameFactory` in `crates/engine/src/registry.rs`.

## 3. Dual-Client & Universal `-h` Parity
- Update both `crates/client-rs` and `client-py/client/renderers/` so CLI commands stay identical across Rust and Python.
- Every new command MUST include `<cmd> -h` / `--help` documentation in both clients.
- In Python Textual TUI (`client-py/client/tui/`), escape literal `[...]` brackets via `rich.markup.escape` or `\[` to prevent `MarkupError`.

## 4. Mandatory Verification Tests
1. **`legal_actions` Executability**: Clone state and execute every action from `legal_actions(actor)`—all must return `Ok`.
2. **Hidden-Info Redaction**: Assert opponents see `hidden: true` (or masked fields) for secret state while the owner sees full details.
3. **Timeout & Forfeit**: Verify `handle_timeout` and `remove_player` advance turns cleanly and terminate the match when `< min_players` remain.
4. **Cross-Language E2E**: Run `cargo test` and `cd client-py && uv run pytest -v`.
