---
name: boardgame-engine-dev
description: >-
  Guide and engineering checklist for adding or refactoring turn-based board game
  engines in this Rust + Python workspace (flat crates/games/<game>/ layout,
  GameMatch, GameFactory, NeuralState, legal_actions, hidden-information view
  cropping, ComputePool CPU offloading, and unified Rust CLI/iced GUI/rmcp MCP client).
  Use when implementing a new board game, modifying game rules, or adding client UI.
---

# Board Game Engine Development (`splendor-rust`)

Follow these rules whenever adding a new board game or refactoring engine/client code in this repository.

## 1. Workspace Layout & Core Invariants

- **Flat Crate Layout (No `src/` subdirs)**: All Rust crates place source files directly in the crate root (`lib.rs` / `main.rs` via `Cargo.toml`).
  - `crates/engine/`: 100% pure synchronous game-agnostic traits & engines (`base.rs`, `registry.rs`, `gumbel_mcts.rs`, `mcts.rs`, `training.rs`, `rnad.rs`, zero `tokio`).
  - `crates/games/<game>/`: One crate per game (`splendor/`, `holdem/`), e.g., `cards.rs`, `models.rs`, `rules.rs`, `encoding.rs`, `bots.rs`, `training.rs`, `README.md`, `README.zh-CN.md`.
  - `docs/assets/`: Architecture/protocol/AI SVGs and static doc assets. All non-root docs live in `docs/`.
- **Pure Engine & Dependency Isolation (`crates/engine` Zero-`tokio` Invariant)**:
  - `crates/engine/` and `crates/games/<game>/` MUST remain pure and transport-agnostic—**NEVER add `tokio`, `reqwest`, `futures`, or any async runtime / networking crate to `crates/engine/Cargo.toml` or `crates/games/*/Cargo.toml`**.
  - **Why**: `crates/engine-py/` compiles `boardgame-engine` and concrete game crates directly into the synchronous PyO3 RL training extension (`boardgame_engine_py`). Pull-in of `tokio` or server runtime crates bloats the Python wheel, slows `maturin` builds, and violates runtime separation—`engine-py` never uses Tokio.
  - When `crates/server` needs async search orchestration (e.g., `run_determinized_gumbel_mcts_async` for remote GPU inference), write generic `async fn` using **only Rust stdlib `std::future::Future`** so callers inject the async transport closure while `crates/engine` stays 100% runtime-free and zero-cost for `engine-py`.
- **Single Source of Truth**: Validation, state transitions, tie-breakers, and hidden-info redaction live solely in `crates/games/<game>/`. Clients are thin renderers and command parsers.
- **Zero-Blocking Heavy Compute**: Never block Tokio async workers with >2ms CPU work; offload via `compute.spawn_cpu(...)` / `compute.spawn_cpu_timeout(...)` (`crates/server/compute.rs`).

## 2. Implementing a New Game (`GameMatch` + `GameFactory`)

Refer to `docs/ADDING_A_GAME.md` and `crates/engine/base.rs`:

1. **Determinism**: Accept `seed: Option<u64>` in `create_match` and use `StdRng::seed_from_u64` for reproducible tests.
2. **Atomic `apply_action`**: Validate fully before mutating state; return `Err(RuleError)` on illegal moves with zero partial state mutation.
3. **Sub-phases**: Model multi-step turns (e.g., discard overflow, choose noble, betting streets) via an explicit phase enum so `current_actors()` stays pinned until resolved.
4. **Hidden Info (`get_view`)**: Always redact opponents' private cards/hands when `viewer_id != Some(owner)` and `!is_over()`.
5. **Action Enumeration (`legal_actions`)**: Return every legal `LegalAction { action, label }` for `player_id`. Every returned `action` MUST succeed when passed to `apply_action`.
6. **Bot & Neural Hooks**:
   - Override `bot_rules_prompt`, `bot_prompt_summary`, and `heuristic_pick` (powers `HeuristicBot` and timeout/error fallback).
   - Implement `NeuralState` (in `encoding.rs`) and return `Some(...)` from `GameMatch::neural_state()` for zero-code `OnnxMctsBot` support.
   - For RL training, implement `TrainingGame` (Gumbel AlphaZero) or `RnadGame` (imperfect-information R-NaD) in `training.rs` and expose thin PyO3 bindings in `crates/engine-py/`.
7. **Registration & Multi-Game Audit**:
   - Register the factory (and optional `register_alias`) in `crates/server/games.rs::builtin_game_registry` (and add the optional crate under the `builtin-games` feature in `crates/server/Cargo.toml`). Keep `boardgame-server --lib --no-default-features` free of concrete game crate imports.
   - Audit every shared server/UI touchpoint when adding a game:
     - `crates/server/bot/catalog.rs`: `BotCatalog::infer_onnx_game` & per-game filtering (`snapshot_for_game` / `create_bot_for_game`) so other games' ONNX bots never leak into rooms.
     - `crates/server/games.rs`: `distribute_initial_rooms` distributes default startup rooms automatically across all registered games.
     - `crates/client-rs/cli_plugin.rs`: Register the `GameCli` implementation in `GameCliRegistry::default_registry()`.
     - `crates/client-rs/gui/plugin.rs`: Register the `GameGui` implementation in `GameGuiRegistry` (used for lobby quick-create buttons & `view_game` dispatch).

## 3. Client Separation & Parity

- **Rust CLI (`crates/client-rs/`)**: Put game-specific rendering & command parsing in `crates/client-rs/<game>_cli.rs` (`splendor_cli.rs`, `holdem_cli.rs`) and register a `GameCli` adapter in `crates/client-rs/cli_plugin.rs`; keep `main.rs` and `render.rs` generic.
- **Rust Native GUI (`crates/client-rs/gui/`)**: Put ALL game-specific state, `Msg` enum, update handler, views, and widgets in `crates/client-rs/gui/<game>_gui.rs` (`splendor_gui.rs`, `holdem_gui.rs`). Keep `gui/mod.rs` (generic `config_inputs`, scrollable 1–N seats, lobby/room shell) and `gui/theme.rs` strictly game-agnostic.
- **Rust MCP (`crates/client-rs/mcp.rs`)**: Game-agnostic stdio MCP server (`rmcp`, `--mcp`) consuming server-pushed `legal_actions` and `rules_prompt` — new games work automatically with zero MCP changes.
- **Universal `-h`**: Every CLI command MUST provide `<cmd> -h` / `--help` help text.

## 4. Mandatory Verification Checklist

1. **`legal_actions` Executability**: Clone state and execute every action from `legal_actions(actor)`—all must return `Ok`.
2. **Hidden-Info Redaction**: Assert `get_view(Some(opponent))` and `get_view(None)` hide private state while owner sees full details.
3. **Timeout & Forfeit**: Verify `handle_timeout` and `remove_player` advance turns cleanly and terminate when `< min_players` remain.
4. **Build & Tests**:
   - `cargo clippy --workspace --all-targets`
   - `cargo check -p boardgame-client --features gui`
   - `cargo test --workspace`
