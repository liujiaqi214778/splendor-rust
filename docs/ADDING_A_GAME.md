# Adding a New Board Game

Lobby (`crates/server/lobby/`), rooms (`crates/server/room/`), spectators, turn timers, chat, `ComputePool`, and all server bots (`crates/server/bot/`: `HeuristicBot`, `OllamaBot`, `OnnxMctsBot`) are **100% game-agnostic** (`cargo check -p boardgame-server --lib --no-default-features` compiles with zero game crates). Adding a new built-in game only touches the composition root in `crates/server/games.rs` and `crates/server/Cargo.toml`.

---

## Checklist

1. **Game Crate (`crates/games/<game>/`)**: Implement `GameMatch` and `GameFactory` (put static assets in `docs/assets/<game>/`).
2. **Register (`crates/server/games.rs`)**: Add the optional game crate dependency under the `builtin-games` feature in `crates/server/Cargo.toml` and register its factory in `builtin_game_registry()`.
3. **Optional Neural+MCTS**: Implement `NeuralState` (and `SearchState` + `TrainingGame` for Gumbel AlphaZero) and return `Some(...)` from `GameMatch::neural_state()`.
4. **Optional Client UI**: Implement `GameCli` in `crates/client-rs/<game>_cli.rs` + register it in `crates/client-rs/cli_plugin.rs`, and/or add a `GameGui` plugin in `crates/client-rs/gui/<game>_gui.rs` + register it in `crates/client-rs/gui/plugin.rs` (`boardgame-client --mcp` works automatically via server-pushed `legal_actions`).
5. **Tests**: Verify every `legal_actions()` entry succeeds, hidden info is redacted, and timeout/forfeit work cleanly.

---

## 1. Implement `GameMatch` & `GameFactory`

See [crates/engine/base.rs](../crates/engine/base.rs) and [crates/games/splendor/](../crates/games/splendor/) for a complete reference.

### Core `GameMatch` Methods

| Method | Responsibility |
|---|---|
| `game_name`, `player_order`, `current_actors` | Game identity, turn order, and active actor(s) |
| `legal_actions(&self, player_id)` | Enumerate every legal `LegalAction { action, label }`; every returned `action` must succeed in `apply_action` |
| `apply_action(&mut self, player_id, action)` | Validate completely before mutating state; return `Vec<DomainEvent>` or `RuleError` (synchronous & pure) |
| `handle_timeout` / `remove_player` | Advance turns cleanly on timeout or disconnect; end match when `< min_players` remain |
| `get_view(&self, viewer_id)` | Viewer-specific state JSON (redact opponents' hidden cards/hands unless `is_over()`) |
| `is_over` / `get_result` | Terminal flag and final result JSON (`winners`, `rankings`, `summary`) |

### Optional Bot Hooks (Built-In Defaults)

Override any of these on `GameMatch` to sharpen AI play:

```rust
impl GameMatch for MyGameMatch {
    fn bot_rules_prompt(&self) -> String {
        "You are a strong MyGame AI...".into()
    }
    // Defaults to compact JSON of `get_view(Some(player_id))`
    fn bot_prompt_summary(&self, player_id: &str) -> String {
        self.render_compact_state(player_id)
    }
    // Defaults to index 0; powers HeuristicBot and LLM fallback
    fn heuristic_pick(&self, player_id: &str, legal: &[LegalAction]) -> usize {
        0
    }
    // Optional: enables drop-in `OnnxMctsBot` via generic `mcts.rs`
    fn neural_state(&self) -> Option<Box<dyn NeuralState>> {
        Some(Box::new(self.state.clone()))
    }
}
```

> Because `OllamaBot` picks an integer `choice` from `0..legal_actions.len()` via JSON Schema, games with arbitrary action payloads work with local LLMs out of the box.

### `GameFactory`

```rust
pub struct MyGameFactory;

impl GameFactory for MyGameFactory {
    fn name(&self) -> &'static str { "MyGame" }
    fn min_players(&self) -> usize { 2 }
    fn max_players(&self) -> usize { 4 }

    fn create_match(
        &self,
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Box<dyn GameMatch>, RuleError> {
        Ok(Box::new(MyGameMatch::setup(player_ids, seed, config)?))
    }
}
```

---

## 2. Register the Game

Add the crate as an optional dependency under `[features] builtin-games` in [crates/server/Cargo.toml](../crates/server/Cargo.toml), then register it in [crates/server/games.rs](../crates/server/games.rs) (`builtin_game_registry()`):

```rust
registry.register(Arc::new(boardgame_my_game::MyGameFactory));
```

Startup room distribution (`distribute_initial_rooms`) picks up newly registered games automatically. Clients can immediately run `create MyGame`, `set <k> <v>`, and `bot add <id|name>`.

---

## 3. Optional: Plug In Neural ONNX + Determinized MCTS

1. Implement `NeuralState` for your game state (`encode_obs`, `legal_mask`, `step_action`, `terminal_values`, `action_to_json`, `determinize`, `clone_state`).
2. Return `Some(Box::new(self.state.clone()))` from `GameMatch::neural_state()`.
3. Export an ONNX model `(obs [1, obs_dim]) -> (logits [1, action_dim], value [1, 1|N])` plus a `.meta.json` (`{"game": "MyGame", "obs_dim": ...}`) into `models/`. `BotCatalog` auto-discovers it on startup.

---

## 4. Mandatory Verification Tests

1. **Legal-action executability**: Clone state and execute every move from `legal_actions(actor)` — all must return `Ok`.
2. **Hidden-information redaction**: Assert `get_view(Some(opponent))` and `get_view(None)` mask private state.
3. **Timeout & forfeit**: Assert `handle_timeout` and `remove_player` advance or end the match cleanly.
