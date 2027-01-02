//! Built-in game composition root (`feature = "builtin-games"`).
//!
//! This is the ONLY non-test module in `boardgame-server` that imports concrete game crates
//! (`boardgame-splendor`, `boardgame-holdem`). The rest of the server library (`lobby`, `room`,
//! `bot`, `model_zoo`, `compute`, `session`, `tls`) stays 100% game-agnostic and compiles cleanly
//! with `--no-default-features`.

use std::sync::Arc;

use boardgame_engine::GameRegistry;
use boardgame_holdem::HoldemFactory;
use boardgame_splendor::SplendorFactory;

/// Build the default `GameRegistry` populated with all built-in board games and aliases.
///
/// Adding a new game to the server requires registering its `GameFactory` only here.
pub fn builtin_game_registry() -> GameRegistry {
    let mut registry = GameRegistry::new();
    registry.register(Arc::new(SplendorFactory));
    registry.register(Arc::new(HoldemFactory));
    registry.register_alias("holdem", "TexasHoldem");
    registry.register_alias("poker", "TexasHoldem");
    registry
}

/// Default game name selected from a populated `GameRegistry` (first registered game).
pub fn default_builtin_game(registry: &GameRegistry) -> &'static str {
    registry
        .list_names()
        .into_iter()
        .next()
        .expect("GameRegistry must contain at least one registered game")
}

/// Distribute `total_rooms` startup rooms evenly in round-robin order across all registered games.
///
/// For 2 games (`Splendor`, `TexasHoldem`) and `total_rooms = 4`, returns
/// `[("Splendor", 2), ("TexasHoldem", 2)]`; for `total_rooms = 5`, returns `3` and `2`.
pub fn distribute_initial_rooms(
    registry: &GameRegistry,
    total_rooms: usize,
) -> Vec<(&'static str, usize)> {
    let names = registry.list_names();
    let n = names.len();
    if n == 0 {
        return Vec::new();
    }
    let base = total_rooms / n;
    let rem = total_rooms % n;
    names
        .into_iter()
        .enumerate()
        .map(|(idx, name)| (name, base + usize::from(idx < rem)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registry_resolves_games_and_aliases() {
        let reg = builtin_game_registry();
        assert_eq!(default_builtin_game(&reg), "Splendor");
        assert_eq!(reg.list_names(), vec!["Splendor", "TexasHoldem"]);
        assert_eq!(reg.get("splendor").unwrap().name(), "Splendor");
        assert_eq!(reg.get("holdem").unwrap().name(), "TexasHoldem");
        assert_eq!(reg.get("poker").unwrap().name(), "TexasHoldem");
    }

    #[test]
    fn distribute_initial_rooms_splits_evenly_with_remainder_first() {
        let reg = builtin_game_registry();
        assert_eq!(
            distribute_initial_rooms(&reg, 4),
            vec![("Splendor", 2), ("TexasHoldem", 2)]
        );
        assert_eq!(
            distribute_initial_rooms(&reg, 5),
            vec![("Splendor", 3), ("TexasHoldem", 2)]
        );
        assert_eq!(
            distribute_initial_rooms(&reg, 0),
            vec![("Splendor", 0), ("TexasHoldem", 0)]
        );
    }
}
