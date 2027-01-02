//! Dynamic Game CLI plugin contract & registry (mirrors `gui/plugin.rs`).
//!
//! `main.rs` and `mcp.rs` dispatch board rendering, text command parsing, and game help
//! exclusively through [`GameCliRegistry`] and `Box<dyn GameCli>`, keeping the client shell
//! decoupled from concrete games.

use std::sync::OnceLock;

use serde_json::Value;

use crate::render::lobby_help;
use crate::{holdem_cli, splendor_cli};

/// Stateless CLI renderer, command parser, and help provider for a single board game.
pub(crate) trait GameCli: Send + Sync {
    fn game_id(&self) -> &'static str;
    fn aliases(&self) -> &'static [&'static str] {
        &[]
    }
    fn render_board(&self, view: &Value, viewer: &str) -> String;
    fn parse_command(&self, tokens: &[&str]) -> Result<Value, String>;
    fn help(&self) -> &'static str;
    fn command_help(&self, cmd: &str) -> Option<&'static str>;
}

struct SplendorCli;

impl GameCli for SplendorCli {
    fn game_id(&self) -> &'static str {
        "Splendor"
    }

    fn render_board(&self, view: &Value, viewer: &str) -> String {
        splendor_cli::render_board(view, viewer)
    }

    fn parse_command(&self, tokens: &[&str]) -> Result<Value, String> {
        splendor_cli::parse_command(tokens)
    }

    fn help(&self) -> &'static str {
        splendor_cli::help()
    }

    fn command_help(&self, cmd: &str) -> Option<&'static str> {
        splendor_cli::command_help(cmd)
    }
}

struct HoldemCli;

impl GameCli for HoldemCli {
    fn game_id(&self) -> &'static str {
        "TexasHoldem"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["holdem", "poker"]
    }

    fn render_board(&self, view: &Value, viewer: &str) -> String {
        holdem_cli::render_board(view, viewer)
    }

    fn parse_command(&self, tokens: &[&str]) -> Result<Value, String> {
        holdem_cli::parse_command(tokens)
    }

    fn help(&self) -> &'static str {
        holdem_cli::help()
    }

    fn command_help(&self, cmd: &str) -> Option<&'static str> {
        holdem_cli::command_help(cmd)
    }
}

/// Registry mapping canonical game names and aliases to [`GameCli`] plugins.
#[derive(Default)]
pub(crate) struct GameCliRegistry {
    plugins: Vec<Box<dyn GameCli>>,
}

impl GameCliRegistry {
    pub(crate) fn register(&mut self, plugin: Box<dyn GameCli>) {
        self.plugins.push(plugin);
    }

    /// Resolve a game plugin by canonical name or alias (empty/None falls back to the first
    /// registered plugin for legacy single-game payloads).
    pub(crate) fn resolve(&self, game: Option<&str>) -> Option<&dyn GameCli> {
        let key = game.unwrap_or("").trim();
        if key.is_empty() {
            return self.plugins.first().map(Box::as_ref);
        }
        self.plugins
            .iter()
            .find(|p| {
                p.game_id().eq_ignore_ascii_case(key)
                    || p.aliases().iter().any(|a| a.eq_ignore_ascii_case(key))
            })
            .map(Box::as_ref)
    }

    pub(crate) fn render_board(&self, game: Option<&str>, view: &Value, viewer: &str) -> String {
        match self.resolve(game) {
            Some(plugin) => plugin.render_board(view, viewer),
            None => serde_json::to_string_pretty(view).unwrap_or_default(),
        }
    }

    pub(crate) fn parse_command(
        &self,
        game: Option<&str>,
        tokens: &[&str],
    ) -> Result<Value, String> {
        match self.resolve(game) {
            Some(plugin) => plugin.parse_command(tokens),
            None => Err(format!(
                "CLI parser not implemented for game '{}'",
                game.unwrap_or("")
            )),
        }
    }

    pub(crate) fn help(&self, game: Option<&str>) -> &'static str {
        match self.resolve(game) {
            Some(plugin) => plugin.help(),
            None => lobby_help(),
        }
    }

    pub(crate) fn command_help(&self, game: Option<&str>, cmd: &str) -> Option<&'static str> {
        self.resolve(game).and_then(|plugin| plugin.command_help(cmd))
    }
}

/// Process-wide registry with all built-in game CLI plugins.
/// Adding a new game CLI requires only one `reg.register(...)` line here.
pub(crate) fn default_registry() -> &'static GameCliRegistry {
    static REGISTRY: OnceLock<GameCliRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut reg = GameCliRegistry::default();
        reg.register(Box::new(SplendorCli));
        reg.register(Box::new(HoldemCli));
        reg
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn registry_resolves_builtin_games_aliases_and_fallbacks() {
        let reg = default_registry();
        assert_eq!(reg.resolve(None).unwrap().game_id(), "Splendor");
        assert_eq!(reg.resolve(Some("")).unwrap().game_id(), "Splendor");
        assert_eq!(reg.resolve(Some("splendor")).unwrap().game_id(), "Splendor");
        assert_eq!(reg.resolve(Some("TexasHoldem")).unwrap().game_id(), "TexasHoldem");
        assert_eq!(reg.resolve(Some("holdem")).unwrap().game_id(), "TexasHoldem");
        assert_eq!(reg.resolve(Some("poker")).unwrap().game_id(), "TexasHoldem");
        assert!(reg.resolve(Some("unknown_game")).is_none());

        assert!(reg.command_help(Some("Splendor"), "take").is_some());
        assert!(reg.command_help(Some("poker"), "raise").is_some());
        assert!(reg.command_help(Some("unknown_game"), "take").is_none());

        let fallback = reg.render_board(Some("unknown_game"), &json!({"ok": true}), "alice");
        assert!(fallback.contains("\"ok\": true"));
        assert!(reg.parse_command(Some("unknown_game"), &["foo"]).is_err());
    }
}
