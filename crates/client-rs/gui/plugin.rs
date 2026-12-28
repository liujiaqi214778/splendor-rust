//! Dynamic Game GUI plugin contract & registry.
//!
//! `gui/mod.rs` interacts exclusively with `GameGuiRegistry` and `Box<dyn GameGui>`,
//! keeping the app shell completely decoupled from any concrete game implementation.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use iced::Element;
use serde_json::Value;

use super::Message;
use super::holdem_gui::HoldemGuiFactory;
use super::splendor_gui::SplendorGuiFactory;
use super::theme::UiScale;
use super::widgets::FeedStore;

/// Type-erased game-specific UI message routed through `Message::GameUi`.
#[derive(Clone)]
pub(super) struct GameUiMsg(Arc<dyn Any + Send + Sync>);

impl GameUiMsg {
    pub(super) fn new<T: Send + Sync + 'static>(payload: T) -> Self {
        Self(Arc::new(payload))
    }

    pub(super) fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.0.downcast_ref::<T>()
    }
}

impl fmt::Debug for GameUiMsg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GameUiMsg(..)")
    }
}

/// Convenience helper for wrapping a game-specific message into `Message::GameUi`.
pub(super) fn game_msg<T: Send + Sync + 'static>(payload: T) -> Message {
    Message::GameUi(GameUiMsg::new(payload))
}

/// Side effect returned by a `GameGui` plugin after handling a `GameUiMsg`.
pub(super) enum GameUiEffect {
    None,
    Action(Value),
    Error(String),
    ClearError,
}

/// Read-only shell context provided to the active `GameGui` during update & view.
#[derive(Clone, Copy)]
pub(super) struct GameViewCtx<'a> {
    pub username: &'a str,
    pub room: Option<&'a Value>,
    pub view: &'a Value,
    pub game_over_summary: Option<&'a str>,
    pub status_error: Option<&'a str>,
    pub turn_timeout_sec: u64,
    pub delegated_model: Option<&'a str>,
    pub available_bots: &'a [Value],
    pub feed: &'a FeedStore,
    pub chat_input: &'a str,
    pub scale: UiScale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LobbyButtonAccent {
    Gold,
    Emerald,
    Secondary,
}

/// Per-match stateful GUI renderer & input handler for a single board game.
pub(super) trait GameGui {
    fn reset(&mut self);
    fn on_state_update(&mut self, _view: &Value) {}
    fn on_delegate_started(&mut self) {}
    fn update(&mut self, msg: &GameUiMsg, ctx: GameViewCtx<'_>) -> GameUiEffect;
    fn view<'a>(&'a self, ctx: GameViewCtx<'a>) -> Element<'a, Message>;
}

/// Descriptor & factory registered in `GameGuiRegistry` for dynamic discovery.
pub(super) trait GameGuiFactory {
    fn game_id(&self) -> &'static str;
    fn display_name(&self) -> &'static str;
    fn aliases(&self) -> &'static [&'static str];
    fn lobby_accent(&self) -> LobbyButtonAccent {
        LobbyButtonAccent::Secondary
    }
    fn create(&self) -> Box<dyn GameGui>;
}

#[derive(Default)]
pub(super) struct GameGuiRegistry {
    factories: Vec<Box<dyn GameGuiFactory>>,
}

impl GameGuiRegistry {
    pub(super) fn register(&mut self, factory: Box<dyn GameGuiFactory>) {
        self.factories.push(factory);
    }

    pub(super) fn entries(&self) -> &[Box<dyn GameGuiFactory>] {
        &self.factories
    }

    pub(super) fn create(&self, game_name: &str) -> Option<Box<dyn GameGui>> {
        let key = game_name.trim().to_lowercase();
        self.factories
            .iter()
            .find(|f| {
                f.game_id().eq_ignore_ascii_case(&key)
                    || f.aliases().iter().any(|a| a.eq_ignore_ascii_case(&key))
            })
            .map(|f| f.create())
    }
}

/// Build the default registry with all built-in game GUI plugins.
/// Adding a new game GUI requires only one `registry.register(...)` line here.
pub(super) fn default_registry() -> GameGuiRegistry {
    let mut registry = GameGuiRegistry::default();
    registry.register(Box::new(SplendorGuiFactory));
    registry.register(Box::new(HoldemGuiFactory));
    registry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_resolves_builtin_games_and_aliases() {
        let reg = default_registry();
        assert_eq!(reg.entries().len(), 2);
        assert!(reg.create("Splendor").is_some());
        assert!(reg.create("splendor").is_some());
        assert!(reg.create("TexasHoldem").is_some());
        assert!(reg.create("holdem").is_some());
        assert!(reg.create("poker").is_some());
        assert!(reg.create("unknown_game").is_none());
    }
}
