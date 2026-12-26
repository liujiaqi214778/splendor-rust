//! Core pure-logic board game traits, domain events, and error types.

use std::any::Any;
use std::collections::BTreeMap;

use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::compute::ComputePool;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct RuleError(pub String);

impl RuleError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainEvent {
    #[serde(rename = "type")]
    pub event_type: String,
    pub message: String,
    #[serde(default = "default_obj")]
    pub payload: Value,
}

fn default_obj() -> Value {
    json!({})
}

impl DomainEvent {
    pub fn new(event_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            event_type: event_type.into(),
            message: message.into(),
            payload: json!({}),
        }
    }

    pub fn with_payload(
        event_type: impl Into<String>,
        message: impl Into<String>,
        payload: Value,
    ) -> Self {
        Self {
            event_type: event_type.into(),
            message: message.into(),
            payload,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegalAction {
    /// Exact JSON action payload accepted by `GameMatch::apply_action`.
    pub action: Value,
    /// Human/LLM-readable concise description of the move (e.g. "buy Tier-2 #1 (W +2pt, pay 4R)").
    pub label: String,
}

/// Active match instance holding concrete game state behind a type-safe trait.
pub trait GameMatch: Send + Sync {
    fn game_name(&self) -> &'static str;
    fn player_order(&self) -> Vec<String>;
    fn current_actors(&self) -> Vec<String>;

    /// Enumerate all legal actions available to `player_id` in the current phase.
    /// Used by LLM bots (structured multiple-choice), heuristic fallbacks, and future MCTS/DL policy masks.
    fn legal_actions(&self, player_id: &str) -> Vec<LegalAction>;

    /// Concise system-level rules/strategy prompt for LLM bots.
    /// New games inherit a sensible generic default and may override for sharper play.
    fn bot_rules_prompt(&self) -> String {
        format!(
            "You are a strong board game AI playing {}. Analyze the state, choose the strongest move from the numbered Legal Actions, and respond ONLY with the required JSON schema.",
            self.game_name()
        )
    }

    /// Compact state summary sent to LLM bots on `player_id`'s turn.
    /// Default fallback serializes `get_view(Some(player_id))` as JSON so new games work out of the box.
    fn bot_prompt_summary(&self, player_id: &str) -> String {
        let view = self.get_view(Some(player_id));
        serde_json::to_string(&view).unwrap_or_else(|_| "{}".to_string())
    }

    /// Optional fast rule-based heuristic choosing an index into `legal_actions`.
    /// Used by the built-in `heuristic` bot and as the automatic fallback when an LLM fails.
    /// Default returns `0` (first legal action).
    fn heuristic_pick(&self, _player_id: &str, _legal_actions: &[LegalAction]) -> usize {
        0
    }

    /// Validate and apply an action atomically.
    /// Games with CPU-heavy steps (e.g. AI Bot search) may offload via `compute.spawn_cpu`.
    fn apply_action<'a>(
        &'a mut self,
        player_id: &'a str,
        action: Value,
        compute: &'a ComputePool,
    ) -> BoxFuture<'a, Result<Vec<DomainEvent>, RuleError>>;

    fn handle_timeout(&mut self, player_id: &str) -> Vec<DomainEvent>;
    fn remove_player(&mut self, player_id: &str) -> Vec<DomainEvent>;
    fn get_view(&self, viewer_id: Option<&str>) -> Value;
    fn is_over(&self) -> bool;
    fn get_result(&self) -> Option<Value>;

    /// Downcast hook allowing game-specific neural/MCTS bots to inspect structured state safely.
    fn as_any(&self) -> &dyn Any;

    /// Optional lightweight clone hook used by search-based bots (e.g. Determinized MCTS).
    /// Games that do not need tree search can rely on the default `None`.
    fn clone_box(&self) -> Option<Box<dyn GameMatch>> {
        None
    }
}

/// Factory & metadata for a registered board game.
pub trait GameFactory: Send + Sync {
    fn name(&self) -> &'static str;
    fn min_players(&self) -> usize;
    fn max_players(&self) -> usize;

    /// Default turn timeout in seconds (0 = unlimited).
    fn default_turn_timeout(&self) -> u64 {
        0
    }

    fn default_config(&self) -> BTreeMap<String, Value> {
        BTreeMap::new()
    }

    fn config_help(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }

    fn parse_config_option(
        &self,
        key: &str,
        _raw_value: &Value,
    ) -> Result<(String, Value), RuleError> {
        Err(RuleError::new(format!(
            "Unknown setting '{key}' for {}",
            self.name()
        )))
    }

    fn create_match(
        &self,
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Box<dyn GameMatch>, RuleError>;
}
