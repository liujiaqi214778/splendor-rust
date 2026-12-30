//! Core pure-logic board game traits, domain events, and neural search interface.

use std::collections::BTreeMap;

use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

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
    /// Human/LLM-readable concise move description.
    pub label: String,
}

/// Game-agnostic state interface for neural policy/value inference and Determinized PUCT MCTS.
///
/// Games implement this trait once to gain automatic ONNX + MCTS serving in `boardgame-server`
/// without the server ever importing game-specific types.
pub trait NeuralState: Send {
    fn game_name(&self) -> &'static str;
    fn obs_dim(&self) -> usize;
    fn action_dim(&self) -> usize;
    fn num_players(&self) -> usize;
    fn current_player_idx(&self) -> usize;
    fn is_over(&self) -> bool;

    /// Canonical observation vector from the current actor's perspective (hidden info redacted).
    fn encode_obs(&self) -> Vec<f32>;

    /// Boolean mask of legal discrete action IDs (`len == action_dim()`).
    fn legal_mask(&self) -> Vec<bool>;

    /// Fast, zero-JSON state transition for tree search rollouts.
    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError>;

    /// Zero-mean terminal payoff in `[-1.0, 1.0]` per seat index `0..num_players()`.
    fn terminal_values(&self) -> Vec<f32>;

    /// Convert a discrete action ID back to the JSON payload expected by `GameMatch::apply_action`.
    fn action_to_json(&self, action_id: usize) -> Value;

    /// Resample hidden information consistent with `viewer_idx`'s public + private observations.
    fn determinize(&self, viewer_idx: usize, rng: &mut dyn RngCore) -> Box<dyn NeuralState>;

    /// Lightweight clone for MCTS tree expansion.
    fn clone_state(&self) -> Box<dyn NeuralState>;
}

/// Pure, synchronous state machine contract for an active board game match.
pub trait GameMatch: Send + Sync {
    fn game_name(&self) -> &'static str;
    fn player_order(&self) -> Vec<String>;
    fn current_actors(&self) -> Vec<String>;

    /// Enumerate all legal actions for `player_id` in the current phase.
    fn legal_actions(&self, player_id: &str) -> Vec<LegalAction>;

    /// Validate and apply an action atomically without partial state mutation.
    fn apply_action(&mut self, player_id: &str, action: &Value) -> Result<Vec<DomainEvent>, RuleError>;

    fn handle_timeout(&mut self, player_id: &str) -> Vec<DomainEvent>;
    fn remove_player(&mut self, player_id: &str) -> Vec<DomainEvent>;

    /// Viewer-specific state JSON (must hide opponents' private/blind information while active).
    fn get_view(&self, viewer_id: Option<&str>) -> Value;

    fn is_over(&self) -> bool;
    fn get_result(&self) -> Option<Value>;

    // ---- Optional Bot Hooks (all have safe defaults) ----

    fn bot_rules_prompt(&self) -> String {
        format!(
            "You are a strong board game AI playing {}. Choose the strongest move from the numbered Legal Actions and respond ONLY with the required JSON schema.",
            self.game_name()
        )
    }

    fn bot_prompt_summary(&self, player_id: &str) -> String {
        serde_json::to_string(&self.get_view(Some(player_id))).unwrap_or_else(|_| "{}".to_string())
    }

    fn heuristic_pick(&self, _player_id: &str, _legal_actions: &[LegalAction]) -> usize {
        0
    }

    /// Optional snapshot for neural ONNX + Determinized MCTS bots.
    fn neural_state(&self) -> Option<Box<dyn NeuralState>> {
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

    /// Human-readable description for this game's built-in heuristic bot (`id=0`).
    fn heuristic_bot_description(&self) -> String {
        format!("Built-in fast rule-based bot ({})", self.name())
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
