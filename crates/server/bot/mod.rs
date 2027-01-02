//! 100% game-agnostic BotAgent abstraction & admin-managed BotCatalog:
//! - [`HeuristicBot`] (`id=0`): delegates to `GameMatch::heuristic_pick`
//! - [`OnnxMctsBot`]: pure-Rust `tract-onnx` + batched Determinized Gumbel AlphaZero MCTS via `NeuralState`
//! - [`OllamaBot`]: JSON-Schema constrained local LLM with 1-sentence rolling plan memo
//! - [`BotCatalog`]: read-only client view + admin-managed built-in/custom ONNX & Ollama discovery

mod admin_models;
mod catalog;
mod ollama;
mod onnx;
#[cfg(all(test, feature = "builtin-games", feature = "ort-coreml"))]
mod ort_bench;
#[cfg(test)]
mod tests;

pub use catalog::{BotCatalog, ModelStatus};
pub use ollama::OllamaBot;
pub use onnx::OnnxMctsBot;

use std::path::PathBuf;

use boardgame_engine::{LegalAction, NeuralState};
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::compute::ComputePool;

// ======================================================================
// Core Bot Types & Trait (100% Game-Agnostic)
// ======================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotCatalogEntry {
    pub id: usize,
    pub name: String,
    #[serde(skip_serializing)]
    pub kind: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub game: Option<String>,
    #[serde(skip_serializing, default)]
    pub model_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct BotCatalogSnapshot {
    pub bots: Vec<BotCatalogEntry>,
    pub onnx_model_count: usize,
    pub models_dir: String,
    pub mcts_sims: usize,
    pub ollama_online: bool,
    pub ollama_url: String,
    pub ollama_model_count: usize,
    pub admin_notice: Option<String>,
}

impl BotCatalogSnapshot {
    /// Client-facing payload: intentionally hides backend/Ollama infrastructure details.
    pub fn to_client_json(&self) -> Value {
        json!({ "bots": self.bots })
    }

    pub fn format_onnx_admin_status(&self) -> String {
        format!(
            "{} ready model(s) in '{}' (MCTS sims={})",
            self.onnx_model_count, self.models_dir, self.mcts_sims
        )
    }

    pub fn format_admin_status(&self) -> String {
        if self.ollama_online {
            let suffix = self
                .admin_notice
                .as_ref()
                .map(|n| format!(" ({n})"))
                .unwrap_or_default();
            format!(
                "ONLINE ({}, {} model(s)){suffix}",
                self.ollama_url, self.ollama_model_count
            )
        } else {
            let reason = self.admin_notice.as_deref().unwrap_or("unreachable");
            format!("OFFLINE ({}, {reason})", self.ollama_url)
        }
    }
}

/// Per-turn decision context built under lock by `Room` and moved off-lock to `BotAgent::decide`.
pub struct BotTurnContext {
    pub bot_name: String,
    pub game_name: String,
    pub rules_prompt: String,
    pub board_summary: String,
    pub legal_actions: Vec<LegalAction>,
    pub heuristic_choice: usize,
    pub recent_events: Vec<String>,
    /// Populated only when `BotAgent::needs_neural_state()` is true.
    pub neural_state: Option<Box<dyn NeuralState>>,
}

#[derive(Debug, Clone)]
pub struct BotDecision {
    pub action: Value,
    pub chat: Option<String>,
    pub fallback_notice: Option<String>,
    pub warn_log: Option<String>,
}

impl BotDecision {
    pub(super) fn plain(action: Value) -> Self {
        Self {
            action,
            chat: None,
            fallback_notice: None,
            warn_log: None,
        }
    }

    pub(super) fn fallback(ctx: &BotTurnContext, notice: Option<String>, warn_log: String) -> Self {
        Self {
            action: HeuristicBot::pick_best(ctx),
            chat: None,
            fallback_notice: notice,
            warn_log: Some(warn_log),
        }
    }
}

pub trait BotAgent: Send + Sync {
    fn model_label(&self) -> String;
    fn needs_prompt(&self) -> bool {
        false
    }
    fn needs_neural_state(&self) -> bool {
        false
    }
    /// Clear any per-match ephemeral state (e.g., rolling LLM plan memo) on match start/end.
    fn reset_match_state(&self) {}
    fn decide<'a>(
        &'a self,
        ctx: BotTurnContext,
        compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision>;
}

// ======================================================================
// Built-in HeuristicBot (id=0 + Universal Error Fallback)
// ======================================================================

pub struct HeuristicBot;

impl HeuristicBot {
    pub fn pick_best(ctx: &BotTurnContext) -> Value {
        if ctx.legal_actions.is_empty() {
            return json!({"type": "pass"});
        }
        let idx = if ctx.heuristic_choice < ctx.legal_actions.len() {
            ctx.heuristic_choice
        } else {
            0
        };
        ctx.legal_actions[idx].action.clone()
    }
}

impl BotAgent for HeuristicBot {
    fn model_label(&self) -> String {
        "heuristic".to_string()
    }

    fn decide<'a>(
        &'a self,
        ctx: BotTurnContext,
        _compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision> {
        Box::pin(async move { BotDecision::plain(Self::pick_best(&ctx)) })
    }
}

/// Build a sanitized bot username (<= 15 chars, no whitespace) from a model name.
pub fn make_bot_seat_name(model_name: &str, existing_names: &[String]) -> String {
    let base: String = model_name
        .split(':')
        .next()
        .unwrap_or(model_name)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(9)
        .collect();
    let stem = if base.is_empty() {
        "Bot".to_string()
    } else {
        format!("Bot_{base}")
    };
    if !existing_names.iter().any(|n| n == &stem) {
        return stem;
    }
    for num in 2..=99 {
        let candidate = format!("{}_{}", stem.chars().take(12).collect::<String>(), num);
        if !existing_names.iter().any(|n| n == &candidate) {
            return candidate;
        }
    }
    format!("Bot_{}", existing_names.len() + 1)
}
