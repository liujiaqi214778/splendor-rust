//! 100% game-agnostic BotAgent abstraction & auto-discovering BotCatalog:
//! - `HeuristicBot` (id=0): delegates to `GameMatch::heuristic_pick`
//! - `OnnxMctsBot`: pure-Rust `tract-onnx` + batched Determinized Gumbel AlphaZero MCTS via `NeuralState`
//! - `OllamaBot`: JSON-Schema constrained local LLM with 1-sentence rolling plan memo
//! - `BotCatalog`: auto-discovers built-in, `models/*.onnx`, and Ollama `/api/tags`

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use boardgame_engine::mcts::softmax_slice;
use boardgame_engine::{
    GameRegistry, GumbelConfig, LeafValue, LegalAction, MAX_SEATS, NeuralState,
    run_determinized_gumbel_mcts,
};
use crate::compute::ComputePool;
use crate::model_zoo::{
    BuiltinModelSpec, OnnxModelMeta, VerifyOutcome, builtin_models, default_models_cache_dir,
    download_onnx_atomic, format_bytes, format_onnx_description, format_param_count,
    inspect_onnx_file, quarantine_corrupt_file, verify_onnx_file,
};
use futures::future::BoxFuture;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex, OnceCell};
use tracing::{info, warn};
use tract_onnx::prelude::*;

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
            "{} model(s) in '{}' (MCTS sims={})",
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
    fn plain(action: Value) -> Self {
        Self {
            action,
            chat: None,
            fallback_notice: None,
            warn_log: None,
        }
    }

    fn fallback(ctx: &BotTurnContext, notice: Option<String>, warn_log: String) -> Self {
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
// 1. HeuristicBot (Built-in id=0 + Automatic Fallback)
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

// ======================================================================
// 2. OllamaBot (JSON Schema Constrained Local LLM + Rolling Plan Memo)
// ======================================================================

#[derive(Deserialize)]
struct OllamaChatEnvelope {
    message: OllamaMessageBody,
}

#[derive(Deserialize)]
struct OllamaMessageBody {
    content: String,
}

#[derive(Deserialize)]
struct LlmMovePayload {
    choice: i64,
    #[serde(default)]
    plan: Option<String>,
    #[serde(default)]
    chat: Option<String>,
}

pub struct OllamaBot {
    http: reqwest::Client,
    ollama_url: String,
    model: String,
    timeout: Duration,
    last_plan: std::sync::Mutex<Option<String>>,
}

impl OllamaBot {
    pub fn new(http: reqwest::Client, ollama_url: String, model: String, timeout: Duration) -> Self {
        Self {
            http,
            ollama_url,
            model,
            timeout,
            last_plan: std::sync::Mutex::new(None),
        }
    }

    async fn query_ollama(&self, messages: &[Value]) -> Result<LlmMovePayload, String> {
        let url = format!("{}/api/chat", self.ollama_url.trim_end_matches('/'));
        let body = json!({
            "model": self.model,
            "stream": false,
            "think": false,
            "format": {
                "type": "object",
                "properties": {
                    "thought": { "type": "string" },
                    "plan": { "type": "string" },
                    "choice": { "type": "integer" },
                    "chat": { "type": "string" }
                },
                "required": ["choice"]
            },
            "options": { "temperature": 0.2, "num_predict": 256 },
            "messages": messages,
        });

        // Retry once on transient non-timeout connection resets
        let mut resp = None;
        let mut last_err = String::new();
        for attempt in 0..2 {
            match self.http.post(&url).timeout(self.timeout).json(&body).send().await {
                Ok(r) => {
                    resp = Some(r);
                    break;
                }
                Err(e) => {
                    let is_timeout = e.is_timeout();
                    last_err = format_reqwest_error(&e, self.timeout);
                    if is_timeout || attempt == 1 {
                        return Err(last_err);
                    }
                    tokio::time::sleep(Duration::from_millis(120)).await;
                }
            }
        }
        let resp = resp.ok_or(last_err)?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP {status}: {}", truncate_str(&txt, 160)));
        }
        let env: OllamaChatEnvelope = resp
            .json()
            .await
            .map_err(|e| format!("Invalid response envelope: {e}"))?;
        serde_json::from_str(&env.message.content)
            .map_err(|e| format!("Invalid JSON decision payload: {e}"))
    }
}

impl BotAgent for OllamaBot {
    fn model_label(&self) -> String {
        self.model.clone()
    }

    fn needs_prompt(&self) -> bool {
        true
    }

    fn reset_match_state(&self) {
        *self.last_plan.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn decide<'a>(
        &'a self,
        ctx: BotTurnContext,
        _compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision> {
        Box::pin(async move {
            if ctx.legal_actions.len() <= 1 {
                return BotDecision::plain(HeuristicBot::pick_best(&ctx));
            }

            let prev_plan = self
                .last_plan
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let mut messages = vec![
                json!({ "role": "system", "content": ctx.rules_prompt }),
                json!({ "role": "user", "content": build_turn_prompt(&ctx, prev_plan.as_deref()) }),
            ];

            let max_idx = (ctx.legal_actions.len() - 1) as i64;
            let mut last_err = String::new();

            for attempt in 0..2 {
                match self.query_ollama(&messages).await {
                    Ok(payload) if (0..=max_idx).contains(&payload.choice) => {
                        if let Some(plan) = payload.plan.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                            *self.last_plan.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(truncate_str(plan, 180));
                        }
                        let chat = payload
                            .chat
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| truncate_str(s, 120));
                        return BotDecision {
                            action: ctx.legal_actions[payload.choice as usize].action.clone(),
                            chat,
                            fallback_notice: None,
                            warn_log: None,
                        };
                    }
                    Ok(payload) => {
                        last_err = format!("choice {} out of valid range 0..={max_idx}", payload.choice);
                        if attempt == 0 {
                            messages.push(json!({
                                "role": "assistant",
                                "content": json!({"choice": payload.choice}).to_string(),
                            }));
                            messages.push(json!({
                                "role": "user",
                                "content": format!(
                                    "Invalid choice {}. You MUST pick an integer between 0 and {max_idx}. Return JSON only.",
                                    payload.choice
                                ),
                            }));
                        }
                    }
                    Err(err) => {
                        last_err = err;
                        break;
                    }
                }
            }

            BotDecision::fallback(
                &ctx,
                Some(format!("{} timed out or errored; used fallback move.", ctx.bot_name)),
                format!(
                    "Bot '{}' (model={}) failed ({last_err}); falling back to HeuristicBot",
                    ctx.bot_name, self.model
                ),
            )
        })
    }
}

// ======================================================================
// 3. Game-Agnostic OnnxMctsBot (Pure Rust `tract-onnx` + Batched Gumbel MCTS)
// ======================================================================

type RunnableOnnxModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

fn build_runnable_onnx_plan(
    path: &Path,
    batch_size: usize,
    obs_dim: Option<usize>,
) -> Result<RunnableOnnxModel, String> {
    let mut model = tract_onnx::onnx()
        .model_for_path(path)
        .map_err(|e| format!("failed to load ONNX '{}': {e}", path.display()))?;
    if let Some(dim) = obs_dim {
        model = model
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(batch_size, dim)))
            .map_err(|e| format!("failed to set ONNX input shape [{batch_size}, {dim}]: {e}"))?;
    }
    model
        .into_optimized()
        .map_err(|e| format!("failed to optimize ONNX graph: {e}"))?
        .into_runnable()
        .map_err(|e| format!("failed to build runnable ONNX plan: {e}"))
}

/// Game-agnostic Neural Policy+Value Bot with online Batched Determinized Gumbel AlphaZero MCTS.
///
/// Works with any game whose `GameMatch::neural_state()` returns `Some(Box<dyn NeuralState>)`.
/// Offloads pure-Rust `tract-onnx` + tree search onto `ComputePool` so Tokio IO never blocks.
pub struct OnnxMctsBot {
    model_name: String,
    game_name: Option<String>,
    obs_dim: usize,
    action_dim: usize,
    plan: Arc<RunnableOnnxModel>,
    gumbel_config: GumbelConfig,
    num_determinizations: usize,
    policy_sample: bool,
    sample_temp: f32,
}

impl OnnxMctsBot {
    pub fn load(
        model_name: impl Into<String>,
        path: &Path,
        mcts_sims: usize,
    ) -> Result<Self, String> {
        let meta = read_onnx_meta(path);
        Self::load_with_meta(model_name, path, meta, mcts_sims)
    }

    pub fn load_with_meta(
        model_name: impl Into<String>,
        path: &Path,
        meta: OnnxModelMeta,
        mcts_sims: usize,
    ) -> Result<Self, String> {
        let plan = build_runnable_onnx_plan(path, 1, meta.obs_dim)?;

        let obs_dim = plan
            .model()
            .input_fact(0)
            .ok()
            .and_then(|f| f.shape.as_concrete().and_then(|d| d.last().copied()))
            .or(meta.obs_dim)
            .ok_or_else(|| format!("cannot determine obs_dim for '{}'", path.display()))?;
        let action_dim = plan
            .model()
            .output_fact(0)
            .ok()
            .and_then(|f| f.shape.as_concrete().and_then(|d| d.last().copied()))
            .ok_or_else(|| format!("cannot determine action_dim for '{}'", path.display()))?;

        // Ensure every determinized world gets >= 32 deep simulations so Gumbel Sequential
        // Halving builds real multi-ply lookahead rather than shallow 1-visit noise.
        let num_determinizations = if mcts_sims >= 128 {
            4
        } else if mcts_sims >= 64 {
            2
        } else {
            1
        };

        let gumbel_config = GumbelConfig {
            num_sims: mcts_sims,
            max_considered: if mcts_sims >= 128 {
                8
            } else if mcts_sims >= 32 {
                6
            } else {
                4
            },
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };

        let policy_sample = meta
            .inference_mode
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case("policy_sample"));
        let sample_temp = meta.temperature.unwrap_or(1.0).clamp(0.05, 5.0);

        Ok(Self {
            model_name: model_name.into(),
            game_name: meta.game,
            obs_dim,
            action_dim,
            plan: Arc::new(plan),
            gumbel_config,
            num_determinizations,
            policy_sample,
            sample_temp,
        })
    }

    pub fn eval_single(
        plan: &RunnableOnnxModel,
        obs: &[f32],
        action_dim: usize,
    ) -> Result<(Vec<f32>, LeafValue), String> {
        let input = Tensor::from_shape(&[1, obs.len()], obs)
            .map_err(|e| format!("tensor build failed: {e}"))?;
        let outputs = plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let logits = outputs[0]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid logits output: {e}"))?;
        let values = outputs[1]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid value output: {e}"))?;

        if logits.len() < action_dim || values.is_empty() {
            return Err(format!(
                "unexpected ONNX output sizes: logits={}, value={}",
                logits.len(),
                values.len()
            ));
        }

        let leaf_value = if values.len() > 1 {
            LeafValue::PerSeat(values.iter().map(|v| v.clamp(-1.0, 1.0)).collect())
        } else {
            LeafValue::Scalar(values[0].clamp(-1.0, 1.0))
        };
        Ok((logits[..action_dim].to_vec(), leaf_value))
    }

    fn run_plan_batch(
        plan: &RunnableOnnxModel,
        obs_flat: &[f32],
        batch_size: usize,
        obs_dim: usize,
        action_dim: usize,
        num_players: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let input = Tensor::from_shape(&[batch_size, obs_dim], obs_flat)
            .map_err(|e| format!("tensor build failed: {e}"))?;
        let outputs = plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let logits = outputs[0]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid logits output: {e}"))?;
        let values = outputs[1]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid value output: {e}"))?;

        if logits.len() < batch_size * action_dim || values.len() < batch_size {
            return Err(format!(
                "unexpected ONNX output sizes (batch={batch_size}): logits={}, value={}",
                logits.len(),
                values.len()
            ));
        }

        let val_dim = values.len() / batch_size;
        let mut vals_out = vec![0.0f32; batch_size * MAX_SEATS];
        let k_players = num_players.clamp(2, MAX_SEATS);
        for i in 0..batch_size {
            let src = &values[i * val_dim..(i + 1) * val_dim];
            let dst = &mut vals_out[i * MAX_SEATS..(i + 1) * MAX_SEATS];
            if val_dim == 1 {
                let v = src[0].clamp(-1.0, 1.0);
                dst[0] = v;
                let opp = -v / ((k_players - 1) as f32);
                for slot in dst.iter_mut().take(k_players).skip(1) {
                    *slot = opp;
                }
            } else {
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.clamp(-1.0, 1.0);
                }
            }
        }
        Ok((logits[..batch_size * action_dim].to_vec(), vals_out))
    }

    /// Evaluate a batch of `batch_size` leaf observations across CPU cores via Rayon
    /// when `allow_parallel` is true, or sequentially on the current core when the pool is
    /// already saturated by concurrent rooms (avoiding nested fork-join contention).
    pub fn eval_batch(
        plan_single: &RunnableOnnxModel,
        obs_flat: &[f32],
        batch_size: usize,
        obs_dim: usize,
        action_dim: usize,
        num_players: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        Self::eval_batch_mode(
            plan_single,
            obs_flat,
            batch_size,
            obs_dim,
            action_dim,
            num_players,
            true,
        )
    }

    fn eval_batch_mode(
        plan_single: &RunnableOnnxModel,
        obs_flat: &[f32],
        batch_size: usize,
        obs_dim: usize,
        action_dim: usize,
        num_players: usize,
        allow_parallel: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if batch_size == 1 {
            return Self::run_plan_batch(plan_single, obs_flat, 1, obs_dim, action_dim, num_players);
        }

        let pairs: Vec<(Vec<f32>, Vec<f32>)> = if allow_parallel {
            let results: Result<Vec<(Vec<f32>, Vec<f32>)>, String> = (0..batch_size)
                .into_par_iter()
                .map(|i| {
                    let row = &obs_flat[i * obs_dim..(i + 1) * obs_dim];
                    Self::run_plan_batch(plan_single, row, 1, obs_dim, action_dim, num_players)
                })
                .collect();
            results?
        } else {
            let mut out = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                let row = &obs_flat[i * obs_dim..(i + 1) * obs_dim];
                out.push(Self::run_plan_batch(
                    plan_single,
                    row,
                    1,
                    obs_dim,
                    action_dim,
                    num_players,
                )?);
            }
            out
        };

        let mut logits_all = Vec::with_capacity(batch_size * action_dim);
        let mut vals_all = Vec::with_capacity(batch_size * MAX_SEATS);
        for (l, v) in pairs {
            logits_all.extend_from_slice(&l);
            vals_all.extend_from_slice(&v);
        }
        Ok((logits_all, vals_all))
    }

    /// Sample a legal action directly from the softmax policy distribution (for R-NaD / mixed-strategy games).
    fn sample_policy_action(
        plan: &RunnableOnnxModel,
        state: &dyn NeuralState,
        action_dim: usize,
        temp: f32,
        rng: &mut StdRng,
    ) -> Result<usize, String> {
        let mask = state.legal_mask();
        let legal: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        if legal.is_empty() {
            return Ok(0);
        }
        if legal.len() == 1 {
            return Ok(legal[0]);
        }
        let obs = state.encode_obs();
        let (logits, _) = Self::eval_single(plan, &obs, action_dim)?;
        let legal_logits: Vec<f32> = legal
            .iter()
            .map(|&a| logits.get(a).copied().unwrap_or(0.0))
            .collect();
        let probs = softmax_slice(&legal_logits, temp);
        let u: f32 = rng.random();
        let mut cdf = 0.0f32;
        for (&act, &p) in legal.iter().zip(probs.iter()) {
            cdf += p;
            if u <= cdf {
                return Ok(act);
            }
        }
        Ok(*legal.last().unwrap_or(&0))
    }

    /// Run either direct policy sampling (`policy_sample`) or Batched Determinized Gumbel MCTS.
    pub fn pick_action_id(&self, state: &dyn NeuralState) -> usize {
        let mut rng = StdRng::from_os_rng();
        if self.policy_sample {
            return Self::sample_policy_action(
                &self.plan,
                state,
                self.action_dim,
                self.sample_temp,
                &mut rng,
            )
            .unwrap_or(0);
        }
        let plan = &self.plan;
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let num_players = state.num_players();
        run_determinized_gumbel_mcts(
            state,
            self.gumbel_config,
            self.num_determinizations,
            &mut rng,
            |obs_flat, bsz| {
                Self::eval_batch(plan, obs_flat, bsz, obs_dim, action_dim, num_players)
                    .unwrap_or_else(|_| (vec![0.0; bsz * action_dim], vec![0.0; bsz * MAX_SEATS]))
            },
        )
    }
}

impl BotAgent for OnnxMctsBot {
    fn model_label(&self) -> String {
        self.model_name.clone()
    }

    fn needs_neural_state(&self) -> bool {
        true
    }

    fn decide<'a>(
        &'a self,
        mut ctx: BotTurnContext,
        compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision> {
        Box::pin(async move {
            if ctx.legal_actions.len() <= 1 {
                return BotDecision::plain(HeuristicBot::pick_best(&ctx));
            }
            let Some(state) = ctx.neural_state.take() else {
                return BotDecision::fallback(
                    &ctx,
                    None,
                    format!(
                        "ONNX bot '{}' has no NeuralState for game '{}'; falling back to HeuristicBot",
                        self.model_name, ctx.game_name
                    ),
                );
            };
            if let Some(expected_game) = &self.game_name
                && !expected_game.eq_ignore_ascii_case(state.game_name())
            {
                return BotDecision::fallback(
                    &ctx,
                    None,
                    format!(
                        "ONNX bot '{}' targets '{}' (got '{}'); falling back to HeuristicBot",
                        self.model_name,
                        expected_game,
                        state.game_name()
                    ),
                );
            }
            if state.obs_dim() != self.obs_dim || state.action_dim() != self.action_dim {
                return BotDecision::fallback(
                    &ctx,
                    None,
                    format!(
                        "ONNX bot '{}' shape mismatch (model {}x{}, game {}x{}); falling back to HeuristicBot",
                        self.model_name,
                        self.obs_dim,
                        self.action_dim,
                        state.obs_dim(),
                        state.action_dim()
                    ),
                );
            }

            let plan = self.plan.clone();
            let cfg = self.gumbel_config;
            let num_det = self.num_determinizations;
            let obs_dim = self.obs_dim;
            let action_dim = self.action_dim;
            let policy_sample = self.policy_sample;
            let sample_temp = self.sample_temp;

            let pool_probe = compute.clone();
            let res = compute
                .spawn_cpu(move || {
                    let mut rng = StdRng::from_os_rng();
                    if policy_sample {
                        let chosen = Self::sample_policy_action(
                            &plan,
                            state.as_ref(),
                            action_dim,
                            sample_temp,
                            &mut rng,
                        )?;
                        return Ok(state.action_to_json(chosen));
                    }
                    let num_players = state.num_players();
                    let mut infer_err: Option<String> = None;
                    let chosen = run_determinized_gumbel_mcts(
                        state.as_ref(),
                        cfg,
                        num_det,
                        &mut rng,
                        |obs_flat, bsz| {
                            let allow_par = pool_probe.has_spare_capacity();
                            match Self::eval_batch_mode(
                                &plan,
                                obs_flat,
                                bsz,
                                obs_dim,
                                action_dim,
                                num_players,
                                allow_par,
                            ) {
                                Ok(pair) => pair,
                                Err(e) => {
                                    infer_err.get_or_insert(e);
                                    (vec![0.0; bsz * action_dim], vec![0.0; bsz * MAX_SEATS])
                                }
                            }
                        },
                    );
                    match infer_err {
                        Some(err) => Err(err),
                        None => Ok(state.action_to_json(chosen)),
                    }
                })
                .await;

            match res {
                Ok(Ok(action_json)) => BotDecision::plain(action_json),
                Ok(Err(err)) => BotDecision::fallback(
                    &ctx,
                    Some(format!("{} encountered inference error; used fallback move.", ctx.bot_name)),
                    format!("ONNX bot '{}' inference failed ({err}); falling back to HeuristicBot", self.model_name),
                ),
                Err(err) => BotDecision::fallback(
                    &ctx,
                    Some(format!("{} compute task failed; used fallback move.", ctx.bot_name)),
                    format!("ONNX bot '{}' compute error ({err}); falling back to HeuristicBot", self.model_name),
                ),
            }
        })
    }
}

fn read_onnx_meta(onnx_path: &Path) -> OnnxModelMeta {
    // Sibling `<stem>.meta.json` alongside `<stem>.onnx` inside `models/<game>/`.
    std::fs::read_to_string(onnx_path.with_extension("meta.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

// ======================================================================
// 4. Admin-Managed BotCatalog (read-only client view + built-in/custom ONNX + Ollama)
// ======================================================================

const MAX_ADMIN_LOGS: usize = 64;

#[derive(Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagItem>,
}

#[derive(Deserialize)]
struct OllamaTagItem {
    name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    details: Option<OllamaModelDetails>,
}

#[derive(Deserialize)]
struct OllamaModelDetails {
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    parameter_size: Option<String>,
    #[serde(default)]
    quantization_level: Option<String>,
}

fn format_ollama_description(item: &OllamaTagItem) -> String {
    let meta: Vec<&str> = item
        .details
        .as_ref()
        .map(|d| {
            [&d.family, &d.parameter_size, &d.quantization_level]
                .into_iter()
                .filter_map(|o| o.as_deref().map(str::trim).filter(|s| !s.is_empty()))
                .collect()
        })
        .unwrap_or_default();
    let size = (item.size > 0).then(|| format!("{:.1} GB", item.size as f64 / 1_073_741_824.0));
    match (meta.is_empty(), size) {
        (false, Some(sz)) => format!("{} ({sz})", meta.join(" · ")),
        (false, None) => meta.join(" · "),
        (true, Some(sz)) => format!("LLM model ({sz})"),
        (true, None) => "LLM model".to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OnnxFileFingerprint {
    onnx: FileStamp,
    meta: Option<FileStamp>,
}

fn read_file_stamp(path: &Path) -> Option<FileStamp> {
    let md = std::fs::metadata(path).ok()?;
    Some(FileStamp {
        len: md.len(),
        modified: md.modified().ok(),
    })
}

fn read_onnx_fingerprint(onnx_path: &Path) -> OnnxFileFingerprint {
    let onnx = read_file_stamp(onnx_path).unwrap_or(FileStamp {
        len: 0,
        modified: None,
    });
    let meta = read_file_stamp(&onnx_path.with_extension("meta.json"));
    OnnxFileFingerprint { onnx, meta }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStatus {
    Ready,
    Missing,
    Downloading,
    Error(String),
}

impl ModelStatus {
    fn label(&self) -> String {
        match self {
            Self::Ready => "READY".to_string(),
            Self::Missing => "MISSING".to_string(),
            Self::Downloading => "DOWNLOADING".to_string(),
            Self::Error(e) => format!("ERROR: {e}"),
        }
    }
}

#[derive(Debug, Clone)]
struct ModelRecord {
    name: String,
    game: Option<String>,
    is_builtin: bool,
    status: ModelStatus,
    path: Option<PathBuf>,
    meta: OnnxModelMeta,
    description: String,
    fingerprint: Option<OnnxFileFingerprint>,
}

#[derive(Clone)]
struct CachedOllamaTags {
    online: bool,
    models: Vec<(String, String)>,
    admin_notice: Option<String>,
}

impl Default for CachedOllamaTags {
    fn default() -> Self {
        Self {
            online: false,
            models: Vec::new(),
            admin_notice: Some("not probed yet".to_string()),
        }
    }
}

struct BotRegistryState {
    /// All known ONNX models (embedded built-ins + admin-added/scanned customs), keyed by model name.
    models: BTreeMap<String, ModelRecord>,
    /// Latest Ollama discovery state (updated ONLY at startup or by admin commands).
    ollama: CachedOllamaTags,
    /// Recent admin-visible warnings & error logs (hash mismatches, renames, download failures).
    admin_logs: VecDeque<String>,
}

impl BotRegistryState {
    fn push_log(&mut self, msg: String) {
        if self.admin_logs.len() >= MAX_ADMIN_LOGS {
            self.admin_logs.pop_front();
        }
        self.admin_logs.push_back(msg);
    }

    fn init_builtins(&mut self, builtins: &[BuiltinModelSpec], mcts_sims: usize, registry: Option<&GameRegistry>) {
        for spec in builtins {
            let game = resolve_game_from_meta_or_dir(&spec.meta, Some(spec.game_dir), registry);
            let desc = format_onnx_description(&spec.meta, spec.meta.size_bytes, mcts_sims, true);
            self.models
                .entry(spec.stem.to_string())
                .or_insert_with(|| ModelRecord {
                    name: spec.stem.to_string(),
                    game,
                    is_builtin: true,
                    status: ModelStatus::Missing,
                    path: None,
                    meta: spec.meta.clone(),
                    description: desc,
                    fingerprint: None,
                });
        }
    }
}

fn resolve_game_from_meta_or_dir(
    meta: &OnnxModelMeta,
    subdir_name: Option<&str>,
    registry: Option<&GameRegistry>,
) -> Option<String> {
    if let Some(g) = meta
        .game
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(
            registry
                .and_then(|reg| reg.get(g).ok().map(|f| f.name().to_string()))
                .unwrap_or_else(|| g.to_string()),
        );
    }
    subdir_name.map(|dir| {
        registry
            .and_then(|reg| reg.get(dir).ok().map(|f| f.name().to_string()))
            .unwrap_or_else(|| dir.to_string())
    })
}

fn collect_custom_model_files(models_dir: &Path) -> Vec<(String, PathBuf, OnnxModelMeta, Option<String>)> {
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut seen: BTreeMap<String, (PathBuf, OnnxModelMeta, Option<String>)> = BTreeMap::new();

    let mut visit_dir = |dir: &Path, subdir: Option<String>| {
        let Ok(sub_entries) = std::fs::read_dir(dir) else {
            return;
        };
        for sub in sub_entries.flatten() {
            let sp = sub.path();
            if !sp.is_file() {
                continue;
            }
            let Some(fname) = sp.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(stem) = fname.strip_suffix(".meta.json")
                && !stem.is_empty()
            {
                let meta: OnnxModelMeta = std::fs::read_to_string(&sp)
                    .ok()
                    .and_then(|raw| serde_json::from_str(&raw).ok())
                    .unwrap_or_default();
                let sibling_onnx = sp.with_file_name(format!("{stem}.onnx"));
                let onnx_path = if sibling_onnx.is_file() {
                    Some(sibling_onnx)
                } else {
                    meta.local_path
                        .as_deref()
                        .map(PathBuf::from)
                        .filter(|p| p.is_file())
                };
                if let Some(path) = onnx_path {
                    seen.insert(stem.to_string(), (path, meta, subdir.clone()));
                }
            } else if sp
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
                && let Some(stem) = sp.file_stem().and_then(|s| s.to_str()).map(str::trim)
                && !stem.is_empty()
            {
                seen.entry(stem.to_string()).or_insert_with(|| {
                    let meta = read_onnx_meta(&sp);
                    (sp, meta, subdir.clone())
                });
            }
        }
    };

    visit_dir(models_dir, None);
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && let Some(dir_name) = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.starts_with('.'))
                .map(str::to_string)
        {
            visit_dir(&path, Some(dir_name));
        }
    }

    seen.into_iter()
        .map(|(stem, (path, meta, subdir))| (stem, path, meta, subdir))
        .collect()
}

fn heuristic_entry(game_filter: Option<&str>, registry: Option<&GameRegistry>) -> BotCatalogEntry {
    let heur_desc = match game_filter {
        Some(g) => registry
            .and_then(|reg| reg.heuristic_description(g))
            .unwrap_or_else(|| format!("Built-in fast rule-based bot ({g})")),
        None => "Built-in fast rule-based bot".to_string(),
    };
    BotCatalogEntry {
        id: 0,
        name: "heuristic".to_string(),
        kind: "builtin".to_string(),
        description: heur_desc,
        game: None,
        model_path: None,
    }
}

type OnnxCacheEntry = (OnnxFileFingerprint, Arc<OnceCell<Arc<OnnxMctsBot>>>);

#[derive(Clone)]
pub struct BotCatalog {
    http: reqwest::Client,
    ollama_url: String,
    ollama_timeout: Duration,
    models_dir: PathBuf,
    mcts_sims: usize,
    compute: Option<ComputePool>,
    registry: Option<GameRegistry>,
    builtins: Arc<Vec<BuiltinModelSpec>>,
    onnx_cache: Arc<std::sync::Mutex<HashMap<PathBuf, OnnxCacheEntry>>>,
    state: Arc<RwLock<BotRegistryState>>,
    sync_lock: Arc<Mutex<()>>,
}

impl BotCatalog {
    pub fn new(ollama_url: impl Into<String>, ollama_timeout: Duration) -> Self {
        let http = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let builtins = Arc::new(builtin_models());
        let mut init_state = BotRegistryState {
            models: BTreeMap::new(),
            ollama: CachedOllamaTags::default(),
            admin_logs: VecDeque::new(),
        };
        init_state.init_builtins(&builtins, 64, None);
        Self {
            http,
            ollama_url: ollama_url.into().trim_end_matches('/').to_string(),
            ollama_timeout,
            models_dir: default_models_cache_dir(),
            mcts_sims: 64,
            compute: None,
            registry: None,
            builtins,
            onnx_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
            state: Arc::new(RwLock::new(init_state)),
            sync_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn with_models_dir(mut self, dir: impl Into<PathBuf>, mcts_sims: usize) -> Self {
        self.models_dir = dir.into();
        self.mcts_sims = mcts_sims;
        if let Ok(mut st) = self.state.write() {
            for rec in st.models.values_mut() {
                if rec.is_builtin {
                    rec.description = format_onnx_description(
                        &rec.meta,
                        rec.meta.size_bytes,
                        self.mcts_sims,
                        true,
                    );
                }
            }
        }
        self
    }

    /// Attach a dedicated `ComputePool` for offloading ONNX graph loading & optimization.
    pub fn with_compute_pool(mut self, compute: ComputePool) -> Self {
        self.compute = Some(compute);
        self
    }

    /// Attach the server's `GameRegistry` for game-agnostic ONNX game resolution and descriptions.
    pub fn with_registry(mut self, registry: GameRegistry) -> Self {
        if let Ok(mut st) = self.state.write() {
            for spec in self.builtins.iter() {
                if let Some(rec) = st.models.get_mut(spec.stem) {
                    rec.game = resolve_game_from_meta_or_dir(
                        &spec.meta,
                        Some(spec.game_dir),
                        Some(&registry),
                    );
                }
            }
        }
        self.registry = Some(registry);
        self
    }

    pub fn ollama_url(&self) -> &str {
        &self.ollama_url
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    fn read_state(&self) -> std::sync::RwLockReadGuard<'_, BotRegistryState> {
        self.state.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write_state(&self) -> std::sync::RwLockWriteGuard<'_, BotRegistryState> {
        self.state.write().unwrap_or_else(|e| e.into_inner())
    }

    fn record_admin_warn(&self, msg: String) {
        warn!("{msg}");
        self.write_state().push_log(msg);
    }

    fn record_admin_info(&self, msg: String) {
        info!("{msg}");
        self.write_state().push_log(msg);
    }

    /// Startup initialization invoked once by `boardgame-server`:
    /// - When `auto_load` is `true`: checks/verifies built-in models in cache (renaming corrupt
    ///   files and downloading missing/corrupt ones), loads persisted custom models in `models_dir`,
    ///   and probes Ollama once.
    /// - When `auto_load` is `false` (`--no-auto-models`): performs zero disk/network probing;
    ///   admin adds/pulls models explicitly via console commands.
    pub async fn sync_startup(&self, auto_load: bool) {
        if !auto_load {
            let mut st = self.write_state();
            st.ollama = CachedOllamaTags {
                online: false,
                models: Vec::new(),
                admin_notice: Some("disabled at startup (--no-auto-models)".to_string()),
            };
            st.push_log(
                "Startup auto-load disabled (--no-auto-models); use admin `model` / `ollama` / `refresh` commands to add bots."
                    .to_string(),
            );
            info!("Auto model loading disabled (--no-auto-models); only 'heuristic' is active.");
            return;
        }

        let _sync_guard = self.sync_lock.lock().await;
        info!(
            "Syncing built-in ONNX models (cache: '{}') and probing Ollama ({})...",
            self.models_dir.display(),
            self.ollama_url
        );

        let builtin_fut = self.sync_builtins_inner(true, false, None);
        let ollama_fut = self.probe_ollama_inner();
        let (_, _) = tokio::join!(builtin_fut, ollama_fut);
        self.scan_custom_models_inner().await;
        self.prune_stale_onnx_cache();
    }

    async fn sync_builtins_inner(
        &self,
        auto_download: bool,
        force_download: bool,
        only_target: Option<&str>,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        let target_q = only_target
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
            .map(str::to_lowercase);

        for spec in self.builtins.iter() {
            if let Some(q) = &target_q {
                let stem_low = spec.stem.to_lowercase();
                let full_low = format!("{}/{}", spec.game_dir, spec.stem).to_lowercase();
                if stem_low != *q && full_low != *q && !stem_low.starts_with(q) {
                    continue;
                }
            }

            let dest = self
                .models_dir
                .join(spec.game_dir)
                .join(format!("{}.onnx", spec.stem));
            let expected_size = spec.meta.size_bytes;
            let expected_sha = spec.meta.sha256.as_deref();
            let game = resolve_game_from_meta_or_dir(
                &spec.meta,
                Some(spec.game_dir),
                self.registry.as_ref(),
            );

            let check_path = dest.clone();
            let exp_sha_owned = expected_sha.map(str::to_string);
            let verify_res = if force_download {
                VerifyOutcome::Missing
            } else {
                tokio::task::spawn_blocking(move || {
                    verify_onnx_file(&check_path, expected_size, exp_sha_owned.as_deref())
                })
                .await
                .unwrap_or(VerifyOutcome::Missing)
            };

            match verify_res {
                VerifyOutcome::Ok => {
                    let fp = read_onnx_fingerprint(&dest);
                    let disk_sz = std::fs::metadata(&dest).ok().map(|m| m.len());
                    let desc = format_onnx_description(&spec.meta, disk_sz, self.mcts_sims, true);
                    let mut st = self.write_state();
                    st.models.insert(
                        spec.stem.to_string(),
                        ModelRecord {
                            name: spec.stem.to_string(),
                            game,
                            is_builtin: true,
                            status: ModelStatus::Ready,
                            path: Some(dest.clone()),
                            meta: spec.meta.clone(),
                            description: desc,
                            fingerprint: Some(fp),
                        },
                    );
                    lines.push(format!("[OK]   {} (cached & verified)", spec.stem));
                }
                VerifyOutcome::Mismatch(reason) => {
                    let rename_note = match quarantine_corrupt_file(&dest) {
                        Ok(moved) => format!(
                            "[Model] Built-in '{}' failed integrity check ({reason}); renamed '{}' -> '{}'",
                            spec.stem,
                            dest.display(),
                            moved.display()
                        ),
                        Err(e) => format!(
                            "[Model] Built-in '{}' failed integrity check ({reason}); failed to rename '{}': {e}",
                            spec.stem,
                            dest.display()
                        ),
                    };
                    self.record_admin_warn(rename_note.clone());
                    if auto_download {
                        let res = self
                            .download_builtin_entry(spec, &dest, game, &mut lines)
                            .await;
                        if let Err(err) = res {
                            lines.push(format!("[FAIL] {} ({err})", spec.stem));
                        }
                    } else {
                        let mut st = self.write_state();
                        if let Some(rec) = st.models.get_mut(spec.stem) {
                            rec.status = ModelStatus::Error(reason.clone());
                            rec.path = None;
                            rec.fingerprint = None;
                        }
                        lines.push(format!("[WARN] {} quarantined ({reason})", spec.stem));
                    }
                }
                VerifyOutcome::Missing => {
                    if auto_download {
                        if force_download && dest.is_file() {
                            let _ = quarantine_corrupt_file(&dest);
                        }
                        let res = self
                            .download_builtin_entry(spec, &dest, game, &mut lines)
                            .await;
                        if let Err(err) = res {
                            lines.push(format!("[FAIL] {} ({err})", spec.stem));
                        }
                    } else {
                        let mut st = self.write_state();
                        if let Some(rec) = st.models.get_mut(spec.stem) {
                            rec.status = ModelStatus::Missing;
                            rec.path = None;
                            rec.fingerprint = None;
                        }
                        lines.push(format!("[MISS] {} (not cached)", spec.stem));
                    }
                }
            }
        }
        lines
    }

    async fn download_builtin_entry(
        &self,
        spec: &BuiltinModelSpec,
        dest: &Path,
        game: Option<String>,
        lines: &mut Vec<String>,
    ) -> Result<(), String> {
        let Some(url) = spec
            .meta
            .download_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            let msg = format!(
                "[Model] Built-in '{}' is missing and has no download_url in embedded metadata",
                spec.stem
            );
            self.record_admin_warn(msg.clone());
            let mut st = self.write_state();
            if let Some(rec) = st.models.get_mut(spec.stem) {
                rec.status = ModelStatus::Error("no download_url".to_string());
                rec.path = None;
                rec.fingerprint = None;
            }
            return Err("no download_url".to_string());
        };

        {
            let mut st = self.write_state();
            if let Some(rec) = st.models.get_mut(spec.stem) {
                rec.status = ModelStatus::Downloading;
            }
        }

        info!("[Model] Downloading built-in '{}' -> '{}'...", spec.stem, dest.display());
        match download_onnx_atomic(
            &self.http,
            url,
            dest,
            spec.meta.size_bytes,
            spec.meta.sha256.as_deref(),
        )
        .await
        {
            Ok((bytes, _sha)) => {
                let fp = read_onnx_fingerprint(dest);
                let desc = format_onnx_description(&spec.meta, Some(bytes), self.mcts_sims, true);
                {
                    let mut st = self.write_state();
                    st.models.insert(
                        spec.stem.to_string(),
                        ModelRecord {
                            name: spec.stem.to_string(),
                            game,
                            is_builtin: true,
                            status: ModelStatus::Ready,
                            path: Some(dest.to_path_buf()),
                            meta: spec.meta.clone(),
                            description: desc,
                            fingerprint: Some(fp),
                        },
                    );
                }
                let ok_msg = format!(
                    "[Model] Built-in '{}' ready ({}, verified SHA-256)",
                    spec.stem,
                    format_bytes(bytes)
                );
                self.record_admin_info(ok_msg);
                lines.push(format!("[OK]   {} downloaded ({})", spec.stem, format_bytes(bytes)));
                Ok(())
            }
            Err(err) => {
                let warn_msg = format!("[Model] Failed to download built-in '{}': {err}", spec.stem);
                self.record_admin_warn(warn_msg);
                let mut st = self.write_state();
                if let Some(rec) = st.models.get_mut(spec.stem) {
                    rec.status = ModelStatus::Error(err.clone());
                    rec.path = None;
                    rec.fingerprint = None;
                }
                Err(err)
            }
        }
    }

    async fn scan_custom_models_inner(&self) {
        let dir = self.models_dir.clone();
        let builtin_stems: std::collections::HashSet<String> = self
            .builtins
            .iter()
            .map(|b| b.stem.to_string())
            .collect();
        let found = tokio::task::spawn_blocking(move || collect_custom_model_files(&dir))
            .await
            .unwrap_or_default();

        let mut custom_records = Vec::new();
        for (stem, path, meta, subdir) in found {
            if builtin_stems.contains(&stem) {
                continue;
            }
            let verify_path = path.clone();
            let exp_size = meta.size_bytes;
            let exp_sha = meta.sha256.clone();
            let check = tokio::task::spawn_blocking(move || {
                verify_onnx_file(&verify_path, exp_size, exp_sha.as_deref())
            })
            .await
            .unwrap_or(VerifyOutcome::Missing);

            let game = resolve_game_from_meta_or_dir(&meta, subdir.as_deref(), self.registry.as_ref());
            match check {
                VerifyOutcome::Ok => {
                    let fp = read_onnx_fingerprint(&path);
                    let disk_sz = std::fs::metadata(&path).ok().map(|m| m.len());
                    let desc = format_onnx_description(&meta, disk_sz, self.mcts_sims, false);
                    custom_records.push(ModelRecord {
                        name: stem,
                        game,
                        is_builtin: false,
                        status: ModelStatus::Ready,
                        path: Some(path),
                        meta,
                        description: desc,
                        fingerprint: Some(fp),
                    });
                }
                VerifyOutcome::Mismatch(reason) => {
                    let warn_msg = format!(
                        "[Model] Custom model '{}' at '{}' failed integrity check ({reason}); skipped",
                        stem,
                        path.display()
                    );
                    self.record_admin_warn(warn_msg);
                    custom_records.push(ModelRecord {
                        name: stem,
                        game,
                        is_builtin: false,
                        status: ModelStatus::Error(reason),
                        path: None,
                        meta: meta.clone(),
                        description: format_onnx_description(&meta, meta.size_bytes, self.mcts_sims, false),
                        fingerprint: None,
                    });
                }
                VerifyOutcome::Missing => {}
            }
        }

        let mut st = self.write_state();
        st.models.retain(|_, rec| rec.is_builtin);
        for rec in custom_records {
            st.models.insert(rec.name.clone(), rec);
        }
    }

    async fn probe_ollama_inner(&self) -> CachedOllamaTags {
        let (online, models, admin_notice) = match self
            .http
            .get(format!("{}/api/tags", self.ollama_url))
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => match r.json::<OllamaTagsResponse>().await {
                Ok(mut parsed) => {
                    parsed.models.sort_by(|a, b| a.name.cmp(&b.name));
                    let items: Vec<(String, String)> = parsed
                        .models
                        .into_iter()
                        .map(|m| {
                            let desc = format_ollama_description(&m);
                            (m.name, desc)
                        })
                        .collect();
                    let notice = items.is_empty().then(|| "no models pulled yet".to_string());
                    (true, items, notice)
                }
                Err(e) => (false, Vec::new(), Some(format!("failed to parse /api/tags: {e}"))),
            },
            Ok(r) => (false, Vec::new(), Some(format!("HTTP {}", r.status()))),
            Err(_) => (
                false,
                Vec::new(),
                Some("unreachable (start `ollama serve`)".to_string()),
            ),
        };

        let fresh = CachedOllamaTags {
            online,
            models,
            admin_notice,
        };
        self.write_state().ollama = fresh.clone();
        fresh
    }

    fn prune_stale_onnx_cache(&self) {
        let current_fps: HashMap<PathBuf, OnnxFileFingerprint> = {
            let st = self.read_state();
            st.models
                .values()
                .filter(|r| r.status == ModelStatus::Ready)
                .filter_map(|r| Some((r.path.clone()?, r.fingerprint?)))
                .collect()
        };
        if let Ok(mut cache) = self.onnx_cache.lock() {
            cache.retain(|path, (fp, _)| current_fps.get(path) == Some(fp));
        }
    }

    /// Pure in-memory read-only snapshot for clients (`bot.list`) and admin queries.
    /// Never performs disk scans, ONNX downloads, or Ollama HTTP requests.
    pub fn snapshot_for_game(&self, game_filter: Option<&str>) -> BotCatalogSnapshot {
        let mut bots = vec![heuristic_entry(game_filter, self.registry.as_ref())];
        let st = self.read_state();

        let mut onnx_model_count = 0usize;
        for rec in st.models.values() {
            if rec.status != ModelStatus::Ready {
                continue;
            }
            let Some(path) = &rec.path else {
                continue;
            };
            if let Some(filter) = game_filter {
                match rec.game.as_deref() {
                    Some(g) if g.eq_ignore_ascii_case(filter) => {}
                    _ => continue,
                }
            }
            onnx_model_count += 1;
            bots.push(BotCatalogEntry {
                id: bots.len(),
                name: rec.name.clone(),
                kind: "onnx".to_string(),
                description: rec.description.clone(),
                game: rec.game.clone(),
                model_path: Some(path.clone()),
            });
        }

        let ollama_model_count = st.ollama.models.len();
        for (name, desc) in &st.ollama.models {
            bots.push(BotCatalogEntry {
                id: bots.len(),
                name: name.clone(),
                kind: "ollama".to_string(),
                description: desc.clone(),
                game: None,
                model_path: None,
            });
        }

        BotCatalogSnapshot {
            bots,
            onnx_model_count,
            models_dir: self.models_dir.display().to_string(),
            mcts_sims: self.mcts_sims,
            ollama_online: st.ollama.online,
            ollama_url: self.ollama_url.clone(),
            ollama_model_count,
            admin_notice: st.ollama.admin_notice.clone(),
        }
    }

    pub async fn list_available(&self) -> BotCatalogSnapshot {
        self.snapshot_for_game(None)
    }

    /// Pure read-only lookup of server-registered bots compatible with `game_filter`.
    pub async fn list_available_for_game(&self, game_filter: Option<&str>) -> BotCatalogSnapshot {
        self.snapshot_for_game(game_filter)
    }

    /// Admin-only refresh: re-verifies local cache (without auto-downloading), re-scans custom
    /// models in `models_dir`, and re-probes Ollama `/api/tags`.
    /// Pass `force_reload_onnx = true` to evict all cached ONNX runtime plans unconditionally.
    pub async fn refresh(&self, force_reload_onnx: bool) -> BotCatalogSnapshot {
        let _sync_guard = self.sync_lock.lock().await;
        if force_reload_onnx
            && let Ok(mut cache) = self.onnx_cache.lock()
        {
            cache.clear();
        }
        let (_, _) = tokio::join!(
            self.sync_builtins_inner(false, false, None),
            self.probe_ollama_inner(),
        );
        self.scan_custom_models_inner().await;
        self.prune_stale_onnx_cache();
        self.snapshot_for_game(None)
    }

    /// Admin-only Ollama re-probe (used after `ollama pull/rm` without touching ONNX models).
    pub async fn refresh_ollama(&self) -> BotCatalogSnapshot {
        let _sync_guard = self.sync_lock.lock().await;
        self.probe_ollama_inner().await;
        self.snapshot_for_game(None)
    }

    /// Admin-only command: verify & download built-in ONNX model(s) from embedded metadata into cache.
    pub async fn pull_builtin_models(
        &self,
        target: Option<&str>,
        force: bool,
    ) -> Result<String, String> {
        let _sync_guard = self.sync_lock.lock().await;
        let lines = self.sync_builtins_inner(true, force, target).await;
        self.prune_stale_onnx_cache();
        if lines.is_empty() {
            let names: Vec<&str> = self.builtins.iter().map(|b| b.stem).collect();
            return Err(format!(
                "No built-in model matched '{}'. Built-in models: {}",
                target.unwrap_or(""),
                names.join(", ")
            ));
        }
        Ok(lines.join("\n"))
    }

    /// Admin-only command: add/register an ONNX model from an external `.meta.json` manifest.
    pub async fn add_onnx_from_meta(&self, meta_path: &Path) -> Result<String, String> {
        let raw = std::fs::read_to_string(meta_path)
            .map_err(|e| format!("failed to read '{}': {e}", meta_path.display()))?;
        let mut meta: OnnxModelMeta = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid meta.json '{}': {e}", meta_path.display()))?;

        let fname = meta_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "invalid meta.json filename".to_string())?;
        let stem = fname
            .strip_suffix(".meta.json")
            .or_else(|| fname.strip_suffix(".json"))
            .unwrap_or(fname)
            .trim()
            .to_string();
        if stem.is_empty() {
            return Err("cannot derive model name from meta.json filename".to_string());
        }

        let canonical_game = self.validate_game_name(
            meta.game
                .as_deref()
                .ok_or_else(|| "meta.json must specify a 'game' field".to_string())?,
        )?;
        meta.game = Some(canonical_game.clone());

        let game_subdir = canonical_game.to_lowercase();
        let cache_dest = self
            .models_dir
            .join(&game_subdir)
            .join(format!("{stem}.onnx"));

        let sibling_onnx = meta_path.with_file_name(format!("{stem}.onnx"));
        let onnx_path = if sibling_onnx.is_file() {
            sibling_onnx
        } else if let Some(lp) = meta.local_path.as_deref().map(PathBuf::from).filter(|p| p.is_file()) {
            lp
        } else if let Some(url) = meta.download_url.clone().filter(|u| !u.trim().is_empty()) {
            let check = verify_onnx_file(&cache_dest, meta.size_bytes, meta.sha256.as_deref());
            match check {
                VerifyOutcome::Ok => cache_dest.clone(),
                VerifyOutcome::Mismatch(reason) => {
                    let note = match quarantine_corrupt_file(&cache_dest) {
                        Ok(moved) => format!(
                            "[Model] '{}' failed integrity check ({reason}); renamed to '{}'",
                            stem,
                            moved.display()
                        ),
                        Err(e) => format!(
                            "[Model] '{}' failed integrity check ({reason}); rename failed: {e}",
                            stem
                        ),
                    };
                    self.record_admin_warn(note);
                    download_onnx_atomic(
                        &self.http,
                        &url,
                        &cache_dest,
                        meta.size_bytes,
                        meta.sha256.as_deref(),
                    )
                    .await?;
                    cache_dest.clone()
                }
                VerifyOutcome::Missing => {
                    download_onnx_atomic(
                        &self.http,
                        &url,
                        &cache_dest,
                        meta.size_bytes,
                        meta.sha256.as_deref(),
                    )
                    .await?;
                    cache_dest.clone()
                }
            }
        } else {
            return Err(format!(
                "No sibling '{}' found and meta.json has no 'download_url' or 'local_path'",
                sibling_onnx.display()
            ));
        };

        // Verify optional integrity fields for local files too.
        if let VerifyOutcome::Mismatch(reason) =
            verify_onnx_file(&onnx_path, meta.size_bytes, meta.sha256.as_deref())
        {
            return Err(format!(
                "Integrity check failed for '{}': {reason}",
                onnx_path.display()
            ));
        }

        self.inspect_validate_and_register(stem, canonical_game, onnx_path, meta)
            .await
    }

    /// Admin-only command: add/register an ONNX model directly from `<game> <local_path_or_url>`
    /// with automatic file-size, parameter-count, and I/O dimension detection.
    pub async fn add_onnx_direct(
        &self,
        game: &str,
        source: &str,
        custom_name: Option<&str>,
        inference_mode: Option<&str>,
        temperature: Option<f32>,
        description: Option<&str>,
    ) -> Result<String, String> {
        let canonical_game = self.validate_game_name(game)?;
        let src = source.trim();
        if src.is_empty() {
            return Err("Specify a local .onnx path or http(s):// URL".to_string());
        }
        let is_url = src.starts_with("http://") || src.starts_with("https://");

        let stem = if let Some(n) = custom_name.map(str::trim).filter(|s| !s.is_empty()) {
            n.to_string()
        } else {
            derive_stem_from_source(src)
                .ok_or_else(|| format!("Cannot infer model name from '{src}'; pass --name <name>"))?
        };
        if stem.chars().any(|c| c.is_whitespace() || c == '/' || c == '\\') {
            return Err(format!("Invalid model name '{stem}'"));
        }

        let game_subdir = canonical_game.to_lowercase();
        let (onnx_path, download_url) = if is_url {
            let dest = self
                .models_dir
                .join(&game_subdir)
                .join(format!("{stem}.onnx"));
            download_onnx_atomic(&self.http, src, &dest, None, None).await?;
            (dest, Some(src.to_string()))
        } else {
            let p = PathBuf::from(src);
            if !p.is_file() {
                return Err(format!("ONNX file not found: '{}'", p.display()));
            }
            let abs = std::fs::canonicalize(&p).unwrap_or(p);
            (abs, None)
        };

        let meta = OnnxModelMeta {
            game: Some(canonical_game.clone()),
            description: description
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            inference_mode: inference_mode
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            temperature,
            download_url,
            ..OnnxModelMeta::default()
        };

        self.inspect_validate_and_register(stem, canonical_game, onnx_path, meta)
            .await
    }

    async fn inspect_validate_and_register(
        &self,
        stem: String,
        canonical_game: String,
        onnx_path: PathBuf,
        mut meta: OnnxModelMeta,
    ) -> Result<String, String> {
        let inspect_path = onnx_path.clone();
        let load_name = stem.clone();
        let load_meta = meta.clone();
        let sims = self.mcts_sims;

        // Offload protobuf inspection + tract-onnx compilation/optimization off Tokio IO threads.
        let (inspection, loaded_bot) = if let Some(pool) = &self.compute {
            pool.spawn_cpu(move || {
                let insp = inspect_onnx_file(&inspect_path)?;
                let mut m = load_meta;
                if m.obs_dim.is_none() {
                    m.obs_dim = insp.obs_dim;
                }
                let bot = OnnxMctsBot::load_with_meta(&load_name, &inspect_path, m, sims)?;
                Ok::<_, String>((insp, bot))
            })
            .await
            .map_err(|e| format!("compute pool error: {e}"))??
        } else {
            tokio::task::spawn_blocking(move || {
                let insp = inspect_onnx_file(&inspect_path)?;
                let mut m = load_meta;
                if m.obs_dim.is_none() {
                    m.obs_dim = insp.obs_dim;
                }
                let bot = OnnxMctsBot::load_with_meta(&load_name, &inspect_path, m, sims)?;
                Ok::<_, String>((insp, bot))
            })
            .await
            .map_err(|e| format!("inspect/load task failed: {e}"))??
        };

        meta.game = Some(canonical_game.clone());
        meta.size_bytes = Some(inspection.size_bytes);
        if meta.parameters.is_none() && inspection.parameters > 0 {
            meta.parameters = Some(inspection.parameters);
        }
        meta.obs_dim = Some(loaded_bot.obs_dim);
        meta.action_dim = Some(loaded_bot.action_dim);
        if meta.value_dim.is_none() {
            meta.value_dim = inspection.value_dim;
        }
        if meta.sha256.as_deref().is_none_or(|s| s.trim().is_empty()) {
            meta.sha256 = Some(inspection.sha256.clone());
        }

        // Enrich description with auto-detected parameter count and file size when omitted.
        let param_str = meta
            .parameters
            .filter(|&p| p > 0)
            .map(format_param_count)
            .unwrap_or_else(|| "?".to_string());
        let size_str = format_bytes(inspection.size_bytes);
        let auto_desc = match meta
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(user_desc) => {
                if user_desc.contains(&param_str) || user_desc.contains(&size_str) {
                    user_desc.to_string()
                } else {
                    format!("{user_desc} ({param_str}, {size_str})")
                }
            }
            None => format!("{canonical_game} ONNX ({param_str}, {size_str})"),
        };
        meta.description = Some(auto_desc);

        // Persist `.meta.json` under `models_dir/<game>/` so admin-added models survive restarts.
        let game_dir = self.models_dir.join(canonical_game.to_lowercase());
        let expected_cache_onnx = game_dir.join(format!("{stem}.onnx"));
        if onnx_path != expected_cache_onnx {
            meta.local_path = Some(onnx_path.display().to_string());
        }
        if std::fs::create_dir_all(&game_dir).is_ok()
            && let Ok(serialized) = serde_json::to_string_pretty(&meta)
        {
            let _ = std::fs::write(game_dir.join(format!("{stem}.meta.json")), serialized);
        }

        let fp = read_onnx_fingerprint(&onnx_path);
        let is_builtin = self.builtins.iter().any(|b| b.stem == stem);
        let display_desc = format_onnx_description(&meta, Some(inspection.size_bytes), self.mcts_sims, is_builtin);

        // Warm the runtime cache with the validated `Arc<OnnxMctsBot>`.
        let warm_cell = Arc::new(OnceCell::new());
        let _ = warm_cell.set(Arc::new(loaded_bot));
        if let Ok(mut cache) = self.onnx_cache.lock() {
            cache.insert(onnx_path.clone(), (fp, warm_cell));
        }

        {
            let mut st = self.write_state();
            st.models.insert(
                stem.clone(),
                ModelRecord {
                    name: stem.clone(),
                    game: Some(canonical_game.clone()),
                    is_builtin,
                    status: ModelStatus::Ready,
                    path: Some(onnx_path.clone()),
                    meta: meta.clone(),
                    description: display_desc.clone(),
                    fingerprint: Some(fp),
                },
            );
        }

        let summary = format!(
            "Added ONNX model '{stem}' [{canonical_game}] — {param_str} params, {size_str}, obs={} -> act={}, sha256={}... ({display_desc})",
            meta.obs_dim.unwrap_or(0),
            meta.action_dim.unwrap_or(0),
            &inspection.sha256[..inspection.sha256.len().min(12)],
        );
        self.record_admin_info(summary.clone());
        Ok(summary)
    }

    /// Admin-only command: remove/unregister an ONNX model from active server bots.
    pub fn remove_onnx(&self, name: &str) -> Result<String, String> {
        let q = name.trim();
        if q.is_empty() {
            return Err("Usage: model rm <model_name>".to_string());
        }
        let mut st = self.write_state();
        let key = st
            .models
            .keys()
            .find(|k| k.eq_ignore_ascii_case(q))
            .cloned()
            .ok_or_else(|| format!("No registered ONNX model named '{q}'"))?;
        let rec = st.models.get_mut(&key).unwrap();
        let old_path = rec.path.take();
        rec.fingerprint = None;
        let was_builtin = rec.is_builtin;
        let game_opt = rec.game.clone();
        if was_builtin {
            rec.status = ModelStatus::Missing;
        } else {
            st.models.remove(&key);
        }
        drop(st);

        if let Some(p) = old_path
            && let Ok(mut cache) = self.onnx_cache.lock()
        {
            cache.remove(&p);
        }
        if !was_builtin
            && let Some(g) = game_opt
        {
            let persisted_meta = self
                .models_dir
                .join(g.to_lowercase())
                .join(format!("{key}.meta.json"));
            let _ = std::fs::remove_file(persisted_meta);
        }
        let msg = format!("Removed ONNX model '{key}' from active bots.");
        self.record_admin_info(msg.clone());
        Ok(msg)
    }

    fn validate_game_name(&self, raw: &str) -> Result<String, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Game name cannot be empty".to_string());
        }
        if let Some(reg) = &self.registry {
            reg.get(trimmed)
                .map(|f| f.name().to_string())
                .map_err(|e| format!("Unknown game '{trimmed}': {e}"))
        } else {
            Ok(trimmed.to_string())
        }
    }

    /// Detailed admin status report of all built-in & custom ONNX models plus recent warnings/errors.
    pub fn format_model_status(&self) -> String {
        let st = self.read_state();
        let mut lines = vec![format!(
            "ONNX Model Cache: {} (MCTS sims={})",
            self.models_dir.display(),
            self.mcts_sims
        )];
        if st.models.is_empty() {
            lines.push("  (no models registered)".to_string());
        } else {
            lines.push(format!(
                "  {:<26} {:<12} {:<10} {:<9} {:<9} STATUS",
                "MODEL", "GAME", "SOURCE", "PARAMS", "SIZE"
            ));
            for rec in st.models.values() {
                let game = rec.game.as_deref().unwrap_or("-");
                let src = if rec.is_builtin { "built-in" } else { "custom" };
                let params = rec
                    .meta
                    .parameters
                    .filter(|&p| p > 0)
                    .map(format_param_count)
                    .unwrap_or_else(|| "-".to_string());
                let size = rec
                    .path
                    .as_ref()
                    .and_then(|p| std::fs::metadata(p).ok().map(|m| m.len()))
                    .or(rec.meta.size_bytes)
                    .filter(|&s| s > 0)
                    .map(format_bytes)
                    .unwrap_or_else(|| "-".to_string());
                lines.push(format!(
                    "  {:<26} {:<12} {:<10} {:<9} {:<9} {}",
                    rec.name,
                    game,
                    src,
                    params,
                    size,
                    rec.status.label()
                ));
            }
        }
        if !st.admin_logs.is_empty() {
            lines.push("Recent Model Events & Warnings:".to_string());
            for entry in st.admin_logs.iter().rev().take(10).rev() {
                lines.push(format!("  - {entry}"));
            }
        }
        lines.join("\n")
    }

    /// Single-flight offloaded ONNX model loader: prevents blocking Tokio IO threads and
    /// deduplicates concurrent loads of the same `.onnx` file.
    async fn load_or_get_onnx(&self, name: &str, path: &Path) -> Result<Arc<OnnxMctsBot>, String> {
        let (expected_fp, meta_override) = {
            let st = self.read_state();
            st.models
                .get(name)
                .map(|r| (r.fingerprint, Some(r.meta.clone())))
                .unwrap_or((None, None))
        };

        let cell = {
            let mut g = self
                .onnx_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((fp, existing)) = g.get(path)
                && expected_fp.is_none_or(|efp| *fp == efp)
            {
                existing.clone()
            } else {
                let fp = expected_fp.unwrap_or(OnnxFileFingerprint {
                    onnx: FileStamp {
                        len: 0,
                        modified: None,
                    },
                    meta: None,
                });
                let fresh = Arc::new(OnceCell::new());
                g.insert(path.to_path_buf(), (fp, fresh.clone()));
                fresh
            }
        };

        let bot = cell
            .get_or_try_init(|| async {
                let model_name = name.to_string();
                let model_path = path.to_path_buf();
                let sims = self.mcts_sims;
                let meta = meta_override.unwrap_or_else(|| read_onnx_meta(&model_path));
                let loaded = if let Some(pool) = &self.compute {
                    pool.spawn_cpu(move || {
                        OnnxMctsBot::load_with_meta(&model_name, &model_path, meta, sims)
                    })
                    .await
                    .map_err(|e| format!("ONNX load compute error: {e}"))??
                } else {
                    tokio::task::spawn_blocking(move || {
                        OnnxMctsBot::load_with_meta(&model_name, &model_path, meta, sims)
                    })
                    .await
                    .map_err(|e| format!("ONNX load task failed: {e}"))??
                };
                Ok::<Arc<OnnxMctsBot>, String>(Arc::new(loaded))
            })
            .await?;

        Ok(bot.clone())
    }

    pub async fn create_bot(&self, target: &str) -> Result<(BotCatalogEntry, Arc<dyn BotAgent>), String> {
        self.create_bot_for_game(target, None).await
    }

    pub async fn create_bot_for_game(
        &self,
        target: &str,
        game_filter: Option<&str>,
    ) -> Result<(BotCatalogEntry, Arc<dyn BotAgent>), String> {
        let query = target.trim();
        if query.is_empty() {
            return Err("Specify a bot id or name (run `bot list` to see available bots)".to_string());
        }

        // Zero-IO fast path for the built-in heuristic bot (id=0)
        if query == "0" || query.eq_ignore_ascii_case("heuristic") {
            return Ok((
                heuristic_entry(game_filter, self.registry.as_ref()),
                Arc::new(HeuristicBot),
            ));
        }

        let snap = self.snapshot_for_game(game_filter);

        let matched = if let Ok(id_num) = query.parse::<usize>() {
            snap.bots.iter().find(|b| b.id == id_num).cloned()
        } else {
            let low = query.to_lowercase();
            snap.bots
                .iter()
                .find(|b| b.name.to_lowercase() == low)
                .cloned()
                .or_else(|| {
                    let hits: Vec<_> = snap
                        .bots
                        .iter()
                        .filter(|b| b.name.to_lowercase().starts_with(&low))
                        .collect();
                    (hits.len() == 1).then(|| hits[0].clone())
                })
        };

        let Some(entry) = matched else {
            let names: Vec<String> = snap.bots.iter().map(|b| format!("{}:{}", b.id, b.name)).collect();
            return Err(format!("Unknown bot '{query}'. Available: [{}] (run `bot list`)", names.join(", ")));
        };

        let agent: Arc<dyn BotAgent> = match entry.kind.as_str() {
            "builtin" => Arc::new(HeuristicBot),
            "onnx" => {
                let path = entry
                    .model_path
                    .as_ref()
                    .ok_or_else(|| format!("ONNX model path missing for '{}'", entry.name))?;
                self.load_or_get_onnx(&entry.name, path).await?
            }
            "ollama" => Arc::new(OllamaBot::new(
                self.http.clone(),
                self.ollama_url.clone(),
                entry.name.clone(),
                self.ollama_timeout,
            )),
            other => return Err(format!("Unsupported bot kind '{other}'")),
        };

        Ok((entry, agent))
    }
}

fn derive_stem_from_source(src: &str) -> Option<String> {
    let trimmed = src.split('?').next().unwrap_or(src).trim_end_matches('/');
    let file_part = trimmed.rsplit(['/', '\\']).next()?;
    let stem = file_part
        .strip_suffix(".onnx")
        .or_else(|| file_part.strip_suffix(".ONNX"))
        .unwrap_or(file_part)
        .trim();
    (!stem.is_empty()).then(|| stem.to_string())
}

// ======================================================================
// Prompt Assembly & Small Helpers
// ======================================================================

fn build_turn_prompt(ctx: &BotTurnContext, prev_plan: Option<&str>) -> String {
    let mut out = vec![
        format!("Game: {} | You are: {}", ctx.game_name, ctx.bot_name),
        ctx.board_summary.clone(),
    ];
    if !ctx.recent_events.is_empty() {
        out.push("Recent Moves:".to_string());
        out.extend(ctx.recent_events.iter().map(|ev| format!("  * {ev}")));
    }
    if let Some(plan) = prev_plan {
        out.push(format!("Your Previous Plan: {plan}"));
    }
    out.push(format!(
        "Legal Actions (pick ONE integer `choice` from 0..={}):",
        ctx.legal_actions.len().saturating_sub(1)
    ));
    out.extend(
        ctx.legal_actions
            .iter()
            .enumerate()
            .map(|(idx, la)| format!("  {idx}: {}", la.label)),
    );
    out.join("\n")
}

fn format_reqwest_error(e: &reqwest::Error, timeout: Duration) -> String {
    use std::error::Error as _;
    let mut chain = Vec::new();
    let mut cur = e.source();
    while let Some(src) = cur {
        chain.push(src.to_string());
        cur = src.source();
    }
    let detail = if chain.is_empty() { e.to_string() } else { chain.join(" -> ") };
    if e.is_timeout() {
        format!("timed out after {}s ({detail})", timeout.as_secs())
    } else if e.is_connect() {
        format!("connect failed ({detail})")
    } else {
        format!("HTTP request failed ({detail})")
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect::<String>() + "..."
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
    let stem = if base.is_empty() { "Bot".to_string() } else { format!("Bot_{base}") };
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

#[cfg(test)]
mod onnx_tests {
    use super::*;
    use boardgame_splendor::SplendorMatch;
    use boardgame_splendor::ai::{
        ACTION_DIM, apply_action_id, encode_observation, heuristic_action_id,
        heuristic_mcts_action_id, legal_action_mask, strong_heuristic_action_id, terminal_values,
    };
    use std::collections::BTreeMap;
    use std::time::Instant;

    #[test]
    fn test_onnx_mcts_bot_loads_and_plays_legal_moves() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model_path = if let Ok(raw) = std::env::var("TEST_ONNX_MODEL") {
            let direct = PathBuf::from(&raw);
            let resolved = if direct.is_file() { direct } else { workspace_root.join(&raw) };
            assert!(resolved.is_file(), "TEST_ONNX_MODEL='{raw}' not found");
            resolved
        } else {
            let models_dir = workspace_root.join("models").join("splendor");
            let mut found = None;
            if let Ok(entries) = std::fs::read_dir(&models_dir) {
                let mut onnx_files: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
                    })
                    .collect();
                onnx_files.sort();
                found = onnx_files
                    .iter()
                    .find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|s| s.starts_with("splendor_az_p2"))
                    })
                    .cloned()
                    .or_else(|| onnx_files.into_iter().next());
            }
            match found {
                Some(p) => p,
                None => return,
            }
        };
        if !model_path.is_file() {
            return;
        }

        let mcts_sims: usize = std::env::var("TEST_MCTS_SIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let model_stem = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("splendor_ppo");
        let bot = OnnxMctsBot::load(model_stem, &model_path, mcts_sims)
            .expect("tract-onnx must load exported Splendor ONNX model cleanly");

        let players = vec!["Neural".to_string(), "Heuristic".to_string()];
        let mut m = SplendorMatch::setup(&players, Some(2026), &BTreeMap::new()).unwrap();

        let obs = encode_observation(&m.state, m.state.current_idx);
        let t0 = Instant::now();
        let (logits, leaf_val) = OnnxMctsBot::eval_single(&bot.plan, &obs, ACTION_DIM).unwrap();
        let single_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(logits.iter().all(|v| v.is_finite()));
        match leaf_val {
            LeafValue::Scalar(v) => assert!(v.is_finite() && (-1.0..=1.0).contains(&v)),
            LeafValue::PerSeat(vs) => assert!(vs.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v))),
        }

        let mut steps = 0usize;
        let t_move = Instant::now();
        let mut neural_moves = 0usize;
        while !m.state.is_over && steps < 340 {
            let cur = m.current_player_id().unwrap().to_string();
            let mask = legal_action_mask(&m.state, m.state.current_idx);
            let act = if cur == "Neural" {
                neural_moves += 1;
                bot.pick_action_id(&m.state)
            } else {
                heuristic_action_id(&m.state)
            };
            assert!(mask[act], "Chosen action {act} must be legal");
            apply_action_id(&mut m.state, act).unwrap();
            steps += 1;
        }
        let avg_move_ms = t_move.elapsed().as_secs_f64() * 1000.0 / (neural_moves.max(1) as f64);
        println!(
            "[ONNX Test] model={model_stem} (det={}) | single_fwd={single_ms:.3}ms | avg_gumbel({mcts_sims})_move={avg_move_ms:.2}ms | finished in {} rounds (over={})",
            bot.num_determinizations, m.state.round_num, m.state.is_over
        );
        assert!(m.state.is_over);

        if let Ok(bench_str) = std::env::var("BENCH_GAMES")
            && let Ok(num_games) = bench_str.parse::<usize>()
        {
            use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
            let opp = std::env::var("BENCH_OPP").unwrap_or_else(|_| "strong".to_string());
            let bench_players: usize = std::env::var("BENCH_PLAYERS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2)
                .clamp(2, 4);
            let opp_onnx_bot: Option<OnnxMctsBot> = if opp.ends_with(".onnx") {
                let p = PathBuf::from(&opp);
                let resolved = if p.is_file() { p } else { workspace_root.join(&opp) };
                assert!(resolved.is_file(), "BENCH_OPP ONNX '{opp}' not found");
                let stem = resolved.file_stem().and_then(|s| s.to_str()).unwrap_or("opp_onnx");
                Some(OnnxMctsBot::load(stem, &resolved, mcts_sims).expect("load BENCH_OPP ONNX"))
            } else {
                None
            };

            let (wins, draws, tot_rounds, win_rounds, next_game) = (
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicUsize::new(0),
            );
            let bt0 = Instant::now();
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(10);

            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| loop {
                        let g = next_game.fetch_add(1, Ordering::Relaxed);
                        if g >= num_games {
                            break;
                        }
                        // Duplicate Deal: same deal seed across all seat rotations
                        let deal_seed = 70000 + (g / bench_players) as u64;
                        let g_players: Vec<String> = (0..bench_players)
                            .map(|seat| {
                                if seat == (g % bench_players) {
                                    "Neural".into()
                                } else {
                                    format!("Opp{seat}")
                                }
                            })
                            .collect();
                        let mut gm = SplendorMatch::setup(&g_players, Some(deal_seed), &BTreeMap::new()).unwrap();
                        let mut rng = StdRng::seed_from_u64(90000 + g as u64);
                        let mut gsteps = 0usize;
                        while !gm.state.is_over && gsteps < 360 {
                            let cur = gm.current_player_id().unwrap();
                            let act = if cur == "Neural" {
                                bot.pick_action_id(&gm.state)
                            } else if let Some(opp_bot) = &opp_onnx_bot {
                                opp_bot.pick_action_id(&gm.state)
                            } else if opp == "heuristic_mcts" {
                                heuristic_mcts_action_id(&gm.state, 128, &mut rng)
                            } else if opp == "strong" {
                                strong_heuristic_action_id(&gm.state)
                            } else {
                                heuristic_action_id(&gm.state)
                            };
                            apply_action_id(&mut gm.state, act).unwrap();
                            gsteps += 1;
                        }
                        let tv = terminal_values(&gm.state);
                        let n_idx = gm.player_idx("Neural").unwrap();
                        if tv[n_idx] > 0.99 {
                            wins.fetch_add(1, Ordering::Relaxed);
                            win_rounds.fetch_add(gm.state.round_num as u64, Ordering::Relaxed);
                        } else if tv[n_idx] >= 0.0 {
                            draws.fetch_add(1, Ordering::Relaxed);
                        }
                        tot_rounds.fetch_add(gm.state.round_num as u64, Ordering::Relaxed);
                    });
                }
            });
            let secs = bt0.elapsed().as_secs_f64();
            let (w, d, r, wr) = (
                wins.load(Ordering::Relaxed),
                draws.load(Ordering::Relaxed),
                tot_rounds.load(Ordering::Relaxed),
                win_rounds.load(Ordering::Relaxed),
            );
            let avg_win_r = if w > 0 { wr as f64 / w as f64 } else { 0.0 };
            println!(
                "[Rust ONNX Bench] {bench_players}P ({model_stem} MCTS:{mcts_sims} vs {}x {opp}, {num_games} dup-deal games in {secs:.1}s): win={:.1}% ({w}) | tie_1st={:.1}% ({d}) | avg_rnd={:.1} (win_rnd={avg_win_r:.1}) | equal={:.1}%",
                bench_players - 1,
                w as f64 * 100.0 / num_games as f64,
                d as f64 * 100.0 / num_games as f64,
                r as f64 / num_games as f64,
                100.0 / bench_players as f64
            );
        }
    }

    #[test]
    fn test_holdem_policy_sample_onnx_bot() {
        let Ok(raw) = std::env::var("TEST_HOLDEM_ONNX_MODEL") else {
            return;
        };
        let path = PathBuf::from(&raw);
        assert!(path.is_file(), "TEST_HOLDEM_ONNX_MODEL='{raw}' not found");
        let bot = OnnxMctsBot::load("holdem_test", &path, 64)
            .expect("tract-onnx must load Hold'em R-NaD ONNX cleanly");
        assert!(bot.policy_sample, "Hold'em meta.json must trigger policy_sample mode");

        use boardgame_holdem::{HoldemMatch, encoding::{apply_action_id, legal_action_mask}};
        let players: Vec<String> = (1..=6).map(|i| format!("Seat{i}")).collect();
        let cfg = BTreeMap::from([("max_hands".to_string(), json!(2))]);
        let mut m = HoldemMatch::setup(&players, Some(2026), &cfg).unwrap();

        let t0 = Instant::now();
        let mut decisions = 0usize;
        while !m.state.is_over && decisions < 300 {
            let mask = legal_action_mask(&m.state, m.state.current_idx);
            let act = bot.pick_action_id(&m.state);
            assert!(mask[act], "Sampled Hold'em action {act} must be legal");
            apply_action_id(&mut m.state, act).unwrap();
            decisions += 1;
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (decisions.max(1) as f64);
        println!(
            "[Hold'em ONNX Test] 6P policy_sample: {decisions} decisions, avg={avg_ms:.3}ms/move (over={})",
            m.state.is_over
        );
        assert!(m.state.is_over);
    }

    #[test]
    fn test_ollama_bot_reset_match_state_clears_last_plan() {
        let bot = OllamaBot::new(
            reqwest::Client::new(),
            "http://127.0.0.1:1".to_string(),
            "qwen3:8b".to_string(),
            Duration::from_secs(1),
        );
        *bot.last_plan.lock().unwrap() = Some("Focus on blue/white engine".to_string());
        assert!(bot.last_plan.lock().unwrap().is_some());

        bot.reset_match_state();
        assert!(bot.last_plan.lock().unwrap().is_none());
    }
}
