//! Game-agnostic BotAgent abstraction, auto-discovering BotCatalog (built-in Heuristic,
//! local ONNX neural models with Determinized MCTS, and Ollama /api/tags LLMs).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use boardgame_engine::splendor::SplendorMatch;
use boardgame_engine::splendor::ai::{
    ACTION_DIM, LeafValue, MAX_PLAYERS, MctsConfig, OBS_DIM, action_id_to_json,
    run_determinized_mcts_vec,
};
use boardgame_engine::{ComputePool, GameMatch, LegalAction};
use futures::future::BoxFuture;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tract_onnx::prelude::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotCatalogEntry {
    pub id: usize,
    pub name: String,
    #[serde(skip_serializing)]
    pub kind: String,
    pub description: String,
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
    /// Client-facing payload: hides all backend/Ollama infrastructure details.
    pub fn to_client_json(&self) -> Value {
        json!({
            "bots": self.bots,
        })
    }

    /// Server-admin-only status line for local ONNX neural models (`report b`).
    pub fn format_onnx_admin_status(&self) -> String {
        format!(
            "{} model(s) in '{}' (MCTS sims={})",
            self.onnx_model_count, self.models_dir, self.mcts_sims
        )
    }

    /// Server-admin-only status line for `report`.
    pub fn format_admin_status(&self) -> String {
        if self.ollama_online {
            let suffix = match &self.admin_notice {
                Some(n) => format!(" ({n})"),
                None => String::new(),
            };
            format!(
                "ONLINE ({}, {} model(s)){suffix}",
                self.ollama_url, self.ollama_model_count
            )
        } else {
            let reason = self
                .admin_notice
                .as_deref()
                .unwrap_or("unreachable");
            format!("OFFLINE ({}, {reason})", self.ollama_url)
        }
    }
}

/// Game-agnostic per-turn decision context built by `Room` from `GameMatch` hooks.
#[derive(Clone)]
pub struct BotTurnContext {
    pub bot_name: String,
    pub game_name: String,
    pub rules_prompt: String,
    pub board_summary: String,
    pub legal_actions: Vec<LegalAction>,
    pub heuristic_choice: usize,
    pub recent_events: Vec<String>,
    /// Optional cloned match snapshot populated only for search-based bots (`needs_match_snapshot`).
    pub match_snapshot: Option<Arc<dyn GameMatch>>,
}

#[derive(Debug, Clone)]
pub struct BotDecision {
    pub action: Value,
    pub chat: Option<String>,
    pub fallback_notice: Option<String>,
    /// Optional diagnostic warning emitted by the server framework with `[Room #<id> | <game>]` prefix.
    pub warn_log: Option<String>,
}

/// Unified asynchronous decision interface for all server-hosted bots
/// (built-in heuristics, local ONNX neural + MCTS engines, and local Ollama LLMs).
pub trait BotAgent: Send + Sync {
    fn model_label(&self) -> String;
    /// Return `true` if this bot inspects structured match state / runs tree search.
    fn needs_match_snapshot(&self) -> bool {
        false
    }
    fn decide<'a>(
        &'a self,
        ctx: BotTurnContext,
        compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision>;
}

// ======================================================================
// 1. Game-Agnostic HeuristicBot (delegates to GameMatch::heuristic_pick)
// ======================================================================

pub struct HeuristicBot;

impl HeuristicBot {
    /// Pick the game-provided heuristic action (or fallback safely to the first legal action).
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
        Box::pin(async move {
            BotDecision {
                action: Self::pick_best(&ctx),
                chat: None,
                fallback_notice: None,
                warn_log: None,
            }
        })
    }
}

// ======================================================================
// 2. Game-Agnostic OllamaBot (JSON Schema constrained + 1-line plan memo)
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
    last_plan: Mutex<Option<String>>,
}

impl OllamaBot {
    pub fn new(http: reqwest::Client, ollama_url: String, model: String, timeout: Duration) -> Self {
        Self {
            http,
            ollama_url,
            model,
            timeout,
            last_plan: Mutex::new(None),
        }
    }

    async fn query_ollama(&self, messages: &[Value]) -> Result<LlmMovePayload, String> {
        let url = format!("{}/api/chat", self.ollama_url.trim_end_matches('/'));
        let schema = json!({
            "type": "object",
            "properties": {
                "thought": { "type": "string" },
                "plan": { "type": "string" },
                "choice": { "type": "integer" },
                "chat": { "type": "string" }
            },
            "required": ["choice"]
        });

        let body = json!({
            "model": self.model,
            "stream": false,
            "think": false,
            "format": schema,
            "options": {
                "temperature": 0.2,
                "num_predict": 256
            },
            "messages": messages,
        });

        // Retry once on transient non-timeout transport errors (e.g. stale keep-alive FIN from ollama serve)
        let mut last_transport_err = String::new();
        let mut resp_opt = None;
        for net_try in 0..2 {
            match self
                .http
                .post(&url)
                .timeout(self.timeout)
                .json(&body)
                .send()
                .await
            {
                Ok(r) => {
                    resp_opt = Some(r);
                    break;
                }
                Err(e) => {
                    let is_timeout = e.is_timeout();
                    last_transport_err = format_reqwest_error(&e, self.timeout);
                    if is_timeout || net_try == 1 {
                        return Err(last_transport_err);
                    }
                    tokio::time::sleep(Duration::from_millis(120)).await;
                }
            }
        }
        let resp = resp_opt.ok_or(last_transport_err)?;

        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP {status}: {}", truncate_str(&txt, 160)));
        }

        let env: OllamaChatEnvelope = resp
            .json()
            .await
            .map_err(|e| format!("Invalid response envelope: {e}"))?;

        serde_json::from_str::<LlmMovePayload>(&env.message.content)
            .map_err(|e| format!("Invalid JSON decision payload: {e}"))
    }
}

impl BotAgent for OllamaBot {
    fn model_label(&self) -> String {
        self.model.clone()
    }

    fn decide<'a>(
        &'a self,
        ctx: BotTurnContext,
        _compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision> {
        Box::pin(async move {
            if ctx.legal_actions.is_empty() {
                return BotDecision {
                    action: json!({"type": "pass"}),
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                };
            }
            if ctx.legal_actions.len() == 1 {
                return BotDecision {
                    action: ctx.legal_actions[0].action.clone(),
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                };
            }

            let prev_plan = self.last_plan.lock().await.clone();
            let user_prompt = build_turn_prompt(&ctx, prev_plan.as_deref());

            let mut messages = vec![
                json!({
                    "role": "system",
                    "content": ctx.rules_prompt,
                }),
                json!({
                    "role": "user",
                    "content": user_prompt,
                }),
            ];

            let max_idx = (ctx.legal_actions.len() - 1) as i64;
            let mut last_err = String::new();

            // Up to 2 attempts: initial query + 1 corrective retry if choice is out of range
            for attempt in 0..2 {
                match self.query_ollama(&messages).await {
                    Ok(payload) => {
                        if payload.choice >= 0 && payload.choice <= max_idx {
                            if let Some(plan) = payload.plan {
                                let trimmed = plan.trim();
                                if !trimmed.is_empty() {
                                    *self.last_plan.lock().await =
                                        Some(truncate_str(trimmed, 180));
                                }
                            }
                            let chat = payload.chat.and_then(|c| {
                                let t = c.trim();
                                if t.is_empty() {
                                    None
                                } else {
                                    Some(truncate_str(t, 120))
                                }
                            });
                            return BotDecision {
                                action: ctx.legal_actions[payload.choice as usize].action.clone(),
                                chat,
                                fallback_notice: None,
                                warn_log: None,
                            };
                        }
                        last_err = format!(
                            "choice {} out of valid range 0..={max_idx}",
                            payload.choice
                        );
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
                        break; // Network/timeout error: fall back immediately
                    }
                }
            }

            BotDecision {
                action: HeuristicBot::pick_best(&ctx),
                chat: None,
                fallback_notice: Some(format!(
                    "{} timed out or errored; used fallback move.",
                    ctx.bot_name
                )),
                warn_log: Some(format!(
                    "Bot '{}' (model={}) failed ({last_err}); falling back to HeuristicBot",
                    ctx.bot_name, self.model
                )),
            }
        })
    }
}

// ======================================================================
// 3. Dedicated Neural + Determinized MCTS Bot (Pure Rust `tract-onnx`)
// ======================================================================

type RunnableOnnxModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Deserialize)]
struct OnnxModelMeta {
    #[serde(default)]
    description: Option<String>,
}

/// Dedicated Splendor Neural Policy+Value Bot with online Determinized PUCT MCTS.
///
/// Runs pure-Rust `tract-onnx` inference and tree search offloaded onto `ComputePool`
/// (Rayon worker threads) so Tokio async networking never stalls.
pub struct OnnxMctsBot {
    model_name: String,
    plan: Arc<RunnableOnnxModel>,
    mcts_config: MctsConfig,
}

impl OnnxMctsBot {
    pub fn load(
        model_name: impl Into<String>,
        path: &Path,
        mcts_sims: usize,
    ) -> Result<Self, String> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| format!("failed to load ONNX '{}': {e}", path.display()))?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, OBS_DIM)))
            .map_err(|e| format!("failed to set ONNX input shape [1, {OBS_DIM}]: {e}"))?
            .into_optimized()
            .map_err(|e| format!("failed to optimize ONNX graph: {e}"))?
            .into_runnable()
            .map_err(|e| format!("failed to build runnable ONNX plan: {e}"))?;

        let num_dets = if mcts_sims >= 16 { 2 } else { 1 };
        Ok(Self {
            model_name: model_name.into(),
            plan: Arc::new(model),
            mcts_config: MctsConfig {
                num_simulations: mcts_sims,
                num_determinizations: num_dets,
                ..MctsConfig::default()
            },
        })
    }

    pub fn eval_single(
        plan: &RunnableOnnxModel,
        obs: &[f32; OBS_DIM],
    ) -> Result<([f32; ACTION_DIM], LeafValue), String> {
        let input = Tensor::from_shape(&[1, OBS_DIM], obs)
            .map_err(|e| format!("tensor build failed: {e}"))?;
        let outputs = plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let logits_slice = outputs[0]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid logits output: {e}"))?;
        let value_slice = outputs[1]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid value output: {e}"))?;

        if logits_slice.len() < ACTION_DIM || value_slice.is_empty() {
            return Err(format!(
                "unexpected ONNX output sizes: logits={}, value={}",
                logits_slice.len(),
                value_slice.len()
            ));
        }

        let mut logits = [0.0f32; ACTION_DIM];
        logits.copy_from_slice(&logits_slice[..ACTION_DIM]);
        let leaf_value = if value_slice.len() >= MAX_PLAYERS {
            let mut vals = [0.0f32; MAX_PLAYERS];
            for i in 0..MAX_PLAYERS {
                vals[i] = value_slice[i].clamp(-1.0, 1.0);
            }
            LeafValue::PerSeat(vals)
        } else {
            LeafValue::Scalar(value_slice[0].clamp(-1.0, 1.0))
        };
        Ok((logits, leaf_value))
    }

    /// Directly pick a Splendor action ID using this model + Determinized MCTS (useful in benchmarks/tests).
    pub fn pick_action_id(&self, state: &boardgame_engine::splendor::models::SplendorState, actor_id: &str) -> usize {
        let mut rng = StdRng::from_os_rng();
        let plan = &self.plan;
        run_determinized_mcts_vec(state, actor_id, &self.mcts_config, &mut rng, |obs, _mask| {
            Self::eval_single(plan, obs).unwrap_or(([0.0f32; ACTION_DIM], LeafValue::Scalar(0.0)))
        })
    }
}

impl BotAgent for OnnxMctsBot {
    fn model_label(&self) -> String {
        self.model_name.clone()
    }

    fn needs_match_snapshot(&self) -> bool {
        true
    }

    fn decide<'a>(
        &'a self,
        ctx: BotTurnContext,
        compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision> {
        Box::pin(async move {
            if ctx.legal_actions.is_empty() {
                return BotDecision {
                    action: json!({"type": "pass"}),
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                };
            }
            if ctx.legal_actions.len() == 1 {
                return BotDecision {
                    action: ctx.legal_actions[0].action.clone(),
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                };
            }

            let Some(snapshot) = ctx.match_snapshot.as_ref() else {
                return BotDecision {
                    action: HeuristicBot::pick_best(&ctx),
                    chat: None,
                    fallback_notice: None,
                    warn_log: Some(format!(
                        "ONNX bot '{}' missing match snapshot for game '{}'; falling back to HeuristicBot",
                        self.model_name, ctx.game_name
                    )),
                };
            };

            let Some(splendor_match) = snapshot.as_any().downcast_ref::<SplendorMatch>() else {
                return BotDecision {
                    action: HeuristicBot::pick_best(&ctx),
                    chat: None,
                    fallback_notice: None,
                    warn_log: Some(format!(
                        "ONNX bot '{}' only supports Splendor (got '{}'); falling back to HeuristicBot",
                        self.model_name, ctx.game_name
                    )),
                };
            };

            let state_owned = splendor_match.state.clone();
            let actor = ctx.bot_name.clone();
            let plan = self.plan.clone();
            let mcts_cfg = self.mcts_config.clone();

            let search_res = compute
                .spawn_cpu(move || {
                    let mut rng = StdRng::from_os_rng();
                    let mut infer_err: Option<String> = None;
                    let chosen = run_determinized_mcts_vec(
                        &state_owned,
                        &actor,
                        &mcts_cfg,
                        &mut rng,
                        |obs, _mask| match Self::eval_single(&plan, obs) {
                            Ok(pair) => pair,
                            Err(e) => {
                                if infer_err.is_none() {
                                    infer_err = Some(e);
                                }
                                ([0.0f32; ACTION_DIM], LeafValue::Scalar(0.0))
                            }
                        },
                    );
                    if let Some(err) = infer_err {
                        Err(err)
                    } else {
                        Ok(action_id_to_json(chosen))
                    }
                })
                .await;

            match search_res {
                Ok(Ok(action_json)) => BotDecision {
                    action: action_json,
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                },
                Ok(Err(err)) => BotDecision {
                    action: HeuristicBot::pick_best(&ctx),
                    chat: None,
                    fallback_notice: Some(format!(
                        "{} encountered inference error; used fallback move.",
                        ctx.bot_name
                    )),
                    warn_log: Some(format!(
                        "ONNX bot '{}' inference failed ({err}); falling back to HeuristicBot",
                        self.model_name
                    )),
                },
                Err(compute_err) => BotDecision {
                    action: HeuristicBot::pick_best(&ctx),
                    chat: None,
                    fallback_notice: Some(format!(
                        "{} compute task failed; used fallback move.",
                        ctx.bot_name
                    )),
                    warn_log: Some(format!(
                        "ONNX bot '{}' compute error ({compute_err}); falling back to HeuristicBot",
                        self.model_name
                    )),
                },
            }
        })
    }
}

fn read_onnx_description(onnx_path: &Path, mcts_sims: usize) -> String {
    let meta_path = onnx_path.with_extension("meta.json");
    if let Ok(raw) = std::fs::read_to_string(&meta_path)
        && let Ok(meta) = serde_json::from_str::<OnnxModelMeta>(&raw)
        && let Some(desc) = meta
            .description
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    {
        return if mcts_sims > 0 {
            format!("{desc} [MCTS:{mcts_sims}]")
        } else {
            format!("{desc} [0-sim]")
        };
    }
    let size_part = std::fs::metadata(onnx_path)
        .map(|m| {
            let mb = (m.len() as f64) / 1_048_576.0;
            format!(" ({mb:.1} MB)")
        })
        .unwrap_or_default();
    if mcts_sims > 0 {
        format!("Dedicated Neural ONNX + MCTS({mcts_sims}){size_part}")
    } else {
        format!("Dedicated Neural ONNX (0-sim){size_part}")
    }
}

// ======================================================================
// 4. Auto-Discovering BotCatalog (built-in + local ONNX + Ollama /api/tags)
// ======================================================================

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

fn format_model_description(item: &OllamaTagItem) -> String {
    let mut meta: Vec<String> = Vec::new();
    if let Some(d) = &item.details {
        if let Some(fam) = d.family.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            meta.push(fam.to_string());
        }
        if let Some(ps) = d
            .parameter_size
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            meta.push(ps.to_string());
        }
        if let Some(q) = d
            .quantization_level
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            meta.push(q.to_string());
        }
    }
    let size_part = if item.size > 0 {
        let gb = (item.size as f64) / 1_073_741_824.0;
        Some(format!("{gb:.1} GB"))
    } else {
        None
    };

    match (meta.is_empty(), size_part) {
        (false, Some(sz)) => format!("{} ({sz})", meta.join(" · ")),
        (false, None) => meta.join(" · "),
        (true, Some(sz)) => format!("LLM model ({sz})"),
        (true, None) => "LLM model".to_string(),
    }
}

#[derive(Clone)]
pub struct BotCatalog {
    http: reqwest::Client,
    ollama_url: String,
    ollama_timeout: Duration,
    models_dir: PathBuf,
    mcts_sims: usize,
    onnx_cache: Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, Arc<OnnxMctsBot>>>>,
}

impl BotCatalog {
    pub fn new(ollama_url: impl Into<String>, ollama_timeout: Duration) -> Self {
        let http = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            http,
            ollama_url: ollama_url.into().trim_end_matches('/').to_string(),
            ollama_timeout,
            models_dir: PathBuf::from("models"),
            mcts_sims: 64,
            onnx_cache: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        }
    }

    pub fn with_models_dir(mut self, dir: impl Into<PathBuf>, mcts_sims: usize) -> Self {
        self.models_dir = dir.into();
        self.mcts_sims = mcts_sims;
        self
    }

    pub fn ollama_url(&self) -> &str {
        &self.ollama_url
    }

    fn discover_onnx_models(&self) -> Vec<(String, PathBuf, String)> {
        let Ok(entries) = std::fs::read_dir(&self.models_dir) else {
            return Vec::new();
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("onnx"))
                        .unwrap_or(false)
            })
            .collect();
        paths.sort();

        paths
            .into_iter()
            .filter_map(|p| {
                let stem = p.file_stem()?.to_str()?.trim().to_string();
                if stem.is_empty() {
                    return None;
                }
                let desc = read_onnx_description(&p, self.mcts_sims);
                Some((stem, p, desc))
            })
            .collect()
    }

    /// Scan built-in bots + local ONNX neural models + deployed Ollama models (`GET /api/tags`).
    pub async fn list_available(&self) -> BotCatalogSnapshot {
        let mut bots = vec![BotCatalogEntry {
            id: 0,
            name: "heuristic".to_string(),
            kind: "builtin".to_string(),
            description: "Built-in fast rule-based bot".to_string(),
            model_path: None,
        }];

        let onnx_models = self.discover_onnx_models();
        let onnx_model_count = onnx_models.len();
        for (stem, path, desc) in onnx_models {
            let next_id = bots.len();
            bots.push(BotCatalogEntry {
                id: next_id,
                name: stem,
                kind: "onnx".to_string(),
                description: desc,
                model_path: Some(path),
            });
        }

        let models_dir_str = self.models_dir.display().to_string();
        let url = format!("{}/api/tags", self.ollama_url);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await;

        match resp {
            Ok(r) if r.status().is_success() => match r.json::<OllamaTagsResponse>().await {
                Ok(parsed) => {
                    let mut models = parsed.models;
                    models.sort_by(|a, b| a.name.cmp(&b.name));
                    let ollama_model_count = models.len();
                    for m in models {
                        let desc = format_model_description(&m);
                        let next_id = bots.len();
                        bots.push(BotCatalogEntry {
                            id: next_id,
                            name: m.name,
                            kind: "ollama".to_string(),
                            description: desc,
                            model_path: None,
                        });
                    }
                    let admin_notice = if ollama_model_count == 0 {
                        Some("no models pulled yet".to_string())
                    } else {
                        None
                    };
                    BotCatalogSnapshot {
                        bots,
                        onnx_model_count,
                        models_dir: models_dir_str,
                        mcts_sims: self.mcts_sims,
                        ollama_online: true,
                        ollama_url: self.ollama_url.clone(),
                        ollama_model_count,
                        admin_notice,
                    }
                }
                Err(e) => BotCatalogSnapshot {
                    bots,
                    onnx_model_count,
                    models_dir: models_dir_str,
                    mcts_sims: self.mcts_sims,
                    ollama_online: false,
                    ollama_url: self.ollama_url.clone(),
                    ollama_model_count: 0,
                    admin_notice: Some(format!("failed to parse /api/tags: {e}")),
                },
            },
            Ok(r) => BotCatalogSnapshot {
                bots,
                onnx_model_count,
                models_dir: models_dir_str,
                mcts_sims: self.mcts_sims,
                ollama_online: false,
                ollama_url: self.ollama_url.clone(),
                ollama_model_count: 0,
                admin_notice: Some(format!("HTTP {}", r.status())),
            },
            Err(_) => BotCatalogSnapshot {
                bots,
                onnx_model_count,
                models_dir: models_dir_str,
                mcts_sims: self.mcts_sims,
                ollama_online: false,
                ollama_url: self.ollama_url.clone(),
                ollama_model_count: 0,
                admin_notice: Some("unreachable (start `ollama serve`)".to_string()),
            },
        }
    }

    /// Resolve a user-provided `<id | name>` from the live catalog and instantiate its `BotAgent`.
    pub async fn create_bot(&self, target: &str) -> Result<(BotCatalogEntry, Arc<dyn BotAgent>), String> {
        let query = target.trim();
        if query.is_empty() {
            return Err("Specify a bot id or name (run `bot list` to see available bots)".to_string());
        }
        let snap = self.list_available().await;

        let matched = if let Ok(id_num) = query.parse::<usize>() {
            snap.bots.iter().find(|b| b.id == id_num).cloned()
        } else {
            let low = query.to_lowercase();
            snap.bots
                .iter()
                .find(|b| b.name.to_lowercase() == low)
                .cloned()
                .or_else(|| {
                    let prefix_matches: Vec<&BotCatalogEntry> = snap
                        .bots
                        .iter()
                        .filter(|b| b.name.to_lowercase().starts_with(&low))
                        .collect();
                    if prefix_matches.len() == 1 {
                        Some(prefix_matches[0].clone())
                    } else {
                        None
                    }
                })
        };

        let Some(entry) = matched else {
            let names: Vec<String> = snap
                .bots
                .iter()
                .map(|b| format!("{}:{}", b.id, b.name))
                .collect();
            return Err(format!(
                "Unknown bot '{query}'. Available: [{}] (run `bot list`)",
                names.join(", ")
            ));
        };

        let agent: Arc<dyn BotAgent> = match entry.kind.as_str() {
            "builtin" => Arc::new(HeuristicBot),
            "onnx" => {
                let path = entry
                    .model_path
                    .as_ref()
                    .ok_or_else(|| format!("ONNX model path missing for '{}'", entry.name))?;
                if let Some(cached) = self
                    .onnx_cache
                    .lock()
                    .ok()
                    .and_then(|g| g.get(path).cloned())
                {
                    cached
                } else {
                    let loaded = Arc::new(OnnxMctsBot::load(&entry.name, path, self.mcts_sims)?);
                    if let Ok(mut g) = self.onnx_cache.lock() {
                        g.insert(path.clone(), loaded.clone());
                    }
                    loaded
                }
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

// ======================================================================
// Game-agnostic prompt assembly & helpers
// ======================================================================

fn build_turn_prompt(ctx: &BotTurnContext, prev_plan: Option<&str>) -> String {
    let mut out = Vec::new();
    out.push(format!("Game: {} | You are: {}", ctx.game_name, ctx.bot_name));
    out.push(ctx.board_summary.clone());

    if !ctx.recent_events.is_empty() {
        out.push("Recent Moves:".to_string());
        for ev in &ctx.recent_events {
            out.push(format!("  * {ev}"));
        }
    }
    if let Some(plan) = prev_plan {
        out.push(format!("Your Previous Plan: {plan}"));
    }

    out.push(format!(
        "Legal Actions (pick ONE integer `choice` from 0..={}):",
        ctx.legal_actions.len().saturating_sub(1)
    ));
    for (idx, la) in ctx.legal_actions.iter().enumerate() {
        out.push(format!("  {idx}: {}", la.label));
    }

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
    let detail = if chain.is_empty() {
        e.to_string()
    } else {
        chain.join(" -> ")
    };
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

/// Build a sanitized, readable bot username (<= 15 chars, no spaces) from model name.
pub fn make_bot_seat_name(model_name: &str, existing_names: &[String]) -> String {
    let base_raw = model_name
        .split(':')
        .next()
        .unwrap_or(model_name)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(9)
        .collect::<String>();
    let stem = if base_raw.is_empty() {
        "Bot".to_string()
    } else {
        format!("Bot_{base_raw}")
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

#[cfg(test)]
mod onnx_tests {
    use super::*;
    use boardgame_engine::splendor::SplendorMatch;
    use boardgame_engine::splendor::ai::{
        apply_action_id, encode_observation, heuristic_action_id, legal_action_mask,
        strong_heuristic_action_id, terminal_values,
    };
    use std::collections::BTreeMap;
    use std::time::Instant;

    #[test]
    fn test_onnx_mcts_bot_loads_and_plays_legal_moves() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model_path = if let Ok(raw) = std::env::var("TEST_ONNX_MODEL") {
            let direct = PathBuf::from(&raw);
            let resolved = if direct.is_file() {
                direct
            } else {
                workspace_root.join(&raw)
            };
            assert!(
                resolved.is_file(),
                "TEST_ONNX_MODEL='{raw}' not found (checked '{}' and '{}')",
                PathBuf::from(&raw).display(),
                resolved.display()
            );
            resolved
        } else {
            let models_dir = workspace_root.join("models");
            let p2 = models_dir.join("splendor_ppo_2.onnx");
            if p2.is_file() {
                p2
            } else {
                models_dir.join("splendor_ppo.onnx")
            }
        };
        if !model_path.is_file() {
            // Skip gracefully when running in fresh checkouts without trained weights
            return;
        }

        let mcts_sims: usize = std::env::var("TEST_MCTS_SIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);

        let model_stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("splendor_ppo");
        let bot = OnnxMctsBot::load(model_stem, &model_path, mcts_sims)
            .expect("tract-onnx must load exported Splendor ONNX model cleanly");

        let players = vec!["Neural".to_string(), "Heuristic".to_string()];
        let mut m = SplendorMatch::setup(&players, Some(2026), &BTreeMap::new()).unwrap();

        // Verify raw single-pass inference latency & numerical validity
        let actor = m.state.current_player_id().unwrap().to_string();
        let obs = encode_observation(&m.state, &actor);
        let t0 = Instant::now();
        let (logits, leaf_val) = OnnxMctsBot::eval_single(&bot.plan, &obs).unwrap();
        let single_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(logits.iter().all(|v| v.is_finite()));
        match leaf_val {
            LeafValue::Scalar(v) => assert!(v.is_finite() && (-1.0..=1.0).contains(&v)),
            LeafValue::PerSeat(vs) => {
                assert!(vs.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
            }
        }

        // Verify full match completion with zero illegal moves
        let mut steps = 0usize;
        let t_move = Instant::now();
        let mut neural_moves = 0usize;
        while !m.state.is_over && steps < 240 {
            let cur = m.state.current_player_id().unwrap().to_string();
            let mask = legal_action_mask(&m.state, &cur);
            let act = if cur == "Neural" {
                neural_moves += 1;
                bot.pick_action_id(&m.state, &cur)
            } else {
                heuristic_action_id(&m.state)
            };
            assert!(mask[act], "Chosen action {act} must be legal");
            apply_action_id(&mut m.state, act).unwrap();
            steps += 1;
        }
        let avg_move_ms = t_move.elapsed().as_secs_f64() * 1000.0 / (neural_moves.max(1) as f64);
        println!(
            "[ONNX Test] single_fwd={single_ms:.3}ms | avg_mcts({mcts_sims})_move={avg_move_ms:.2}ms | finished in {} rounds (over={})",
            m.state.round_num, m.state.is_over
        );
        assert!(m.state.is_over);

        // Optional Rust-native multi-threaded benchmark when BENCH_GAMES is set (e.g. BENCH_GAMES=100)
        if let Ok(bench_str) = std::env::var("BENCH_GAMES")
            && let Ok(num_games) = bench_str.parse::<usize>()
        {
            use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
            let opp = std::env::var("BENCH_OPP").unwrap_or_else(|_| "heuristic".to_string());
            let bench_players: usize = std::env::var("BENCH_PLAYERS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2)
                .clamp(2, 4);
            let wins = AtomicUsize::new(0);
            let draws = AtomicUsize::new(0);
            let tot_rounds = AtomicU64::new(0);
            let next_game = AtomicUsize::new(0);
            let bt0 = Instant::now();
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(10);

            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| loop {
                        let g = next_game.fetch_add(1, Ordering::Relaxed);
                        if g >= num_games {
                            break;
                        }
                        // Rotate Neural's starting seat fairly across games
                        let mut g_players: Vec<String> = (0..bench_players)
                            .map(|seat| {
                                if seat == (g % bench_players) {
                                    "Neural".to_string()
                                } else {
                                    format!("Opp{seat}")
                                }
                            })
                            .collect();
                        let _ = &mut g_players;
                        let mut gm = SplendorMatch::setup(
                            &g_players,
                            Some(70000 + g as u64),
                            &BTreeMap::new(),
                        )
                        .unwrap();
                        let mut gsteps = 0usize;
                        while !gm.state.is_over && gsteps < 360 {
                            let cur = gm.state.current_player_id().unwrap().to_string();
                            let act = if cur == "Neural" {
                                bot.pick_action_id(&gm.state, &cur)
                            } else if opp == "strong" {
                                strong_heuristic_action_id(&gm.state)
                            } else {
                                heuristic_action_id(&gm.state)
                            };
                            apply_action_id(&mut gm.state, act).unwrap();
                            gsteps += 1;
                        }
                        let tv = terminal_values(&gm.state);
                        let n_idx = gm
                            .state
                            .player_order
                            .iter()
                            .position(|p| p == "Neural")
                            .unwrap();
                        if tv[n_idx] > 0.99 {
                            wins.fetch_add(1, Ordering::Relaxed);
                        } else if tv[n_idx] >= 0.0 {
                            draws.fetch_add(1, Ordering::Relaxed);
                        }
                        tot_rounds.fetch_add(gm.state.round_num as u64, Ordering::Relaxed);
                    });
                }
            });
            let secs = bt0.elapsed().as_secs_f64();
            let w = wins.load(Ordering::Relaxed);
            let d = draws.load(Ordering::Relaxed);
            let r = tot_rounds.load(Ordering::Relaxed);
            println!(
                "[Rust ONNX Bench] {bench_players}P ({model_stem} MCTS:{mcts_sims} vs {}x {opp}, {num_games} games in {secs:.1}s): win={:.1}% ({w}) | tie_1st={:.1}% ({d}) | avg_rounds={:.1} | equal_baseline={:.1}%",
                bench_players - 1,
                w as f64 * 100.0 / num_games as f64,
                d as f64 * 100.0 / num_games as f64,
                r as f64 / num_games as f64,
                100.0 / bench_players as f64
            );
        }
    }
}
