//! Game-agnostic BotAgent abstraction, auto-discovering BotCatalog (Ollama /api/tags),
//! Built-in HeuristicBot (delegating to `GameMatch::heuristic_pick`), and stateless+micro-context
//! OllamaBot with native JSON Schema constraints.

use std::sync::Arc;
use std::time::Duration;

use boardgame_engine::{ComputePool, LegalAction};
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotCatalogEntry {
    pub id: usize,
    pub name: String,
    #[serde(skip_serializing)]
    pub kind: String,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct BotCatalogSnapshot {
    pub bots: Vec<BotCatalogEntry>,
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
#[derive(Debug, Clone)]
pub struct BotTurnContext {
    pub bot_name: String,
    pub game_name: String,
    pub rules_prompt: String,
    pub board_summary: String,
    pub legal_actions: Vec<LegalAction>,
    pub heuristic_choice: usize,
    pub recent_events: Vec<String>,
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
/// (built-in heuristics, local Ollama LLMs, and future MCTS+ONNX engines).
pub trait BotAgent: Send + Sync {
    fn model_label(&self) -> String;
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
// 3. Auto-Discovering BotCatalog (scans Ollama /api/tags + built-in)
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
        }
    }

    pub fn ollama_url(&self) -> &str {
        &self.ollama_url
    }

    /// Scan built-in bots + currently deployed Ollama models (`GET /api/tags`).
    pub async fn list_available(&self) -> BotCatalogSnapshot {
        let mut bots = vec![BotCatalogEntry {
            id: 0,
            name: "heuristic".to_string(),
            kind: "builtin".to_string(),
            description: "Built-in fast rule-based bot".to_string(),
        }];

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
                    for (idx, m) in models.into_iter().enumerate() {
                        let desc = format_model_description(&m);
                        bots.push(BotCatalogEntry {
                            id: idx + 1,
                            name: m.name,
                            kind: "ollama".to_string(),
                            description: desc,
                        });
                    }
                    let admin_notice = if ollama_model_count == 0 {
                        Some("no models pulled yet".to_string())
                    } else {
                        None
                    };
                    BotCatalogSnapshot {
                        bots,
                        ollama_online: true,
                        ollama_url: self.ollama_url.clone(),
                        ollama_model_count,
                        admin_notice,
                    }
                }
                Err(e) => BotCatalogSnapshot {
                    bots,
                    ollama_online: false,
                    ollama_url: self.ollama_url.clone(),
                    ollama_model_count: 0,
                    admin_notice: Some(format!("failed to parse /api/tags: {e}")),
                },
            },
            Ok(r) => BotCatalogSnapshot {
                bots,
                ollama_online: false,
                ollama_url: self.ollama_url.clone(),
                ollama_model_count: 0,
                admin_notice: Some(format!("HTTP {}", r.status())),
            },
            Err(_) => BotCatalogSnapshot {
                bots,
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
