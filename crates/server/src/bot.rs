//! Unified BotAgent abstraction, auto-discovering BotCatalog (Ollama /api/tags),
//! Built-in HeuristicBot, and stateless+micro-context OllamaBot with JSON Schema constraints.

use std::sync::Arc;
use std::time::Duration;

use boardgame_engine::{ComputePool, LegalAction};
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tracing::warn;

const CODES: [&str; 5] = ["W", "U", "G", "R", "B"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotCatalogEntry {
    pub id: usize,
    pub name: String,
    pub kind: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotCatalogSnapshot {
    pub bots: Vec<BotCatalogEntry>,
    pub ollama_online: bool,
    pub ollama_url: String,
    pub notice: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BotTurnContext {
    pub bot_name: String,
    pub game_name: String,
    pub view: Value,
    pub legal_actions: Vec<LegalAction>,
    pub recent_events: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct BotDecision {
    pub action: Value,
    pub chat: Option<String>,
    pub fallback_notice: Option<String>,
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
// 1. Built-in HeuristicBot (also serves as automatic fallback)
// ======================================================================

pub struct HeuristicBot;

impl HeuristicBot {
    /// Score every legal action deterministically for Splendor (or generic fallback).
    pub fn pick_best(ctx: &BotTurnContext) -> Value {
        if ctx.legal_actions.is_empty() {
            return json!({"type": "pass"});
        }
        if ctx.legal_actions.len() == 1 {
            return ctx.legal_actions[0].action.clone();
        }

        let view = &ctx.view;
        let phase = view["phase"].as_str().unwrap_or("MAIN");
        if phase == "CHOOSE_NOBLE" {
            return ctx.legal_actions[0].action.clone();
        }

        let me = view["players"]
            .as_array()
            .and_then(|arr| arr.iter().find(|p| p["name"].as_str() == Some(ctx.bot_name.as_str())));

        if phase == "DISCARD_GEMS" {
            // Drop regular gem color we hold the most of; keep gold last
            let mut best_idx = 0usize;
            let mut best_score = i64::MIN;
            for (idx, la) in ctx.legal_actions.iter().enumerate() {
                let col = la.action["colors"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
                    .unwrap_or("y");
                let score = if col == "y" {
                    -1000
                } else {
                    let c_idx = color_code_to_idx(col).unwrap_or(0);
                    me.and_then(|m| m["gems"][c_idx].as_i64()).unwrap_or(0)
                };
                if score > best_score {
                    best_score = score;
                    best_idx = idx;
                }
            }
            return ctx.legal_actions[best_idx].action.clone();
        }

        // MAIN phase scoring
        let mut noble_weights = [0i64; 5];
        if let (Some(nobles), Some(m)) = (view["nobles"].as_array(), me) {
            for n in nobles {
                for c in 0..5 {
                    let req = n["cost"][c].as_i64().unwrap_or(0);
                    let have = m["bonuses"][c].as_i64().unwrap_or(0);
                    if req > have {
                        noble_weights[c] += 1;
                    }
                }
            }
        }

        // Compute nearest board card shortfall to guide gem taking
        let mut target_shortfall = [0i64; 5];
        if let Some(m) = me {
            let mut best_card_metric = f64::MAX;
            for tier in ["1", "2", "3"] {
                if let Some(cards) = view["board"][tier].as_array() {
                    for card in cards {
                        let mut sf = [0i64; 5];
                        let mut dist = 0i64;
                        for c in 0..5 {
                            let cost = card["cost"][c].as_i64().unwrap_or(0);
                            let bonus = m["bonuses"][c].as_i64().unwrap_or(0);
                            let gems = m["gems"][c].as_i64().unwrap_or(0);
                            let need = (cost - bonus).max(0);
                            let short = (need - gems).max(0);
                            sf[c] = short;
                            dist += short;
                        }
                        if dist > 0 {
                            let pts = card["points"].as_f64().unwrap_or(0.0);
                            let b_idx = card["bonus"].as_u64().unwrap_or(0) as usize;
                            let nw = noble_weights.get(b_idx).copied().unwrap_or(0) as f64;
                            let metric = (dist as f64) - pts * 0.65 - nw * 0.3;
                            if metric < best_card_metric {
                                best_card_metric = metric;
                                target_shortfall = sf;
                            }
                        }
                    }
                }
            }
        }

        let my_tokens = me.and_then(|m| m["total_tokens"].as_i64()).unwrap_or(0);
        let mut best_idx = 0usize;
        let mut best_val = i64::MIN;

        for (idx, la) in ctx.legal_actions.iter().enumerate() {
            let atype = la.action["type"].as_str().unwrap_or("");
            let val = match atype {
                "buy_reserved" => {
                    let r_i = la.action["index"].as_u64().unwrap_or(1) as usize - 1;
                    let card = me.and_then(|m| m["reserved"][r_i].as_object());
                    let pts = card
                        .and_then(|c| c.get("points"))
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    let bonus = card
                        .and_then(|c| c.get("bonus"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize;
                    1000 + pts * 120 + noble_weights.get(bonus).copied().unwrap_or(0) * 35 + 15
                }
                "buy_board" => {
                    let tier = la.action["tier"].as_u64().unwrap_or(1);
                    let slot = la.action["slot"].as_u64().unwrap_or(1) as usize - 1;
                    let card = &view["board"][tier.to_string()][slot];
                    let pts = card["points"].as_i64().unwrap_or(0);
                    let bonus = card["bonus"].as_u64().unwrap_or(0) as usize;
                    1000 + pts * 120
                        + noble_weights.get(bonus).copied().unwrap_or(0) * 35
                        + (tier as i64) * 12
                }
                "take_gems" => {
                    let cols = la.action["colors"].as_array().cloned().unwrap_or_default();
                    let mut s = 300i64 + (cols.len() as i64) * 20;
                    for cv in &cols {
                        if let Some(c_idx) = cv.as_str().and_then(color_code_to_idx) {
                            if target_shortfall[c_idx] > 0 {
                                s += 80;
                            }
                            s += noble_weights[c_idx] * 8;
                        }
                    }
                    // Penalize overshooting 10 tokens slightly
                    if my_tokens + (cols.len() as i64) > 10 {
                        s -= 90;
                    }
                    s
                }
                "reserve" => {
                    let is_blind = la.action["slot"].is_null();
                    let gold_avail = view["bank"]["gold"].as_i64().unwrap_or(0) > 0;
                    let mut s = if is_blind { 60 } else { 110 };
                    if gold_avail && my_tokens < 10 {
                        s += 40;
                    }
                    s
                }
                _ => 0,
            };
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }

        ctx.legal_actions[best_idx].action.clone()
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
            }
        })
    }
}

// ======================================================================
// 2. Local OllamaBot (JSON Schema constrained + 1-line plan micro-context)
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
                "temperature": 0.2
            },
            "messages": messages,
        });

        let resp = self
            .http
            .post(&url)
            .timeout(self.timeout)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP {status}: {text}"));
        }

        let envelope: OllamaChatEnvelope = resp
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama envelope JSON: {e}"))?;

        serde_json::from_str::<LlmMovePayload>(&envelope.message.content)
            .map_err(|e| format!("Invalid structured move JSON: {e}"))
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
                };
            }
            // Fast-path when only 1 legal action exists
            if ctx.legal_actions.len() == 1 {
                return BotDecision {
                    action: ctx.legal_actions[0].action.clone(),
                    chat: None,
                    fallback_notice: None,
                };
            }

            let prev_plan = self.last_plan.lock().await.clone();
            let system_prompt = format!(
                "You are '{bot}', an expert {game} board game player.\n\
                 Rules summary: Reach the target score first (tie-breaker: fewest purchased cards). \
                 Permanent card bonuses discount future card costs and attract Nobles (+3pt). Max 10 tokens.\n\
                 Choose the single best move by returning its integer `choice` index from the Legal Actions list.\n\
                 Also write a 1-sentence `plan` summarizing your next 1-2 turn strategy, and optionally a brief \
                 playful `chat` message (leave `chat` empty most turns).",
                bot = ctx.bot_name,
                game = ctx.game_name
            );

            let user_prompt = build_compact_prompt(&ctx, prev_plan.as_deref());
            let mut messages = vec![
                json!({"role": "system", "content": system_prompt}),
                json!({"role": "user", "content": user_prompt}),
            ];

            let max_idx = ctx.legal_actions.len() - 1;
            let mut last_err = String::new();

            // Try once + 1 self-correction retry if choice index is out of range
            for attempt in 0..2 {
                match self.query_ollama(&messages).await {
                    Ok(payload) => {
                        if payload.choice >= 0 && (payload.choice as usize) < ctx.legal_actions.len()
                        {
                            let chosen = ctx.legal_actions[payload.choice as usize].action.clone();
                            if let Some(p) = payload.plan.map(|s| s.trim().to_string()) {
                                if !p.is_empty() {
                                    *self.last_plan.lock().await = Some(truncate_str(&p, 160));
                                }
                            }
                            let chat = payload
                                .chat
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .map(|s| truncate_str(&s, 120));
                            return BotDecision {
                                action: chosen,
                                chat,
                                fallback_notice: None,
                            };
                        }
                        last_err = format!(
                            "Choice {} out of range (valid: 0..={max_idx})",
                            payload.choice
                        );
                        if attempt == 0 {
                            messages.push(json!({
                                "role": "assistant",
                                "content": json!({"choice": payload.choice}).to_string()
                            }));
                            messages.push(json!({
                                "role": "user",
                                "content": format!("{last_err}. Reply with an integer choice between 0 and {max_idx}.")
                            }));
                        }
                    }
                    Err(e) => {
                        last_err = e;
                        break; // Network/HTTP/timeout error -> fall back immediately
                    }
                }
            }

            warn!(
                "OllamaBot '{}' (model={}) failed ({last_err}); falling back to HeuristicBot",
                ctx.bot_name, self.model
            );
            BotDecision {
                action: HeuristicBot::pick_best(&ctx),
                chat: None,
                fallback_notice: Some(format!(
                    "[Bot] {} ({}) fallback to heuristic: {last_err}",
                    ctx.bot_name, self.model
                )),
            }
        })
    }
}

// ======================================================================
// 3. BotCatalog — dynamically discovers local Ollama models via /api/tags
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
}

#[derive(Clone)]
pub struct BotCatalog {
    http: reqwest::Client,
    ollama_url: String,
    ollama_timeout: Duration,
}

impl BotCatalog {
    pub fn new(ollama_url: impl Into<String>, ollama_timeout: Duration) -> Self {
        Self {
            http: reqwest::Client::new(),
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
            description: "Built-in fast rule-based bot (zero dependencies)".to_string(),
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
                    for (idx, m) in models.into_iter().enumerate() {
                        let size_gb = (m.size as f64) / 1_073_741_824.0;
                        let desc = if m.size > 0 {
                            format!("Local Ollama LLM ({size_gb:.1} GB)")
                        } else {
                            "Local Ollama LLM".to_string()
                        };
                        bots.push(BotCatalogEntry {
                            id: idx + 1,
                            name: m.name,
                            kind: "ollama".to_string(),
                            description: desc,
                        });
                    }
                    let notice = if bots.len() == 1 {
                        Some(
                            "Ollama is online, but no models are pulled yet (run `ollama pull qwen3:8b`)."
                                .to_string(),
                        )
                    } else {
                        None
                    };
                    BotCatalogSnapshot {
                        bots,
                        ollama_online: true,
                        ollama_url: self.ollama_url.clone(),
                        notice,
                    }
                }
                Err(e) => BotCatalogSnapshot {
                    bots,
                    ollama_online: false,
                    ollama_url: self.ollama_url.clone(),
                    notice: Some(format!("Failed to parse Ollama /api/tags: {e}")),
                },
            },
            Ok(r) => BotCatalogSnapshot {
                bots,
                ollama_online: false,
                ollama_url: self.ollama_url.clone(),
                notice: Some(format!(
                    "Ollama returned HTTP {} at {}",
                    r.status(),
                    self.ollama_url
                )),
            },
            Err(_) => BotCatalogSnapshot {
                bots,
                ollama_online: false,
                ollama_url: self.ollama_url.clone(),
                notice: Some(format!(
                    "Ollama server not reachable at {} (start `ollama serve` to enable local LLM bots).",
                    self.ollama_url
                )),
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
// Prompt formatting & helper utilities
// ======================================================================

fn color_code_to_idx(code: &str) -> Option<usize> {
    match code.trim().to_lowercase().as_str() {
        "w" | "white" => Some(0),
        "u" | "blue" => Some(1),
        "g" | "green" => Some(2),
        "r" | "red" => Some(3),
        "b" | "black" => Some(4),
        _ => None,
    }
}

fn fmt_cost_vec(val: &Value) -> String {
    let Some(arr) = val.as_array() else {
        return "-".to_string();
    };
    let parts: Vec<String> = arr
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            let n = v.as_u64().unwrap_or(0);
            if n > 0 && i < 5 {
                Some(format!("{n}{}", CODES[i]))
            } else {
                None
            }
        })
        .collect();
    if parts.is_empty() {
        "0".to_string()
    } else {
        parts.join(" ")
    }
}

fn build_compact_prompt(ctx: &BotTurnContext, prev_plan: Option<&str>) -> String {
    let v = &ctx.view;
    let round = v["round"].as_u64().unwrap_or(1);
    let goal = v["winning_score"].as_u64().unwrap_or(15);
    let phase = v["phase"].as_str().unwrap_or("MAIN");
    let final_tag = if v["final_round"].as_bool().unwrap_or(false) {
        " [FINAL ROUND]"
    } else {
        ""
    };

    let mut out = Vec::new();
    out.push(format!(
        "=== STATE: Round {round}{final_tag} | Goal: {goal}pt | Phase: {phase} ==="
    ));

    // Nobles
    let nobles: Vec<String> = v["nobles"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(i, n)| format!("#{}({}pt: {})", i + 1, n["points"], fmt_cost_vec(&n["cost"])))
        .collect();
    out.push(format!("Nobles: {}", nobles.join(", ")));

    // Bank
    let bank_gems: Vec<String> = (0..5)
        .map(|i| format!("{}:{}", CODES[i], v["bank"]["gems"][i].as_u64().unwrap_or(0)))
        .collect();
    out.push(format!(
        "Bank: {} Y:{}",
        bank_gems.join(" "),
        v["bank"]["gold"].as_u64().unwrap_or(0)
    ));

    // Board cards
    for tier in ["3", "2", "1"] {
        let cards: Vec<String> = v["board"][tier]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let b = c["bonus"].as_u64().unwrap_or(0) as usize;
                let pts = c["points"].as_u64().unwrap_or(0);
                format!("#{}({} {}pt cost:{})", i + 1, CODES[b.min(4)], pts, fmt_cost_vec(&c["cost"]))
            })
            .collect();
        out.push(format!("Tier-{tier}: {}", cards.join(" | ")));
    }

    // Players
    out.push("Players:".to_string());
    for p in v["players"].as_array().cloned().unwrap_or_default() {
        let name = p["name"].as_str().unwrap_or("?");
        let you = if name == ctx.bot_name { " (YOU)" } else { "" };
        let sc = p["score"].as_u64().unwrap_or(0);
        let pc = p["purchased_count"].as_u64().unwrap_or(0);
        let tok = p["total_tokens"].as_u64().unwrap_or(0);
        let g = fmt_cost_vec(&p["gems"]);
        let y = p["gold"].as_u64().unwrap_or(0);
        let b = fmt_cost_vec(&p["bonuses"]);
        out.push(format!(
            "  - {name}{you}: {sc}pt ({pc}c) tokens={tok}/10 gems=[{g} Y:{y}] bonuses=[{b}]"
        ));
    }

    // Micro-context: recent events + 1-sentence previous plan
    if !ctx.recent_events.is_empty() {
        out.push("Recent Moves:".to_string());
        for ev in &ctx.recent_events {
            out.push(format!("  * {ev}"));
        }
    }
    if let Some(plan) = prev_plan {
        out.push(format!("Your Previous Plan: {plan}"));
    }

    // Numbered legal actions
    out.push(format!(
        "Legal Actions (pick ONE integer `choice` from 0..={}):",
        ctx.legal_actions.len().saturating_sub(1)
    ));
    for (idx, la) in ctx.legal_actions.iter().enumerate() {
        out.push(format!("  {idx}: {}", la.label));
    }

    out.join("\n")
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
