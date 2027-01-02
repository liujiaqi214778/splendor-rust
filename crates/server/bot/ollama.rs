//! JSON-Schema constrained local LLM bot (`OllamaBot`) with rolling 1-sentence plan memo.

use std::time::Duration;

use futures::future::BoxFuture;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::compute::ComputePool;

use super::{BotAgent, BotDecision, BotTurnContext, HeuristicBot};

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
    pub(super) last_plan: std::sync::Mutex<Option<String>>,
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
