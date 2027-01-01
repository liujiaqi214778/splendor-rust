//! Game-agnostic Rust MCP server (`boardgame-client --mcp`) powered by `rmcp`.
//!
//! Communicates with desktop AI agents (Antigravity, Claude Desktop, Cursor, etc.) over stdio
//! JSON-RPC and bridges to `boardgame-server` over TCP/TLS.
//!
//! Any board game registered on the server works out of the box because the server pushes
//! per-actor numbered `legal_actions` and `rules_prompt`, allowing agents to act via
//! `submit_move(choice=<index>)` without client-side syntax coupling (while still supporting
//! optional legacy text `command` parsing as a fallback).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use boardgame_protocol::DEFAULT_PORT;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::{ServerHandler, ServiceExt, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify};
use tokio::task::JoinHandle;

use crate::net::{NetworkClient, TlsOptions};
use crate::render::{render_bot_list, render_lobby, render_room_detail, strip_ansi};
use crate::{parse_game_command, render_game_board};

// ======================================================================
// Tool Parameter Schemas
// ======================================================================

#[derive(Debug, Deserialize, JsonSchema)]
struct ConnectArgs {
    /// Player username (1-15 non-whitespace characters, default: "AI_Bot")
    #[serde(default)]
    name: Option<String>,
    /// Server hostname or IP (defaults to CLI --host / 127.0.0.1)
    #[serde(default)]
    host: Option<String>,
    /// Server TCP port (defaults to CLI --port / 26104)
    #[serde(default)]
    port: Option<u16>,
    /// Enable TLS encryption (defaults to CLI --tls setting)
    #[serde(default)]
    tls: Option<bool>,
    /// Optional custom CA certificate PEM path for TLS verification
    #[serde(default)]
    tls_ca: Option<String>,
    /// Optional session token from a previous login to resume a disconnected/active match
    #[serde(default)]
    session_token: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct JoinOrCreateArgs {
    /// Room ID to join, or omit/null to create a new room
    #[serde(default)]
    room_id: Option<u64>,
    /// Game name when creating a room (e.g. "Splendor", "TexasHoldem"; defaults to server default)
    #[serde(default)]
    game: Option<String>,
    /// If true (default), auto-pick an open seat (when seat is omitted) and mark ready
    #[serde(default = "default_true")]
    ready: bool,
    /// Optional 1-based seat number to sit in (omit for spectator or auto-seat when ready=true)
    #[serde(default)]
    seat: Option<u64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct SelectSeatArgs {
    /// 1-based seat number to sit/switch seats, or null/0 to return to spectators
    #[serde(default)]
    seat: Option<u64>,
    /// If true, also mark ready after sitting (or start an all-bot exhibition match if spectating)
    #[serde(default)]
    ready: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AddBotArgs {
    /// Bot numeric ID (e.g. "0", "1") or bot name (e.g. "heuristic", "splendor_az_p2_8m_3h") from list_bots()
    target: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct RemoveBotArgs {
    /// Bot seat name to remove (omit to remove the most recently added bot)
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct WaitForTurnArgs {
    /// Maximum seconds to wait for your turn or match end (default: 60)
    #[serde(default = "default_wait_timeout")]
    timeout_sec: u64,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct SubmitMoveArgs {
    /// Recommended (works for ALL games): 0-based index into the numbered Legal Moves list from wait_for_turn()
    #[serde(default)]
    choice: Option<usize>,
    /// Optional legacy text command (e.g. "take r u g", "buy 1 2", "call", "raise 40") if choice is omitted
    #[serde(default)]
    command: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct SendChatArgs {
    /// Chat text to send
    message: String,
    /// Optional target username for a private whisper (omit for room/lobby broadcast)
    #[serde(default)]
    to: Option<String>,
}

fn default_true() -> bool {
    true
}

fn default_wait_timeout() -> u64 {
    60
}

// ======================================================================
// Persistent MCP Session Bridge
// ======================================================================

#[derive(Default)]
struct McpState {
    net: Option<NetworkClient>,
    event_task: Option<JoinHandle<()>>,
    username: Option<String>,
    session_token: Option<String>,
    current_room_id: Option<u64>,
    active_game: Option<String>,
    rules_prompt: Option<String>,
    latest_view: Option<Value>,
    latest_actors: Vec<String>,
    latest_legal_actions: Vec<Value>,
    pending_logs: Vec<String>,
    match_ended_summary: Option<String>,
    disconnected_reason: Option<String>,
}

impl McpState {
    fn reset_game_only(&mut self) {
        self.active_game = None;
        self.rules_prompt = None;
        self.latest_view = None;
        self.latest_actors.clear();
        self.latest_legal_actions.clear();
        self.match_ended_summary = None;
    }

    fn reset_all(&mut self, preserve_token_for: Option<&str>) {
        let keep_token = preserve_token_for
            .and_then(|target| {
                (self.username.as_deref() == Some(target))
                    .then(|| self.session_token.clone())
                    .flatten()
            });
        self.username = None;
        self.session_token = keep_token;
        self.current_room_id = None;
        self.reset_game_only();
        self.pending_logs.clear();
        self.disconnected_reason = None;
    }

    fn drain_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_logs)
    }

    fn is_over(&self) -> bool {
        self.latest_view
            .as_ref()
            .and_then(|v| v["is_over"].as_bool())
            .unwrap_or(false)
    }

    fn is_my_turn(&self) -> bool {
        let Some(user) = self.username.as_deref() else {
            return false;
        };
        if self.latest_view.is_none() || self.is_over() {
            return false;
        }
        if !self.latest_actors.is_empty() {
            return self.latest_actors.iter().any(|a| a == user);
        }
        self.latest_view
            .as_ref()
            .and_then(|v| v["current_player"].as_str())
            == Some(user)
    }

    fn format_board(&self) -> String {
        let (Some(view), Some(user)) = (&self.latest_view, self.username.as_deref()) else {
            return "(No active game board yet)".to_string();
        };
        let gname = self
            .active_game
            .as_deref()
            .or_else(|| view["game"].as_str());
        strip_ansi(&render_game_board(gname, view, user))
    }

    fn format_legal_moves(&self) -> String {
        if self.latest_legal_actions.is_empty() {
            return String::new();
        }
        let mut lines = vec!["Legal Moves (call submit_move with choice=<index>):".to_string()];
        for (idx, item) in self.latest_legal_actions.iter().enumerate() {
            let label = item["label"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| item["action"].to_string());
            lines.push(format!("  [{idx}] {label}"));
        }
        lines.join("\n")
    }

    fn turn_hint(&self) -> String {
        if let Some(reason) = &self.disconnected_reason {
            let tok_hint = self
                .session_token
                .as_deref()
                .map(|t| format!(" Call connect_and_login(..., session_token=\"{t}\") to resume."))
                .unwrap_or_default();
            return format!("Disconnected: {reason}.{tok_hint}");
        }
        if self.latest_view.is_none() {
            return "Waiting for match to start.".to_string();
        }
        if self.is_over() || self.match_ended_summary.is_some() {
            return self
                .match_ended_summary
                .clone()
                .unwrap_or_else(|| "Match is over.".to_string());
        }
        if !self.is_my_turn() {
            let waiting = if !self.latest_actors.is_empty() {
                self.latest_actors.join(", ")
            } else {
                self.latest_view
                    .as_ref()
                    .and_then(|v| v["current_player"].as_str())
                    .unwrap_or("-")
                    .to_string()
            };
            return format!("Waiting for {waiting}'s turn.");
        }

        let phase = self
            .latest_view
            .as_ref()
            .and_then(|v| v["phase"].as_str())
            .unwrap_or("MAIN");
        let mut sections = vec![format!("YOUR TURN (phase: {phase})")];
        if let Some(rules) = self.rules_prompt.as_deref().filter(|s| !s.trim().is_empty()) {
            sections.push(format!("Rules Summary:\n{}", rules.trim()));
        }
        let moves = self.format_legal_moves();
        if !moves.is_empty() {
            sections.push(moves);
        } else {
            sections.push("Submit your move using submit_move(command=...).".to_string());
        }
        sections.join("\n\n")
    }

    fn format_room_or_board(&mut self, room: &Value, prefix: Option<&str>) -> String {
        let mut parts = Vec::new();
        if let Some(p) = prefix {
            parts.push(p.to_string());
        }
        parts.push(strip_ansi(&render_room_detail(room)));
        let logs = self.drain_logs();
        if !logs.is_empty() {
            parts.push(format!("Events:\n{}", logs.join("\n")));
        }
        if self.latest_view.is_some() {
            parts.push(self.format_board());
            parts.push(self.turn_hint());
        }
        parts.join("\n\n")
    }

    fn format_turn_report(&mut self, label: &str, fallback_events: Option<&[Value]>) -> String {
        let mut parts = Vec::new();
        let logs = self.drain_logs();
        if !logs.is_empty() {
            parts.push(format!("{label}:\n{}", logs.join("\n")));
        } else if let Some(evts) = fallback_events
            && !evts.is_empty()
        {
            let rendered: Vec<String> = evts
                .iter()
                .filter_map(|e| e["message"].as_str().map(|m| format!("* {m}")))
                .collect();
            if !rendered.is_empty() {
                parts.push(format!("{label}:\n{}", rendered.join("\n")));
            }
        }
        parts.push(self.format_board());
        parts.push(self.turn_hint());
        parts.join("\n\n")
    }
}

#[derive(Clone)]
pub struct BoardGameMcp {
    state: Arc<Mutex<McpState>>,
    state_changed: Arc<Notify>,
    default_host: String,
    default_port: u16,
    default_tls: TlsOptions,
}

impl BoardGameMcp {
    pub fn new(default_host: String, default_port: u16, default_tls: TlsOptions) -> Self {
        Self {
            state: Arc::new(Mutex::new(McpState::default())),
            state_changed: Arc::new(Notify::new()),
            default_host,
            default_port,
            default_tls,
        }
    }

    async fn require_net(&self) -> Result<(NetworkClient, String), String> {
        let st = self.state.lock().await;
        match (&st.net, &st.username) {
            (Some(net), Some(user)) if net.is_connected() => Ok((net.clone(), user.clone())),
            _ => Err("Not connected. Call connect_and_login(...) first.".to_string()),
        }
    }
}

#[tool_router]
impl BoardGameMcp {
    #[tool(description = "Connect to the online board game server (plaintext TCP or TLS) and log in as a player. Automatically supports session_token resumption after a disconnect.")]
    async fn connect_and_login(&self, Parameters(args): Parameters<ConnectArgs>) -> String {
        let host = args
            .host
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| self.default_host.clone());
        let port = args.port.unwrap_or(self.default_port);
        let raw_name = args
            .name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "AI_Bot".to_string());
        let username = raw_name.split_whitespace().collect::<Vec<_>>().join("_");

        let tls = TlsOptions {
            enabled: args.tls.unwrap_or(self.default_tls.enabled),
            ca_cert_path: args
                .tls_ca
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .or_else(|| self.default_tls.ca_cert_path.clone()),
        };

        // Close any prior connection and optionally inherit cached session_token for the same username.
        let token_to_use = {
            let mut st = self.state.lock().await;
            if let Some(old_net) = st.net.take() {
                old_net.logout();
            }
            if let Some(task) = st.event_task.take() {
                task.abort();
            }
            let cached = args.session_token.or_else(|| {
                (st.username.as_deref() == Some(username.as_str()))
                    .then(|| st.session_token.clone())
                    .flatten()
            });
            st.reset_all(Some(&username));
            cached
        };

        let (net, mut evt_rx) = match NetworkClient::connect_with_tls(&host, port, &tls).await {
            Ok(pair) => pair,
            Err(e) => return format!("Connection Error: {e}"),
        };

        let login_data = match net.login_with_token(&username, token_to_use.as_deref()).await {
            Ok(data) => data,
            Err(e) => {
                net.logout();
                return format!("Login Error: {e}");
            }
        };

        let actual_name = login_data["name"]
            .as_str()
            .unwrap_or(&username)
            .to_string();
        let session_token = login_data["session_token"].as_str().map(String::from);
        let resumed = login_data["resumed"].as_bool().unwrap_or(false);
        let resumed_room = login_data.get("room").filter(|r| r.is_object()).cloned();

        let state_bg = self.state.clone();
        let notify_bg = self.state_changed.clone();
        let event_task = tokio::spawn(async move {
            while let Some((event, data)) = evt_rx.recv().await {
                {
                    let mut st = state_bg.lock().await;
                    match event.as_str() {
                        "room.updated" => {
                            if let Some(n) = data["notice"].as_str() {
                                st.pending_logs.push(format!("[Room] {n}"));
                            }
                            if let Some(rid) = data["room"]["room_id"].as_u64() {
                                st.current_room_id = Some(rid);
                            }
                        }
                        "game.started" => {
                            let g = data["game"].as_str().unwrap_or("Game").to_string();
                            st.active_game = Some(g.clone());
                            if let Some(rules) = data["rules_prompt"].as_str() {
                                st.rules_prompt = Some(rules.to_string());
                            }
                            st.match_ended_summary = None;
                            st.pending_logs.push(format!("[Game Started] {g}"));
                        }
                        "game.state" => {
                            if let Some(view) = data.get("view").filter(|v| v.is_object()) {
                                st.latest_view = Some(view.clone());
                                if st.active_game.is_none() {
                                    st.active_game = data["game"]
                                        .as_str()
                                        .or_else(|| view["game"].as_str())
                                        .map(String::from);
                                }
                                st.latest_actors = data["current_actors"]
                                    .as_array()
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|v| v.as_str().map(String::from))
                                            .collect()
                                    })
                                    .unwrap_or_else(|| {
                                        view["current_player"]
                                            .as_str()
                                            .map(|s| vec![s.to_string()])
                                            .unwrap_or_default()
                                    });
                                st.latest_legal_actions = data["legal_actions"]
                                    .as_array()
                                    .cloned()
                                    .unwrap_or_default();
                            }
                            if let Some(rules) = data["rules_prompt"].as_str() {
                                st.rules_prompt = Some(rules.to_string());
                            }
                            if let Some(evts) = data["events"].as_array() {
                                for ev in evts {
                                    if let Some(msg) = ev["message"].as_str() {
                                        st.pending_logs.push(format!("* {msg}"));
                                    }
                                }
                            }
                        }
                        "game.ended" => {
                            let summary = data["result"]["summary"]
                                .as_str()
                                .unwrap_or("Match ended.")
                                .to_string();
                            st.match_ended_summary = Some(summary.clone());
                            st.latest_actors.clear();
                            st.latest_legal_actions.clear();
                            st.pending_logs.push(format!("[Match Ended] {summary}"));
                        }
                        "chat.message" => {
                            let scope = data["scope"].as_str().unwrap_or("chat");
                            let from = data["from"].as_str().unwrap_or("?");
                            let msg = data["message"].as_str().unwrap_or("");
                            st.pending_logs.push(format!("[{scope}] {from}: {msg}"));
                        }
                        "server.closed" | "connection.lost" => {
                            let reason = data["reason"]
                                .as_str()
                                .unwrap_or("Connection closed")
                                .to_string();
                            st.disconnected_reason = Some(reason.clone());
                            st.pending_logs.push(format!("[Disconnected] {reason}"));
                        }
                        _ => {}
                    }
                }
                notify_bg.notify_waiters();
            }
        });

        {
            let mut st = self.state.lock().await;
            st.net = Some(net);
            st.event_task = Some(event_task);
            st.username = Some(actual_name.clone());
            st.session_token = session_token.clone();
            st.disconnected_reason = None;
            if let Some(r) = &resumed_room {
                st.current_room_id = r["room_id"].as_u64();
            }
        }

        if resumed {
            tokio::time::sleep(Duration::from_millis(60)).await;
            let mut st = self.state.lock().await;
            if let Some(r) = &resumed_room {
                let prefix = format!(
                    "Reconnected to {host}:{port} as '{actual_name}' (session resumed)."
                );
                return st.format_room_or_board(r, Some(&prefix));
            }
        }

        let overview = strip_ansi(&render_lobby(&login_data["lobby"], &actual_name));
        let tls_tag = if tls.is_tls() { " [TLS]" } else { "" };
        let token_note = session_token
            .as_deref()
            .map(|t| format!("\nSession token (for reconnect): {t}"))
            .unwrap_or_default();
        format!(
            "Connected to {host}:{port}{tls_tag} as '{actual_name}'.{token_note}\n\n{overview}"
        )
    }

    #[tool(description = "List online players and available game rooms in the lobby.")]
    async fn list_lobby(&self) -> String {
        let (net, user) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };
        match net.request("lobby.state", json!({})).await {
            Ok(snap) => strip_ansi(&render_lobby(&snap, &user)),
            Err(e) => format!("Error: {e}"),
        }
    }

    #[tool(description = "Join an existing room by room_id, or omit room_id to create a new room for any server-supported game (e.g. Splendor, TexasHoldem).")]
    async fn join_or_create_room(
        &self,
        Parameters(args): Parameters<JoinOrCreateArgs>,
    ) -> String {
        let (net, _) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };

        let (action, mut payload) = match args.room_id {
            Some(rid) => ("room.join", json!({ "room_id": rid })),
            None => match args.game.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(g) => ("room.create", json!({ "game": g })),
                None => ("room.create", json!({})),
            },
        };
        if let Some(seat) = args.seat {
            payload["seat"] = json!(seat);
        } else if args.ready {
            payload["seat"] = json!("auto");
        }

        let mut room = match net.request(action, payload).await {
            Ok(res) => res["room"].clone(),
            Err(e) => return format!("Error: {e}"),
        };
        let rid = room["room_id"].as_u64().unwrap_or(0);
        {
            let mut st = self.state.lock().await;
            st.current_room_id = Some(rid);
            st.reset_game_only();
        }

        if args.ready
            && let Ok(res) = net.request("room.ready", json!({})).await
        {
            room = res["room"].clone();
        }

        tokio::time::sleep(Duration::from_millis(60)).await;
        let mut st = self.state.lock().await;
        st.format_room_or_board(&room, None)
    }

    #[tool(description = "Sit in a numbered seat inside the current waiting room, or stand up to spectate (seat=null or 0).")]
    async fn select_seat(&self, Parameters(args): Parameters<SelectSeatArgs>) -> String {
        let (net, user) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };
        if self.state.lock().await.current_room_id.is_none() {
            return "Error: Not in a room. Call join_or_create_room(...) first.".to_string();
        }

        let seat_val = match args.seat {
            Some(n) if n > 0 => json!(n),
            _ => Value::Null,
        };
        let mut room = match net.request("room.seat", json!({ "seat": seat_val })).await {
            Ok(res) => res["room"].clone(),
            Err(e) => return format!("Error: {e}"),
        };

        let already_ready = room["players"].as_array().is_some_and(|arr| {
            arr.iter()
                .any(|p| p["name"].as_str() == Some(user.as_str()) && p["ready"].as_bool() == Some(true))
        });
        if args.ready
            && !already_ready
            && let Ok(res) = net.request("room.ready", json!({})).await
        {
            room = res["room"].clone();
        }

        tokio::time::sleep(Duration::from_millis(60)).await;
        let prefix = match args.seat {
            Some(n) if n > 0 => format!("Seated at Seat #{n}."),
            _ => "Moved to the spectator area.".to_string(),
        };
        let mut st = self.state.lock().await;
        st.format_room_or_board(&room, Some(&prefix))
    }

    #[tool(description = "List server-available bots (heuristic, ONNX neural+MCTS models, Ollama LLMs) compatible with the current room's game.")]
    async fn list_bots(&self) -> String {
        let (net, _) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };
        match net.request("bot.list", json!({})).await {
            Ok(data) => strip_ansi(&render_bot_list(&data)),
            Err(e) => format!("Error: {e}"),
        }
    }

    #[tool(description = "Add a server-hosted bot to the current waiting room (auto-ready).")]
    async fn add_bot(&self, Parameters(args): Parameters<AddBotArgs>) -> String {
        let (net, _) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };
        if self.state.lock().await.current_room_id.is_none() {
            return "Error: Not in a room. Call join_or_create_room(...) first.".to_string();
        }
        let target = args.target.trim().to_string();
        let res = match net.request("room.bot_add", json!({ "target": target })).await {
            Ok(r) => r,
            Err(e) => return format!("Error: {e}"),
        };
        tokio::time::sleep(Duration::from_millis(60)).await;
        let prefix = format!(
            "Added bot '{}' ({}).",
            res["bot_name"].as_str().unwrap_or("bot"),
            res["model"].as_str().unwrap_or(&target),
        );
        let mut st = self.state.lock().await;
        st.format_room_or_board(&res["room"], Some(&prefix))
    }

    #[tool(description = "Remove a bot from the current waiting room (omit name to remove the last added bot).")]
    async fn remove_bot(&self, Parameters(args): Parameters<RemoveBotArgs>) -> String {
        let (net, _) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };
        if self.state.lock().await.current_room_id.is_none() {
            return "Error: Not in a room. Call join_or_create_room(...) first.".to_string();
        }
        let payload = match args.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => json!({ "name": n }),
            None => json!({}),
        };
        let res = match net.request("room.bot_remove", payload).await {
            Ok(r) => r,
            Err(e) => return format!("Error: {e}"),
        };
        tokio::time::sleep(Duration::from_millis(60)).await;
        let prefix = format!("Removed bot '{}'.", res["removed"].as_str().unwrap_or("bot"));
        let mut st = self.state.lock().await;
        st.format_room_or_board(&res["room"], Some(&prefix))
    }

    #[tool(description = "Wait until it is your turn (or the match ends) and return the latest board state, events, rules summary, and numbered legal moves.")]
    async fn wait_for_turn(&self, Parameters(args): Parameters<WaitForTurnArgs>) -> String {
        if let Err(e) = self.require_net().await {
            return format!("Error: {e}");
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(args.timeout_sec.max(1));

        loop {
            let notified = self.state_changed.notified();
            tokio::pin!(notified);
            {
                let st = self.state.lock().await;
                if st.match_ended_summary.is_some()
                    || st.disconnected_reason.is_some()
                    || st.is_over()
                    || st.is_my_turn()
                {
                    break;
                }
                notified.as_mut().enable();
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                break;
            }
        }

        let mut st = self.state.lock().await;
        st.format_turn_report("Recent Events", None)
    }

    #[tool(description = "Submit your move for the active match. Prefer `choice` (0-based index from wait_for_turn's Legal Moves, works for EVERY game) or pass a text `command` fallback.")]
    async fn submit_move(&self, Parameters(args): Parameters<SubmitMoveArgs>) -> String {
        let (net, _) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };

        let action = {
            let st = self.state.lock().await;
            if st.active_game.is_none() || st.latest_view.is_none() {
                return "Error: Not in an active game.".to_string();
            }
            if let Some(choice) = args.choice {
                if let Some(entry) = st.latest_legal_actions.get(choice) {
                    entry["action"].clone()
                } else {
                    let count = st.latest_legal_actions.len();
                    return format!(
                        "Error: choice {choice} is out of range (valid: 0..{count}).\n\n{}",
                        st.turn_hint()
                    );
                }
            } else if let Some(cmd) = args.command.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let tokens: Vec<&str> = cmd.split_whitespace().collect();
                match parse_game_command(st.active_game.as_deref(), &tokens) {
                    Ok(act) => act,
                    Err(msg) => {
                        return format!("Syntax Error: {msg}\n\n{}", st.turn_hint());
                    }
                }
            } else {
                return format!(
                    "Error: Provide either `choice` (0-based index from Legal Moves) or `command`.\n\n{}",
                    st.turn_hint()
                );
            }
        };

        let res = match net.request("game.action", json!({ "action": action })).await {
            Ok(r) => r,
            Err(e) => {
                let st = self.state.lock().await;
                return format!("Illegal Move Rejected: {e}\n\n{}", st.turn_hint());
            }
        };

        tokio::time::sleep(Duration::from_millis(60)).await;
        let fallback = res["events"].as_array().map(Vec::as_slice);
        let mut st = self.state.lock().await;
        st.format_turn_report("Events", fallback)
    }

    #[tool(description = "Send a chat message to the current room/lobby, or whisper privately to a specific online player.")]
    async fn send_chat(&self, Parameters(args): Parameters<SendChatArgs>) -> String {
        let (net, _) = match self.require_net().await {
            Ok(v) => v,
            Err(e) => return format!("Error: {e}"),
        };
        let mut payload = json!({ "message": args.message });
        if let Some(to) = args.to.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            payload["to"] = json!(to);
        }
        match net.request("chat.send", payload).await {
            Ok(_) => match args.to.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(to) => format!("Sent whisper to {to}: {}", args.message),
                None => format!("Sent chat: {}", args.message),
            },
            Err(e) => format!("Error: {e}"),
        }
    }

    #[tool(description = "Leave the current room/match cleanly and disconnect from the server.")]
    async fn leave_and_disconnect(&self) -> String {
        let (net_opt, in_room) = {
            let st = self.state.lock().await;
            (st.net.clone(), st.current_room_id.is_some())
        };
        let Some(net) = net_opt else {
            return "Already disconnected.".to_string();
        };
        if in_room && net.is_connected() {
            let _ = net.request("room.leave", json!({})).await;
        }
        net.logout();
        let mut st = self.state.lock().await;
        st.net = None;
        if let Some(task) = st.event_task.take() {
            task.abort();
        }
        st.reset_all(None);
        "Left room and disconnected cleanly.".to_string()
    }
}

#[tool_handler(
    name = "boardgame-mcp",
    instructions = "Game-agnostic MCP client for boardgame-server (Splendor, Texas Hold'em, and future games). Call connect_and_login -> join_or_create_room -> wait_for_turn -> submit_move(choice=<index>)."
)]
impl ServerHandler for BoardGameMcp {}

/// Run the game-agnostic MCP server over stdin/stdout (stdout is strictly reserved for JSON-RPC).
pub async fn run_mcp_stdio(
    default_host: String,
    default_port: u16,
    default_tls: TlsOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    // Route all diagnostic logs strictly to stderr so stdout only carries MCP JSON-RPC frames.
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .try_init();

    let port = if default_port == 0 {
        DEFAULT_PORT
    } else {
        default_port
    };
    let handler = BoardGameMcp::new(default_host, port, default_tls);
    let service = handler.serve(rmcp::transport::stdio()).await?;
    service.waiting().await?;
    Ok(())
}
