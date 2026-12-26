//! Central Lobby coordinator routing logins, room lifecycles, chat, and admin commands.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use boardgame_engine::{ComputePool, GameRegistry};
use boardgame_protocol::{
    ERR_AUTH, ERR_FULL, ERR_INVALID_REQ, ERR_LOCKED, ERR_NOT_FOUND, ERR_ROOM_STATE, ERR_VERSION,
    PROTOCOL_VERSION,
};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tracing::info;

use crate::bot::BotCatalog;
use crate::room::Room;
use crate::session::ClientHandle;

#[derive(Clone)]
struct PlayerEntry {
    name: String,
    handle: ClientHandle,
    room_id: Option<u32>,
}

struct LobbyInner {
    players: HashMap<String, PlayerEntry>,
    conn_to_name: HashMap<u64, String>,
    rooms: BTreeMap<u32, Arc<Room>>,
    next_room_id: u32,
    locked: bool,
    total_attempts: u64,
    total_logins: u64,
}

pub struct LobbyManager {
    max_players: usize,
    max_rooms: usize,
    turn_timeout_override: Option<u64>,
    registry: GameRegistry,
    compute: ComputePool,
    bot_catalog: BotCatalog,
    started_at: Instant,
    inner: Mutex<LobbyInner>,
}

impl LobbyManager {
    pub fn new(
        max_players: usize,
        max_rooms: usize,
        default_rooms: usize,
        default_game: &str,
        turn_timeout_override: Option<u64>,
        compute: ComputePool,
        bot_catalog: BotCatalog,
    ) -> Arc<Self> {
        let registry = GameRegistry::with_builtin_games();
        let mut rooms = BTreeMap::new();
        let factory = registry
            .get(default_game)
            .expect("default game must be registered");

        let mut next_room_id = 0u32;
        for _ in 0..default_rooms {
            let room = Room::new(
                next_room_id,
                factory.clone(),
                compute.clone(),
                turn_timeout_override,
            );
            rooms.insert(next_room_id, room);
            next_room_id += 1;
        }

        Arc::new(Self {
            max_players,
            max_rooms,
            turn_timeout_override,
            registry,
            compute,
            bot_catalog,
            started_at: Instant::now(),
            inner: Mutex::new(LobbyInner {
                players: HashMap::new(),
                conn_to_name: HashMap::new(),
                rooms,
                next_room_id,
                locked: false,
                total_attempts: 0,
                total_logins: 0,
            }),
        })
    }

    pub fn compute_pool(&self) -> &ComputePool {
        &self.compute
    }

    pub fn bot_catalog(&self) -> &BotCatalog {
        &self.bot_catalog
    }

    pub async fn lobby_snapshot(&self) -> Value {
        let (players_meta, rooms_vec): (Vec<(String, Option<u32>)>, Vec<Arc<Room>>) = {
            let guard = self.inner.lock().await;
            let mut p: Vec<(String, Option<u32>)> = guard
                .players
                .values()
                .map(|e| (e.name.clone(), e.room_id))
                .collect();
            p.sort_by(|a, b| a.0.cmp(&b.0));
            let r = guard.rooms.values().cloned().collect();
            (p, r)
        };

        let mut room_summaries = Vec::with_capacity(rooms_vec.len());
        let mut seat_states: HashMap<String, (bool, bool, bool)> = HashMap::new();
        for room in &rooms_vec {
            let summary = room.summary().await;
            if let Some(arr) = summary.get("players").and_then(|v| v.as_array()) {
                for p in arr {
                    if let Some(name) = p.get("name").and_then(|v| v.as_str()) {
                        let ready = p.get("ready").and_then(|v| v.as_bool()).unwrap_or(false);
                        let in_game = p.get("status").and_then(|v| v.as_str()) == Some("PLAYING");
                        seat_states.insert(name.to_string(), (true, ready, in_game));
                    }
                }
            }
            if let Some(arr) = summary.get("spectators").and_then(|v| v.as_array()) {
                for sp in arr {
                    if let Some(name) = sp.get("name").and_then(|v| v.as_str()) {
                        seat_states
                            .entry(name.to_string())
                            .or_insert((false, false, false));
                    }
                }
            }
            room_summaries.push(summary);
        }

        let players_json: Vec<Value> = players_meta
            .into_iter()
            .map(|(name, room_id)| {
                let (is_seated, ready, in_game) =
                    seat_states.get(&name).copied().unwrap_or((false, false, false));
                let status = if in_game {
                    "PLAYING"
                } else if room_id.is_some() {
                    if !is_seated {
                        "SPECTATING"
                    } else if ready {
                        "READY"
                    } else {
                        "IN_ROOM"
                    }
                } else {
                    "LOBBY"
                };
                json!({
                    "name": name,
                    "status": status,
                    "room_id": room_id,
                    "ready": ready,
                })
            })
            .collect();

        json!({
            "players": players_json,
            "rooms": room_summaries,
            "games": self.registry.list_specs(),
        })
    }

    pub async fn handle_request(
        &self,
        handle: &ClientHandle,
        req_id: &str,
        action: &str,
        data: Value,
    ) {
        let Some(obj) = data.as_object() else {
            handle.reply_error(req_id, ERR_INVALID_REQ, "'data' must be an object");
            return;
        };

        if action == "auth.login" {
            self.handle_login(handle, req_id, obj).await;
            return;
        }

        let player_name = {
            let guard = self.inner.lock().await;
            guard.conn_to_name.get(&handle.conn_id).cloned()
        };
        let Some(name) = player_name else {
            handle.reply_error(req_id, ERR_AUTH, "Authenticate with 'auth.login' first");
            return;
        };

        match action {
            "ping" => {
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                handle.reply(req_id, json!({ "ts": ts }));
            }
            "lobby.state" => {
                let snap = self.lobby_snapshot().await;
                handle.reply(req_id, snap);
            }
            "room.create" => self.handle_room_create(&name, handle, req_id, obj).await,
            "room.join" => self.handle_room_join(&name, handle, req_id, obj).await,
            "room.seat" => self.handle_room_seat(&name, handle, req_id, obj).await,
            "room.leave" => self.handle_room_leave(&name, handle, req_id).await,
            "room.info" => self.handle_room_info(&name, handle, req_id, obj).await,
            "room.config" => self.handle_room_config(&name, handle, req_id, obj).await,
            "room.ready" => self.handle_room_ready(&name, handle, req_id).await,
            "bot.list" => self.handle_bot_list(handle, req_id).await,
            "room.bot_add" => self.handle_room_bot_add(&name, handle, req_id, obj).await,
            "room.bot_remove" => self.handle_room_bot_remove(&name, handle, req_id, obj).await,
            "game.action" => self.handle_game_action(&name, handle, req_id, obj).await,
            "game.delegate" => self.handle_game_delegate(&name, handle, req_id, obj).await,
            "chat.send" => self.handle_chat(&name, handle, req_id, obj).await,
            _ => {
                handle.reply_error(req_id, ERR_INVALID_REQ, format!("Unknown action '{action}'"));
            }
        }
    }

    pub async fn disconnect(&self, conn_id: u64) {
        let removed: Option<(String, Option<Arc<Room>>)> = {
            let mut guard = self.inner.lock().await;
            let Some(name) = guard.conn_to_name.remove(&conn_id) else {
                return;
            };
            let room_arc = guard
                .players
                .remove(&name)
                .and_then(|p| p.room_id)
                .and_then(|rid| guard.rooms.get(&rid).cloned());
            Some((name, room_arc))
        };

        if let Some((name, room_opt)) = removed {
            if let Some(room) = room_opt {
                room.remove_player(&name, "disconnected from").await;
            }
            info!("Player '{name}' disconnected");
        }
    }

    // ------------------------------------------------------------------
    // Request handlers
    // ------------------------------------------------------------------

    async fn handle_login(
        &self,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let name_result: Result<String, (&'static str, String)> = {
            let mut guard = self.inner.lock().await;
            guard.total_attempts += 1;

            if guard.conn_to_name.contains_key(&handle.conn_id) {
                Err((ERR_AUTH, "Already logged in".to_string()))
            } else {
                let version = data.get("version").and_then(|v| v.as_str()).unwrap_or("");
                if version != PROTOCOL_VERSION {
                    Err((
                        ERR_VERSION,
                        format!(
                            "Protocol mismatch: client={version}, server={PROTOCOL_VERSION}"
                        ),
                    ))
                } else if guard.locked {
                    Err((ERR_LOCKED, "Server is currently locked".to_string()))
                } else if guard.players.len() >= self.max_players {
                    Err((
                        ERR_FULL,
                        format!("Server is full (max {} players)", self.max_players),
                    ))
                } else {
                    let name = data
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if name.is_empty()
                        || name.chars().count() > 15
                        || name.chars().any(char::is_whitespace)
                    {
                        Err((
                            ERR_AUTH,
                            "Username must be 1-15 non-whitespace characters".to_string(),
                        ))
                    } else if guard.players.contains_key(&name) {
                        Err((ERR_AUTH, format!("Username '{name}' is already online")))
                    } else {
                        guard.players.insert(
                            name.clone(),
                            PlayerEntry {
                                name: name.clone(),
                                handle: handle.clone(),
                                room_id: None,
                            },
                        );
                        guard.conn_to_name.insert(handle.conn_id, name.clone());
                        guard.total_logins += 1;
                        Ok(name)
                    }
                }
            }
        };

        match name_result {
            Ok(name) => {
                info!("Player '{name}' logged in from {}", handle.peer);
                let snap = self.lobby_snapshot().await;
                handle.reply(req_id, json!({ "name": name, "lobby": snap }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_room_create(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let game_name = data
            .get("game")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Splendor");

        let factory = match self.registry.get(game_name) {
            Ok(f) => f,
            Err(msg) => {
                handle.reply_error(req_id, ERR_NOT_FOUND, msg);
                return;
            }
        };

        // Check if player is currently in an active playing match
        let prev_room = {
            let guard = self.inner.lock().await;
            guard
                .players
                .get(name)
                .and_then(|p| p.room_id)
                .and_then(|rid| guard.rooms.get(&rid).cloned())
        };
        if let Some(r) = &prev_room
            && r.is_user_actively_playing(name).await
        {
            handle.reply_error(req_id, ERR_ROOM_STATE, "Leave your active game first");
            return;
        }

        let new_room = {
            let mut guard = self.inner.lock().await;
            if guard.rooms.len() >= self.max_rooms {
                handle.reply_error(
                    req_id,
                    ERR_FULL,
                    format!("Max rooms ({}) reached", self.max_rooms),
                );
                return;
            }
            let rid = guard.next_room_id;
            guard.next_room_id += 1;
            let room = Room::new(
                rid,
                factory,
                self.compute.clone(),
                self.turn_timeout_override,
            );
            guard.rooms.insert(rid, room.clone());
            room
        };

        if let Some(old) = prev_room {
            old.remove_player(name, "left").await;
        }

        match new_room.add_spectator(name.to_string(), handle.clone()).await {
            Ok((mut summary, _)) => {
                if let Some((seat_opt, auto_sit)) = parse_optional_seat_param(data)
                    && let Ok((_, updated)) = new_room.select_seat(name, seat_opt, auto_sit).await
                {
                    summary = updated;
                }
                let mut guard = self.inner.lock().await;
                if let Some(p) = guard.players.get_mut(name) {
                    p.room_id = Some(new_room.room_id);
                }
                handle.reply(req_id, json!({ "room": summary }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_room_join(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let Some(room_id) = data.get("room_id").and_then(|v| v.as_u64()).map(|n| n as u32) else {
            handle.reply_error(req_id, ERR_INVALID_REQ, "'room_id' must be a non-negative integer");
            return;
        };

        let (prev_room, target_room) = {
            let guard = self.inner.lock().await;
            let prev = guard
                .players
                .get(name)
                .and_then(|p| p.room_id)
                .and_then(|rid| guard.rooms.get(&rid).cloned());
            let target = guard.rooms.get(&room_id).cloned();
            (prev, target)
        };

        let Some(target) = target_room else {
            handle.reply_error(req_id, ERR_NOT_FOUND, format!("Room #{room_id} does not exist"));
            return;
        };

        if let Some(prev) = &prev_room {
            if prev.room_id == room_id {
                let mut summary = target.summary().await;
                if let Some((seat_opt, auto_sit)) = parse_optional_seat_param(data) {
                    match target.select_seat(name, seat_opt, auto_sit).await {
                        Ok((_, updated)) => summary = updated,
                        Err((code, msg)) => {
                            handle.reply_error(req_id, code, msg);
                            return;
                        }
                    }
                }
                handle.reply(req_id, json!({ "room": summary }));
                return;
            }
            if prev.is_user_actively_playing(name).await {
                handle.reply_error(req_id, ERR_ROOM_STATE, "Cannot switch rooms during a game");
                return;
            }
        }

        match target.add_spectator(name.to_string(), handle.clone()).await {
            Ok((mut summary, live_state)) => {
                if let Some(prev) = prev_room {
                    prev.remove_player(name, "left").await;
                }
                {
                    let mut guard = self.inner.lock().await;
                    if let Some(p) = guard.players.get_mut(name) {
                        p.room_id = Some(room_id);
                    }
                }
                if let Some((seat_opt, auto_sit)) = parse_optional_seat_param(data)
                    && let Ok((_, updated)) = target.select_seat(name, seat_opt, auto_sit).await
                {
                    summary = updated;
                }
                handle.reply(req_id, json!({ "room": summary }));
                if let Some(state_payload) = live_state {
                    let _ = handle.push("game.state", state_payload);
                }
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_room_seat(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let Some(room) = self.current_room_of(name).await else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "Join a room before selecting a seat");
            return;
        };

        let (seat_opt, auto_sit) = match data.get("seat") {
            None | Some(Value::Null) => (None, false),
            Some(Value::String(s)) if s.trim().eq_ignore_ascii_case("auto") => (None, true),
            Some(Value::String(s)) => match s.trim().parse::<i64>() {
                Ok(n) if n > 0 => (Some(n as usize), false),
                Ok(_) => (None, false),
                Err(_) => {
                    handle.reply_error(
                        req_id,
                        ERR_INVALID_REQ,
                        "'seat' must be an integer, 'auto', or null",
                    );
                    return;
                }
            },
            Some(Value::Number(n)) => match n.as_i64() {
                Some(v) if v > 0 => (Some(v as usize), false),
                _ => (None, false),
            },
            _ => {
                handle.reply_error(
                    req_id,
                    ERR_INVALID_REQ,
                    "'seat' must be an integer, 'auto', or null",
                );
                return;
            }
        };

        match room.select_seat(name, seat_opt, auto_sit).await {
            Ok((assigned, summary)) => {
                handle.reply(req_id, json!({ "seat": assigned, "room": summary }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_room_leave(&self, name: &str, handle: &ClientHandle, req_id: &str) {
        let prev = {
            let mut guard = self.inner.lock().await;
            let Some(p) = guard.players.get_mut(name) else {
                return;
            };
            let rid = p.room_id.take();
            rid.map(|id| (id, guard.rooms.get(&id).cloned()))
        };

        let Some((prev_id, room_opt)) = prev else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "You are not in any room");
            return;
        };
        if let Some(room) = room_opt {
            room.remove_player(name, "left").await;
        }
        let snap = self.lobby_snapshot().await;
        handle.reply(req_id, json!({ "left_room_id": prev_id, "lobby": snap }));
    }

    async fn handle_room_info(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let target_id = if let Some(v) = data.get("room_id") {
            if v.is_null() {
                let guard = self.inner.lock().await;
                guard.players.get(name).and_then(|p| p.room_id)
            } else {
                match v.as_u64() {
                    Some(n) => Some(n as u32),
                    None => {
                        handle.reply_error(req_id, ERR_INVALID_REQ, "'room_id' must be an integer");
                        return;
                    }
                }
            }
        } else {
            let guard = self.inner.lock().await;
            guard.players.get(name).and_then(|p| p.room_id)
        };

        let Some(rid) = target_id else {
            handle.reply_error(
                req_id,
                ERR_ROOM_STATE,
                "Specify a room_id or join a room first",
            );
            return;
        };

        let room = {
            let guard = self.inner.lock().await;
            guard.rooms.get(&rid).cloned()
        };
        let Some(room) = room else {
            handle.reply_error(req_id, ERR_NOT_FOUND, format!("Room #{rid} does not exist"));
            return;
        };
        let summary = room.summary().await;
        handle.reply(req_id, json!({ "room": summary }));
    }

    async fn handle_room_config(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let room = self.current_room_of(name).await;
        let Some(room) = room else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "Join a room before changing settings");
            return;
        };
        let Some(settings) = data.get("settings").and_then(|v| v.as_object()) else {
            handle.reply_error(
                req_id,
                ERR_INVALID_REQ,
                "'settings' must be a non-empty object",
            );
            return;
        };

        match room.update_config(name, handle.conn_id, settings).await {
            Ok((applied, summary)) => {
                handle.reply(req_id, json!({ "applied": applied, "room": summary }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_room_ready(&self, name: &str, handle: &ClientHandle, req_id: &str) {
        let Some(room) = self.current_room_of(name).await else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "Join a room before toggling ready");
            return;
        };
        match room.toggle_ready(name).await {
            Ok((ready, summary)) => {
                handle.reply(req_id, json!({ "ready": ready, "room": summary }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_bot_list(&self, handle: &ClientHandle, req_id: &str) {
        let snap = self.bot_catalog.list_available().await;
        handle.reply(req_id, snap.to_client_json());
    }

    async fn handle_room_bot_add(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let Some(room) = self.current_room_of(name).await else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "Join a room before adding a bot");
            return;
        };
        let target = match data.get("target") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => {
                handle.reply_error(
                    req_id,
                    ERR_INVALID_REQ,
                    "Specify 'target' (bot id or name; run `bot list` first)",
                );
                return;
            }
        };

        let (entry, agent) = match self.bot_catalog.create_bot(&target).await {
            Ok(pair) => pair,
            Err(msg) => {
                handle.reply_error(req_id, ERR_NOT_FOUND, msg);
                return;
            }
        };

        match room
            .add_bot(name, handle.conn_id, entry.clone(), agent)
            .await
        {
            Ok((bot_name, summary)) => {
                handle.reply(
                    req_id,
                    json!({
                        "bot_name": bot_name,
                        "model": entry.name,
                        "room": summary,
                    }),
                );
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_room_bot_remove(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let Some(room) = self.current_room_of(name).await else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "Join a room before removing a bot");
            return;
        };
        let target_name = data.get("name").and_then(|v| v.as_str());
        match room.remove_bot(name, handle.conn_id, target_name).await {
            Ok((removed, summary)) => {
                handle.reply(req_id, json!({ "removed": removed, "room": summary }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_game_action(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let Some(room) = self.current_room_of(name).await else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "You are not in an active game");
            return;
        };
        let Some(action) = data.get("action").filter(|v| v.is_object()).cloned() else {
            handle.reply_error(
                req_id,
                ERR_INVALID_REQ,
                "'action' payload must be an object",
            );
            return;
        };

        match room.apply_player_action(name, action).await {
            Ok(events) => {
                handle.reply(req_id, json!({ "events": events }));
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_game_delegate(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let Some(room) = self.current_room_of(name).await else {
            handle.reply_error(req_id, ERR_ROOM_STATE, "You are not in an active game");
            return;
        };

        let disable = data
            .get("off")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || matches!(data.get("target"), Some(Value::Null));

        let resolved = if disable {
            None
        } else {
            let target = match data.get("target") {
                Some(Value::String(s)) => s.trim().to_string(),
                Some(Value::Number(n)) => n.to_string(),
                _ => {
                    handle.reply_error(
                        req_id,
                        ERR_INVALID_REQ,
                        "Specify 'target' (bot id or name) or 'off': true",
                    );
                    return;
                }
            };
            if matches!(target.to_lowercase().as_str(), "off" | "none" | "stop") {
                None
            } else {
                match self.bot_catalog.create_bot(&target).await {
                    Ok((entry, agent)) => Some((entry.name, agent)),
                    Err(msg) => {
                        handle.reply_error(req_id, ERR_NOT_FOUND, msg);
                        return;
                    }
                }
            }
        };

        match room.set_delegate(name, resolved).await {
            Ok((model, summary)) => {
                handle.reply(
                    req_id,
                    json!({
                        "delegated": model.is_some(),
                        "model": model,
                        "room": summary,
                    }),
                );
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn handle_chat(
        &self,
        name: &str,
        handle: &ClientHandle,
        req_id: &str,
        data: &serde_json::Map<String, Value>,
    ) {
        let text = data
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if text.is_empty() {
            handle.reply_error(req_id, ERR_INVALID_REQ, "Chat message cannot be empty");
            return;
        }

        if let Some(target_raw) = data.get("to").and_then(|v| v.as_str()) {
            let target = target_raw.trim();
            if !target.is_empty() {
                let recipient = {
                    let guard = self.inner.lock().await;
                    guard.players.get(target).map(|p| p.handle.clone())
                };
                let Some(rec_handle) = recipient else {
                    handle.reply_error(req_id, ERR_NOT_FOUND, format!("Player '{target}' is offline"));
                    return;
                };
                let payload = json!({
                    "scope": "whisper",
                    "from": name,
                    "to": target,
                    "message": text,
                });
                let _ = rec_handle.push("chat.message", payload.clone());
                if rec_handle.conn_id != handle.conn_id {
                    let _ = handle.push("chat.message", payload);
                }
                handle.reply(req_id, json!({ "delivered": true }));
                return;
            }
        }

        if let Some(room) = self.current_room_of(name).await {
            room.broadcast_chat(name, text).await;
        } else {
            let peers: Vec<ClientHandle> = {
                let guard = self.inner.lock().await;
                guard
                    .players
                    .values()
                    .filter(|p| p.room_id.is_none())
                    .map(|p| p.handle.clone())
                    .collect()
            };
            let payload = json!({
                "scope": "lobby",
                "from": name,
                "message": text,
            });
            for peer in peers {
                let _ = peer.push("chat.message", payload.clone());
            }
        }
        handle.reply(req_id, json!({ "delivered": true }));
    }

    async fn current_room_of(&self, name: &str) -> Option<Arc<Room>> {
        let guard = self.inner.lock().await;
        let rid = guard.players.get(name)?.room_id?;
        guard.rooms.get(&rid).cloned()
    }

    // ------------------------------------------------------------------
    // Admin commands
    // ------------------------------------------------------------------

    pub async fn set_locked(&self, locked: bool) {
        self.inner.lock().await.locked = locked;
    }

    pub async fn is_locked(&self) -> bool {
        self.inner.lock().await.locked
    }

    pub async fn kick_player(&self, name: &str, reason: &str) -> bool {
        let target = {
            let guard = self.inner.lock().await;
            guard.players.get(name).map(|p| p.handle.clone())
        };
        if let Some(h) = target {
            h.kick(reason);
            self.disconnect(h.conn_id).await;
            true
        } else {
            false
        }
    }

    pub async fn kick_all(&self, reason: &str) {
        let handles: Vec<ClientHandle> = {
            let guard = self.inner.lock().await;
            guard.players.values().map(|p| p.handle.clone()).collect()
        };
        for h in handles {
            h.kick(reason);
            self.disconnect(h.conn_id).await;
        }
    }

    pub async fn shutdown(&self) {
        self.set_locked(true).await;
        let rooms: Vec<Arc<Room>> = self.inner.lock().await.rooms.values().cloned().collect();
        for r in rooms {
            r.shutdown().await;
        }
        self.kick_all("Server is shutting down").await;
    }

    pub fn ollama_url(&self) -> &str {
        self.bot_catalog.ollama_url()
    }

    pub fn report_help() -> &'static str {
        "Usage: report <scope>\n  \
         report p | player   Online players & connection summary\n  \
         report b | bot      Ollama backend status & available bot models\n  \
         report r | room     Room statuses, seats, and active games\n  \
         report a | all      Full server report (uptime, players, bots, rooms)\n  \
         report -h           Show this help"
    }

    pub async fn format_report(&self, scope: Option<&str>) -> String {
        let mode = match scope.map(|s| s.trim().to_lowercase()).as_deref() {
            None | Some("") | Some("-h") | Some("--help") | Some("help") => {
                return Self::report_help().to_string();
            }
            Some("p") | Some("player") | Some("players") => "player",
            Some("b") | Some("bot") | Some("bots") => "bot",
            Some("r") | Some("room") | Some("rooms") => "room",
            Some("a") | Some("all") => "all",
            Some(other) => {
                return format!("Unknown report scope '{other}'.\n{}", Self::report_help());
            }
        };

        let mut sections: Vec<String> = Vec::new();

        if mode == "all" {
            let uptime = self.started_at.elapsed().as_secs();
            let hours = uptime / 3600;
            let mins = (uptime % 3600) / 60;
            let secs = uptime % 60;
            let (online, locked, logins, attempts) = {
                let guard = self.inner.lock().await;
                (
                    guard.players.len(),
                    guard.locked,
                    guard.total_logins,
                    guard.total_attempts,
                )
            };
            sections.push(format!(
                "Server: Uptime {hours}h {mins}m {secs}s | Locked: {locked} | CPU pool threads: {}\n\
                 Connections: {online}/{} online ({logins} logged in / {attempts} attempted)",
                self.compute.num_threads(),
                self.max_players
            ));
        }

        if mode == "player" || mode == "all" {
            let (online, locked, logins, attempts) = {
                let guard = self.inner.lock().await;
                (
                    guard.players.len(),
                    guard.locked,
                    guard.total_logins,
                    guard.total_attempts,
                )
            };
            let snap = self.lobby_snapshot().await;
            let mut lines = Vec::new();
            if mode == "player" {
                lines.push(format!(
                    "Online players: {online}/{} | Locked: {locked} | Connections: {logins} logged in / {attempts} attempted",
                    self.max_players
                ));
            }
            lines.push("Players:".to_string());
            let players = snap["players"].as_array().cloned().unwrap_or_default();
            if players.is_empty() {
                lines.push("  (none)".to_string());
            } else {
                for (idx, p) in players.iter().enumerate() {
                    let pname = p["name"].as_str().unwrap_or("?");
                    let status = p["status"].as_str().unwrap_or("?");
                    let room_tag = p["room_id"]
                        .as_u64()
                        .map(|rid| format!(" (Room #{rid})"))
                        .unwrap_or_default();
                    lines.push(format!("  {}. {pname} [{status}]{room_tag}", idx + 1));
                }
            }
            sections.push(lines.join("\n"));
        }

        if mode == "bot" || mode == "all" {
            let bot_snap = self.bot_catalog.list_available().await;
            let mut lines = vec![
                format!("ONNX Models: {}", bot_snap.format_onnx_admin_status()),
                format!("Ollama: {}", bot_snap.format_admin_status()),
            ];
            lines.push("Available Bots:".to_string());
            for b in &bot_snap.bots {
                lines.push(format!("  {:>2}: {:<22} {}", b.id, b.name, b.description));
            }
            sections.push(lines.join("\n"));
        }

        if mode == "room" || mode == "all" {
            let rooms_vec: Vec<Arc<Room>> = self.inner.lock().await.rooms.values().cloned().collect();
            let mut lines = vec!["Rooms:".to_string()];
            for r in rooms_vec {
                let s = r.summary().await;
                let members: Vec<String> = s["players"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .map(|p| {
                                let name = p["name"].as_str().unwrap_or("?");
                                if p["is_bot"].as_bool().unwrap_or(false) {
                                    let model = p["bot_model"].as_str().unwrap_or("bot");
                                    format!("{name}[BOT:{model}]")
                                } else {
                                    name.to_string()
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let mem_str = if members.is_empty() {
                    "(empty)".to_string()
                } else {
                    members.join(", ")
                };
                let rid = s["room_id"].as_u64().unwrap_or(0);
                let game = s["game"].as_str().unwrap_or("?");
                let status = s["status"].as_str().unwrap_or("?");
                let pcnt = s["player_count"].as_u64().unwrap_or(0);
                let maxp = s["max_players"].as_u64().unwrap_or(0);
                let specs: Vec<&str> = s["spectators"]
                    .as_array()
                    .map(|arr| arr.iter().filter_map(|sp| sp["name"].as_str()).collect())
                    .unwrap_or_default();
                let spec_suffix = if specs.is_empty() {
                    String::new()
                } else {
                    format!(" | Spectators: {}", specs.join(", "))
                };
                lines.push(format!(
                    "  Room #{rid} [{game}] - {status} ({pcnt}/{maxp}) | {mem_str}{spec_suffix}"
                ));
            }
            sections.push(lines.join("\n"));
        }

        sections.join("\n")
    }
}

fn parse_optional_seat_param(data: &serde_json::Map<String, Value>) -> Option<(Option<usize>, bool)> {
    match data.get("seat")? {
        Value::Null => None,
        Value::String(s) if s.trim().eq_ignore_ascii_case("auto") => Some((None, true)),
        Value::String(s) => s.trim().parse::<i64>().ok().map(|n| {
            if n > 0 {
                (Some(n as usize), false)
            } else {
                (None, false)
            }
        }),
        Value::Number(n) => n.as_i64().map(|v| {
            if v > 0 {
                (Some(v as usize), false)
            } else {
                (None, false)
            }
        }),
        _ => None,
    }
}
