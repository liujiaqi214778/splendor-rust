//! Client RPC request handlers for `LobbyManager` (auth, room lifecycle, bots, actions, chat).

use std::sync::Arc;

use boardgame_protocol::{
    ERR_AUTH, ERR_FULL, ERR_INVALID_REQ, ERR_LOCKED, ERR_NOT_FOUND, ERR_ROOM_STATE, ERR_VERSION,
    PROTOCOL_VERSION,
};
use serde_json::{Value, json};
use tracing::info;

use crate::room::{Room, RoomResult};
use crate::session::ClientHandle;

use super::{JsonObj, LobbyManager, PlayerEntry, constant_time_eq, generate_session_token};

impl LobbyManager {
    pub(super) async fn handle_login(
        &self,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<(Value, Option<(&'static str, Value)>)> {
        enum LoginOutcome {
            Fresh {
                name: String,
                token: String,
            },
            ResumeDisconnected {
                name: String,
                token: String,
                room: Option<Arc<Room>>,
            },
            TakeoverOnline {
                name: String,
                token: String,
                old_handle: ClientHandle,
                room: Option<Arc<Room>>,
            },
        }

        let provided_token = data
            .get("session_token")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let outcome = {
            let mut g = self.write_inner();
            g.total_attempts += 1;
            if g.conn_to_name.contains_key(&handle.conn_id) {
                return Err((ERR_AUTH, "Already logged in".to_string()));
            }
            let version = data.get("version").and_then(|v| v.as_str()).unwrap_or("");
            if version != PROTOCOL_VERSION {
                return Err((
                    ERR_VERSION,
                    format!("Protocol mismatch: client={version}, server={PROTOCOL_VERSION}"),
                ));
            }
            let name = data
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if name.is_empty() || name.chars().count() > 15 || name.chars().any(char::is_whitespace) {
                return Err((ERR_AUTH, "Username must be 1-15 non-whitespace characters".to_string()));
            }

            // 1. Reconnecting to a disconnected match seat within the grace window
            if let Some(disc) = g.disconnected_sessions.get(&name) {
                let valid = provided_token.is_some_and(|tok| {
                    constant_time_eq(tok.as_bytes(), disc.session_token.as_bytes())
                });
                if !valid {
                    return Err((
                        ERR_AUTH,
                        format!(
                            "Player '{name}' is disconnected awaiting reconnection; valid session_token required"
                        ),
                    ));
                }
                let disc = g.disconnected_sessions.remove(&name).unwrap();
                disc.grace_task.abort();
                let room = g.rooms.get(&disc.room_id).cloned();
                let token = disc.session_token;
                g.players.insert(
                    name.clone(),
                    PlayerEntry {
                        name: name.clone(),
                        handle: handle.clone(),
                        room_id: room.as_ref().map(|r| r.room_id),
                        session_token: token.clone(),
                    },
                );
                g.conn_to_name.insert(handle.conn_id, name.clone());
                g.total_logins += 1;
                LoginOutcome::ResumeDisconnected { name, token, room }
            } else if let Some(existing) = g.players.get(&name) {
                // 2. Seamless session takeover if the caller proves ownership with session_token
                let valid = provided_token.is_some_and(|tok| {
                    constant_time_eq(tok.as_bytes(), existing.session_token.as_bytes())
                });
                if !valid {
                    return Err((ERR_AUTH, format!("Username '{name}' is already online")));
                }
                let old_handle = existing.handle.clone();
                let room_id = existing.room_id;
                let token = existing.session_token.clone();
                let room = room_id.and_then(|rid| g.rooms.get(&rid).cloned());
                g.conn_to_name.remove(&old_handle.conn_id);
                if let Some(entry) = g.players.get_mut(&name) {
                    entry.handle = handle.clone();
                }
                g.conn_to_name.insert(handle.conn_id, name.clone());
                g.total_logins += 1;
                LoginOutcome::TakeoverOnline {
                    name,
                    token,
                    old_handle,
                    room,
                }
            } else {
                // 3. Brand-new session login
                if g.locked {
                    return Err((ERR_LOCKED, "Server is currently locked".to_string()));
                }
                if g.players.len() + g.disconnected_sessions.len() >= self.max_players {
                    return Err((ERR_FULL, format!("Server is full (max {} players)", self.max_players)));
                }
                let token = generate_session_token();
                g.players.insert(
                    name.clone(),
                    PlayerEntry {
                        name: name.clone(),
                        handle: handle.clone(),
                        room_id: None,
                        session_token: token.clone(),
                    },
                );
                g.conn_to_name.insert(handle.conn_id, name.clone());
                g.total_logins += 1;
                LoginOutcome::Fresh { name, token }
            }
        };

        match outcome {
            LoginOutcome::Fresh { name, token } => {
                info!("Player '{name}' logged in from {}", handle.peer);
                let snap = self.lobby_snapshot().await;
                Ok((
                    json!({
                        "name": name,
                        "session_token": token,
                        "resumed": false,
                        "lobby": snap,
                    }),
                    None,
                ))
            }
            LoginOutcome::ResumeDisconnected { name, token, room } => {
                info!("Player '{name}' reconnected from {}", handle.peer);
                let reattached = match room {
                    Some(r) => r.reattach_human(&name, handle.clone()).await,
                    None => None,
                };
                if reattached.is_none()
                    && let Some(p) = self.write_inner().players.get_mut(&name)
                {
                    p.room_id = None;
                }
                let snap = self.lobby_snapshot().await;
                match reattached {
                    Some((room_summary, live_state)) => {
                        let post = live_state.map(|s| ("game.state", s));
                        Ok((
                            json!({
                                "name": name,
                                "session_token": token,
                                "resumed": true,
                                "lobby": snap,
                                "room": room_summary,
                            }),
                            post,
                        ))
                    }
                    None => Ok((
                        json!({
                            "name": name,
                            "session_token": token,
                            "resumed": false,
                            "lobby": snap,
                        }),
                        None,
                    )),
                }
            }
            LoginOutcome::TakeoverOnline {
                name,
                token,
                old_handle,
                room,
            } => {
                old_handle.kick("Session resumed from another connection");
                info!("Player '{name}' resumed active session from {}", handle.peer);
                let reattached = match room {
                    Some(r) => r.reattach_human(&name, handle.clone()).await,
                    None => None,
                };
                let snap = self.lobby_snapshot().await;
                let mut payload = json!({
                    "name": name,
                    "session_token": token,
                    "resumed": true,
                    "lobby": snap,
                });
                let post = if let Some((room_summary, live_state)) = reattached {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("room".to_string(), room_summary);
                    }
                    live_state.map(|s| ("game.state", s))
                } else {
                    None
                };
                Ok((payload, post))
            }
        }
    }

    pub(super) async fn handle_room_create(
        &self,
        name: &str,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<Value> {
        let game_name = data
            .get("game")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_game);
        let factory = self.registry.get(game_name).map_err(|msg| (ERR_NOT_FOUND, msg))?;

        let prev_room = self.current_room_of(name).await;
        if let Some(r) = &prev_room
            && r.is_user_actively_playing(name).await
        {
            return Err((ERR_ROOM_STATE, "Leave your active game first".to_string()));
        }

        let new_room = {
            let mut g = self.write_inner();
            if g.rooms.len() >= self.max_rooms {
                return Err((ERR_FULL, format!("Max rooms ({}) reached", self.max_rooms)));
            }
            let rid = g.next_room_id;
            g.next_room_id += 1;
            let room = Room::new(rid, factory, self.compute.clone(), self.turn_timeout_override);
            g.rooms.insert(rid, room.clone());
            room
        };

        if let Some(old) = prev_room
            && old.remove_player(name, "left").await
        {
            self.maybe_gc_dynamic_room(&old).await;
        }
        let (mut summary, _) = new_room.add_spectator(name.to_string(), handle.clone()).await?;
        if let Some((seat_opt, auto_sit)) = parse_optional_seat(data)
            && let Ok((_, updated)) = new_room.select_seat(name, seat_opt, auto_sit).await
        {
            summary = updated;
        }
        if let Some(p) = self.write_inner().players.get_mut(name) {
            p.room_id = Some(new_room.room_id);
        }
        Ok(json!({ "room": summary }))
    }

    pub(super) async fn handle_room_join(
        &self,
        name: &str,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<(Value, Option<(&'static str, Value)>)> {
        let room_id = data
            .get("room_id")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32)
            .ok_or_else(|| (ERR_INVALID_REQ, "'room_id' must be a non-negative integer".to_string()))?;

        let (prev_room, target) = {
            let g = self.read_inner();
            let prev = g
                .players
                .get(name)
                .and_then(|p| p.room_id)
                .and_then(|rid| g.rooms.get(&rid).cloned());
            let target = g.rooms.get(&room_id).cloned();
            (prev, target)
        };
        let target = target.ok_or_else(|| (ERR_NOT_FOUND, format!("Room #{room_id} does not exist")))?;

        if let Some(prev) = &prev_room {
            if prev.room_id == room_id {
                let mut summary = target.summary().await;
                if let Some((seat_opt, auto_sit)) = parse_optional_seat(data) {
                    summary = target.select_seat(name, seat_opt, auto_sit).await?.1;
                }
                return Ok((json!({ "room": summary }), None));
            }
            if prev.is_user_actively_playing(name).await {
                return Err((ERR_ROOM_STATE, "Cannot switch rooms during a game".to_string()));
            }
        }

        let (mut summary, live_state) = target.add_spectator(name.to_string(), handle.clone()).await?;
        if let Some(prev) = prev_room
            && prev.remove_player(name, "left").await
        {
            self.maybe_gc_dynamic_room(&prev).await;
        }
        if let Some(p) = self.write_inner().players.get_mut(name) {
            p.room_id = Some(room_id);
        }
        if let Some((seat_opt, auto_sit)) = parse_optional_seat(data)
            && let Ok((_, updated)) = target.select_seat(name, seat_opt, auto_sit).await
        {
            summary = updated;
        }
        let post = live_state.map(|s| ("game.state", s));
        Ok((json!({ "room": summary }), post))
    }

    pub(super) async fn handle_room_seat(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
        let room = self.require_room(name, "Join a room before selecting a seat").await?;
        let (seat_opt, auto_sit) = match data.get("seat") {
            None | Some(Value::Null) => (None, false),
            Some(v) => parse_seat_value(v).ok_or_else(|| {
                (ERR_INVALID_REQ, "'seat' must be an integer, 'auto', or null".to_string())
            })?,
        };
        let (assigned, summary) = room.select_seat(name, seat_opt, auto_sit).await?;
        Ok(json!({ "seat": assigned, "room": summary }))
    }

    pub(super) async fn handle_room_leave(&self, name: &str) -> RoomResult<Value> {
        let prev = {
            let mut g = self.write_inner();
            let rid = g.players.get_mut(name).and_then(|p| p.room_id.take());
            rid.map(|id| (id, g.rooms.get(&id).cloned()))
        };
        let Some((prev_id, room_opt)) = prev else {
            return Err((ERR_ROOM_STATE, "You are not in any room".to_string()));
        };
        if let Some(room) = room_opt
            && room.remove_player(name, "left").await
        {
            self.maybe_gc_dynamic_room(&room).await;
        }
        Ok(json!({ "left_room_id": prev_id, "lobby": self.lobby_snapshot().await }))
    }

    pub(super) async fn handle_room_info(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
        let target_id = match data.get("room_id") {
            Some(v) if !v.is_null() => Some(
                v.as_u64()
                    .map(|n| n as u32)
                    .ok_or_else(|| (ERR_INVALID_REQ, "'room_id' must be an integer".to_string()))?,
            ),
            _ => self.read_inner().players.get(name).and_then(|p| p.room_id),
        };
        let rid = target_id
            .ok_or_else(|| (ERR_ROOM_STATE, "Specify a room_id or join a room first".to_string()))?;
        let room = self
            .read_inner()
            .rooms
            .get(&rid)
            .cloned()
            .ok_or_else(|| (ERR_NOT_FOUND, format!("Room #{rid} does not exist")))?;
        Ok(json!({ "room": room.summary().await }))
    }

    pub(super) async fn handle_room_config(
        &self,
        name: &str,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<Value> {
        let room = self.require_room(name, "Join a room before changing settings").await?;
        let settings = data
            .get("settings")
            .and_then(|v| v.as_object())
            .ok_or_else(|| (ERR_INVALID_REQ, "'settings' must be a non-empty object".to_string()))?;
        let (applied, summary) = room.update_config(name, handle.conn_id, settings).await?;
        Ok(json!({ "applied": applied, "room": summary }))
    }

    pub(super) async fn handle_room_ready(&self, name: &str) -> RoomResult<Value> {
        let room = self.require_room(name, "Join a room before toggling ready").await?;
        let (ready, summary) = room.toggle_ready(name).await?;
        Ok(json!({ "ready": ready, "room": summary }))
    }

    pub(super) async fn handle_bot_list(&self, name: &str, data: &JsonObj) -> Value {
        let explicit_game = data
            .get("game")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let room_game = if explicit_game.is_none() {
            self.current_room_of(name).await.map(|r| r.game_name())
        } else {
            None
        };
        let filter = explicit_game.or(room_game);
        self.bot_catalog
            .snapshot_for_game(filter)
            .to_client_json()
    }

    pub(super) async fn handle_room_bot_add(
        &self,
        name: &str,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<Value> {
        let room = self.require_room(name, "Join a room before adding a bot").await?;
        let target = extract_target_string(
            data,
            "Specify 'target' (bot id or name; run `bot list` first)",
        )?;
        let (entry, agent) = self
            .bot_catalog
            .create_bot_for_game(&target, Some(room.game_name()))
            .await
            .map_err(|msg| (ERR_NOT_FOUND, msg))?;
        let model = entry.name.clone();
        let (bot_name, summary) = room.add_bot(name, handle.conn_id, entry, agent).await?;
        Ok(json!({ "bot_name": bot_name, "model": model, "room": summary }))
    }

    pub(super) async fn handle_room_bot_remove(
        &self,
        name: &str,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<Value> {
        let room = self.require_room(name, "Join a room before removing a bot").await?;
        let target = data.get("name").and_then(|v| v.as_str());
        let (removed, summary) = room.remove_bot(name, handle.conn_id, target).await?;
        Ok(json!({ "removed": removed, "room": summary }))
    }

    pub(super) async fn handle_game_action(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
        let room = self.require_room(name, "You are not in an active game").await?;
        let action = data
            .get("action")
            .filter(|v| v.is_object())
            .cloned()
            .ok_or_else(|| (ERR_INVALID_REQ, "'action' payload must be an object".to_string()))?;
        let events = room.apply_player_action(name, action).await?;
        Ok(json!({ "events": events }))
    }

    pub(super) async fn handle_game_delegate(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
        let room = self.require_room(name, "You are not in an active game").await?;
        let disable = data.get("off").and_then(|v| v.as_bool()).unwrap_or(false)
            || matches!(data.get("target"), Some(Value::Null));

        let resolved = if disable {
            None
        } else {
            let target = extract_target_string(
                data,
                "Specify 'target' (bot id or name) or 'off': true",
            )?;
            if matches!(target.to_lowercase().as_str(), "off" | "none" | "stop") {
                None
            } else {
                let (entry, agent) = self
                    .bot_catalog
                    .create_bot_for_game(&target, Some(room.game_name()))
                    .await
                    .map_err(|msg| (ERR_NOT_FOUND, msg))?;
                Some((entry.name, agent))
            }
        };
        let (model, summary) = room.set_delegate(name, resolved).await?;
        Ok(json!({ "delegated": model.is_some(), "model": model, "room": summary }))
    }

    pub(super) async fn handle_chat(
        &self,
        name: &str,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<Value> {
        let text = data.get("message").and_then(|v| v.as_str()).unwrap_or("").trim();
        if text.is_empty() {
            return Err((ERR_INVALID_REQ, "Chat message cannot be empty".to_string()));
        }

        if let Some(target) = data.get("to").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
            let rec = self
                .read_inner()
                .players
                .get(target)
                .map(|p| p.handle.clone())
                .ok_or_else(|| (ERR_NOT_FOUND, format!("Player '{target}' is offline")))?;
            let payload = json!({ "scope": "whisper", "from": name, "to": target, "message": text });
            let _ = rec.push("chat.message", payload.clone());
            if rec.conn_id != handle.conn_id {
                let _ = handle.push("chat.message", payload);
            }
            return Ok(json!({ "delivered": true }));
        }

        if let Some(room) = self.current_room_of(name).await {
            room.broadcast_chat(name, text).await;
        } else {
            let peers: Vec<ClientHandle> = self
                .read_inner()
                .players
                .values()
                .filter(|p| p.room_id.is_none())
                .map(|p| p.handle.clone())
                .collect();
            let payload = json!({ "scope": "lobby", "from": name, "message": text });
            for peer in peers {
                let _ = peer.push("chat.message", payload.clone());
            }
        }
        Ok(json!({ "delivered": true }))
    }

    async fn current_room_of(&self, name: &str) -> Option<Arc<Room>> {
        let g = self.read_inner();
        let rid = g.players.get(name)?.room_id?;
        g.rooms.get(&rid).cloned()
    }

    async fn require_room(&self, name: &str, err_msg: &str) -> RoomResult<Arc<Room>> {
        self.current_room_of(name)
            .await
            .ok_or_else(|| (ERR_ROOM_STATE, err_msg.to_string()))
    }
}

fn extract_target_string(data: &JsonObj, err: &str) -> RoomResult<String> {
    match data.get("target") {
        Some(Value::String(s)) => Ok(s.trim().to_string()),
        Some(Value::Number(n)) => Ok(n.to_string()),
        _ => Err((ERR_INVALID_REQ, err.to_string())),
    }
}

fn parse_seat_value(val: &Value) -> Option<(Option<usize>, bool)> {
    match val {
        Value::String(s) if s.trim().eq_ignore_ascii_case("auto") => Some((None, true)),
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .ok()
            .map(|n| (if n > 0 { Some(n as usize) } else { None }, false)),
        Value::Number(n) => n
            .as_i64()
            .map(|v| (if v > 0 { Some(v as usize) } else { None }, false)),
        _ => None,
    }
}

fn parse_optional_seat(data: &JsonObj) -> Option<(Option<usize>, bool)> {
    let val = data.get("seat")?;
    if val.is_null() { None } else { parse_seat_value(val) }
}
