//! Central Lobby coordinator routing logins, room lifecycles, chat, and admin reports.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use boardgame_engine::GameRegistry;
use boardgame_holdem::HoldemFactory;
use boardgame_splendor::SplendorFactory;
use boardgame_protocol::{
    ERR_AUTH, ERR_FULL, ERR_INVALID_REQ, ERR_LOCKED, ERR_NOT_FOUND, ERR_ROOM_STATE, ERR_VERSION,
    PROTOCOL_VERSION,
};
use serde_json::{Value, json};
use tracing::info;

use crate::bot::BotCatalog;
use crate::compute::ComputePool;
use crate::room::{LobbyRoomSummary, Room, RoomResult, RoomSummary};
use crate::session::ClientHandle;

type JsonObj = serde_json::Map<String, Value>;

/// Enforced default and maximum page sizes for `lobby.state` and embedded lobby snapshots.
pub const DEFAULT_LOBBY_ROOM_LIMIT: usize = 50;
pub const MAX_LOBBY_ROOM_LIMIT: usize = 100;
pub const DEFAULT_LOBBY_PLAYER_LIMIT: usize = 100;
pub const MAX_LOBBY_PLAYER_LIMIT: usize = 200;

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
    default_game: String,
    turn_timeout_override: Option<u64>,
    initial_room_ids: HashSet<u32>,
    registry: GameRegistry,
    compute: ComputePool,
    bot_catalog: BotCatalog,
    started_at: Instant,
    /// Short-lived synchronous RwLock (never held across `.await`) for concurrent read scaling.
    inner: RwLock<LobbyInner>,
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
        Self::new_with_initial_rooms(
            max_players,
            max_rooms,
            &[(default_game, default_rooms)],
            default_game,
            turn_timeout_override,
            compute,
            bot_catalog,
        )
    }

    pub fn new_with_initial_rooms(
        max_players: usize,
        max_rooms: usize,
        initial_rooms: &[(&str, usize)],
        default_game: &str,
        turn_timeout_override: Option<u64>,
        compute: ComputePool,
        bot_catalog: BotCatalog,
    ) -> Arc<Self> {
        let mut registry = GameRegistry::new();
        registry.register(Arc::new(SplendorFactory));
        registry.register(Arc::new(HoldemFactory));
        registry.register_alias("holdem", "TexasHoldem");
        registry.register_alias("poker", "TexasHoldem");
        let default_factory = registry.get(default_game).expect("default game must be registered");
        let mut rooms = BTreeMap::new();
        let mut initial_room_ids = HashSet::new();
        let mut next_rid = 0u32;
        for &(game_name, count) in initial_rooms {
            let factory = registry.get(game_name).expect("initial room game must be registered");
            for _ in 0..count {
                rooms.insert(
                    next_rid,
                    Room::new(next_rid, factory.clone(), compute.clone(), turn_timeout_override),
                );
                initial_room_ids.insert(next_rid);
                next_rid += 1;
            }
        }

        let bot_catalog = bot_catalog
            .with_compute_pool(compute.clone())
            .with_registry(registry.clone());

        Arc::new(Self {
            max_players,
            max_rooms,
            default_game: default_factory.name().to_string(),
            turn_timeout_override,
            initial_room_ids,
            registry,
            compute,
            bot_catalog,
            started_at: Instant::now(),
            inner: RwLock::new(LobbyInner {
                players: HashMap::new(),
                conn_to_name: HashMap::new(),
                rooms,
                next_room_id: next_rid,
                locked: false,
                total_attempts: 0,
                total_logins: 0,
            }),
        })
    }

    fn read_inner(&self) -> RwLockReadGuard<'_, LobbyInner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write_inner(&self) -> RwLockWriteGuard<'_, LobbyInner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Garbage-collect an empty dynamically-created room (startup rooms remain permanent).
    async fn maybe_gc_dynamic_room(&self, room: &Arc<Room>) {
        if self.initial_room_ids.contains(&room.room_id) {
            return;
        }
        if room.retire_if_empty().await {
            let mut g = self.write_inner();
            if g.rooms
                .get(&room.room_id)
                .is_some_and(|existing| Arc::ptr_eq(existing, room))
            {
                g.rooms.remove(&room.room_id);
                info!("Garbage-collected empty dynamic Room #{}", room.room_id);
            }
        }
    }

    pub fn compute_pool(&self) -> &ComputePool {
        &self.compute
    }

    pub fn bot_catalog(&self) -> &BotCatalog {
        &self.bot_catalog
    }

    pub fn ollama_url(&self) -> &str {
        self.bot_catalog.ollama_url()
    }

    fn collect_room_summaries(&self) -> Vec<Arc<RoomSummary>> {
        let rooms: Vec<Arc<Room>> = self.read_inner().rooms.values().cloned().collect();
        rooms.into_iter().map(|r| r.summary_cached()).collect()
    }

    pub async fn lobby_snapshot(&self) -> Value {
        self.lobby_snapshot_page(
            0,
            DEFAULT_LOBBY_ROOM_LIMIT,
            0,
            DEFAULT_LOBBY_PLAYER_LIMIT,
            None,
        )
    }

    /// Build a lean, strictly paginated lobby snapshot from cached `Arc<RoomSummary>` values
    /// without acquiring any Room's gameplay Mutex.
    pub fn lobby_snapshot_page(
        &self,
        room_offset: usize,
        room_limit: usize,
        player_offset: usize,
        player_limit: usize,
        game_filter: Option<&str>,
    ) -> Value {
        let clamped_room_limit = room_limit.clamp(1, MAX_LOBBY_ROOM_LIMIT);
        let clamped_player_limit = player_limit.clamp(1, MAX_LOBBY_PLAYER_LIMIT);

        let (mut players_meta, rooms): (Vec<(String, Option<u32>)>, Vec<Arc<Room>>) = {
            let g = self.read_inner();
            let players = g
                .players
                .values()
                .map(|e| (e.name.clone(), e.room_id))
                .collect();
            let rooms = g.rooms.values().cloned().collect();
            (players, rooms)
        };
        players_meta.sort_by(|a, b| a.0.cmp(&b.0));

        let all_summaries: Vec<Arc<RoomSummary>> =
            rooms.into_iter().map(|r| r.summary_cached()).collect();

        let mut seat_states: HashMap<&str, (bool, bool, bool)> = HashMap::new();
        for s in &all_summaries {
            for p in &s.players {
                seat_states.insert(&p.name, (true, p.ready, p.status == "PLAYING"));
            }
            for sp in &s.spectators {
                seat_states.entry(&sp.name).or_insert((false, false, false));
            }
        }

        let filtered_rooms: Vec<&Arc<RoomSummary>> = all_summaries
            .iter()
            .filter(|s| game_filter.is_none_or(|f| s.game.eq_ignore_ascii_case(f)))
            .collect();
        let total_rooms = filtered_rooms.len();
        let rooms_page: Vec<LobbyRoomSummary> = filtered_rooms
            .into_iter()
            .skip(room_offset)
            .take(clamped_room_limit)
            .map(|s| s.to_lobby_summary())
            .collect();
        let has_more_rooms = room_offset.saturating_add(rooms_page.len()) < total_rooms;

        let total_players = players_meta.len();
        let players_page: Vec<Value> = players_meta
            .iter()
            .skip(player_offset)
            .take(clamped_player_limit)
            .map(|(name, room_id)| {
                let (seated, ready, playing) = seat_states
                    .get(name.as_str())
                    .copied()
                    .unwrap_or((false, false, false));
                let status = if playing {
                    "PLAYING"
                } else if room_id.is_some() {
                    if !seated {
                        "SPECTATING"
                    } else if ready {
                        "READY"
                    } else {
                        "IN_ROOM"
                    }
                } else {
                    "LOBBY"
                };
                json!({ "name": name, "status": status, "room_id": room_id, "ready": ready })
            })
            .collect();
        let has_more_players = player_offset.saturating_add(players_page.len()) < total_players;

        json!({
            "players": players_page,
            "rooms": rooms_page,
            "games": self.registry.list_specs(),
            "total_rooms": total_rooms,
            "total_players": total_players,
            "offset": room_offset,
            "limit": clamped_room_limit,
            "has_more_rooms": has_more_rooms,
            "has_more_players": has_more_players,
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

        let result = if action == "auth.login" {
            self.handle_login(handle, obj).await
        } else {
            let name = self.read_inner().conn_to_name.get(&handle.conn_id).cloned();
            match name {
                Some(name) => self.dispatch_authenticated(&name, handle, action, obj).await,
                None => Err((ERR_AUTH, "Authenticate with 'auth.login' first".to_string())),
            }
        };

        match result {
            Ok((reply, post_event)) => {
                handle.reply(req_id, reply);
                if let Some((evt, payload)) = post_event {
                    let _ = handle.push(evt, payload);
                }
            }
            Err((code, msg)) => {
                handle.reply_error(req_id, code, msg);
            }
        }
    }

    async fn dispatch_authenticated(
        &self,
        name: &str,
        handle: &ClientHandle,
        action: &str,
        obj: &JsonObj,
    ) -> RoomResult<(Value, Option<(&'static str, Value)>)> {
        let reply = match action {
            "ping" => {
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                json!({ "ts": ts })
            }
            "lobby.state" => {
                let room_offset = obj
                    .get("offset")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or(0);
                let room_limit = obj
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or(DEFAULT_LOBBY_ROOM_LIMIT);
                let player_offset = obj
                    .get("player_offset")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or(0);
                let player_limit = obj
                    .get("player_limit")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or(DEFAULT_LOBBY_PLAYER_LIMIT);
                let game_filter = obj
                    .get("game")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                self.lobby_snapshot_page(
                    room_offset,
                    room_limit,
                    player_offset,
                    player_limit,
                    game_filter,
                )
            }
            "room.create" => self.handle_room_create(name, handle, obj).await?,
            "room.join" => return self.handle_room_join(name, handle, obj).await,
            "room.seat" => self.handle_room_seat(name, obj).await?,
            "room.leave" => self.handle_room_leave(name).await?,
            "room.info" => self.handle_room_info(name, obj).await?,
            "room.config" => self.handle_room_config(name, handle, obj).await?,
            "room.ready" => self.handle_room_ready(name).await?,
            "bot.list" => self.handle_bot_list(name, obj).await,
            "room.bot_add" => self.handle_room_bot_add(name, handle, obj).await?,
            "room.bot_remove" => self.handle_room_bot_remove(name, handle, obj).await?,
            "game.action" => self.handle_game_action(name, obj).await?,
            "game.delegate" => self.handle_game_delegate(name, obj).await?,
            "chat.send" => self.handle_chat(name, handle, obj).await?,
            _ => return Err((ERR_INVALID_REQ, format!("Unknown action '{action}'"))),
        };
        Ok((reply, None))
    }

    pub async fn disconnect(&self, conn_id: u64) {
        let removed = {
            let mut g = self.write_inner();
            let Some(name) = g.conn_to_name.remove(&conn_id) else {
                return;
            };
            let room = g
                .players
                .remove(&name)
                .and_then(|p| p.room_id)
                .and_then(|rid| g.rooms.get(&rid).cloned());
            (name, room)
        };
        if let Some(room) = removed.1 {
            if room.remove_player(&removed.0, "disconnected from").await {
                self.maybe_gc_dynamic_room(&room).await;
            }
        }
        info!("Player '{}' disconnected", removed.0);
    }

    // ------------------------------------------------------------------
    // Request Handlers
    // ------------------------------------------------------------------

    async fn handle_login(
        &self,
        handle: &ClientHandle,
        data: &JsonObj,
    ) -> RoomResult<(Value, Option<(&'static str, Value)>)> {
        let name = {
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
            if g.locked {
                return Err((ERR_LOCKED, "Server is currently locked".to_string()));
            }
            if g.players.len() >= self.max_players {
                return Err((ERR_FULL, format!("Server is full (max {} players)", self.max_players)));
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
            if g.players.contains_key(&name) {
                return Err((ERR_AUTH, format!("Username '{name}' is already online")));
            }
            g.players.insert(
                name.clone(),
                PlayerEntry {
                    name: name.clone(),
                    handle: handle.clone(),
                    room_id: None,
                },
            );
            g.conn_to_name.insert(handle.conn_id, name.clone());
            g.total_logins += 1;
            name
        };

        info!("Player '{name}' logged in from {}", handle.peer);
        let snap = self.lobby_snapshot().await;
        Ok((json!({ "name": name, "lobby": snap }), None))
    }

    async fn handle_room_create(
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

        if let Some(old) = prev_room {
            if old.remove_player(name, "left").await {
                self.maybe_gc_dynamic_room(&old).await;
            }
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

    async fn handle_room_join(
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
        if let Some(prev) = prev_room {
            if prev.remove_player(name, "left").await {
                self.maybe_gc_dynamic_room(&prev).await;
            }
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

    async fn handle_room_seat(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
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

    async fn handle_room_leave(&self, name: &str) -> RoomResult<Value> {
        let prev = {
            let mut g = self.write_inner();
            let rid = g.players.get_mut(name).and_then(|p| p.room_id.take());
            rid.map(|id| (id, g.rooms.get(&id).cloned()))
        };
        let Some((prev_id, room_opt)) = prev else {
            return Err((ERR_ROOM_STATE, "You are not in any room".to_string()));
        };
        if let Some(room) = room_opt {
            if room.remove_player(name, "left").await {
                self.maybe_gc_dynamic_room(&room).await;
            }
        }
        Ok(json!({ "left_room_id": prev_id, "lobby": self.lobby_snapshot().await }))
    }

    async fn handle_room_info(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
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

    async fn handle_room_config(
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

    async fn handle_room_ready(&self, name: &str) -> RoomResult<Value> {
        let room = self.require_room(name, "Join a room before toggling ready").await?;
        let (ready, summary) = room.toggle_ready(name).await?;
        Ok(json!({ "ready": ready, "room": summary }))
    }

    async fn handle_bot_list(&self, name: &str, data: &JsonObj) -> Value {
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
            .list_available_for_game(filter)
            .await
            .to_client_json()
    }

    async fn handle_room_bot_add(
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

    async fn handle_room_bot_remove(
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

    async fn handle_game_action(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
        let room = self.require_room(name, "You are not in an active game").await?;
        let action = data
            .get("action")
            .filter(|v| v.is_object())
            .cloned()
            .ok_or_else(|| (ERR_INVALID_REQ, "'action' payload must be an object".to_string()))?;
        let events = room.apply_player_action(name, action).await?;
        Ok(json!({ "events": events }))
    }

    async fn handle_game_delegate(&self, name: &str, data: &JsonObj) -> RoomResult<Value> {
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

    async fn handle_chat(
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

    // ------------------------------------------------------------------
    // Admin Commands & Reporting
    // ------------------------------------------------------------------

    pub async fn set_locked(&self, locked: bool) {
        self.write_inner().locked = locked;
    }

    pub async fn kick_player(&self, name: &str, reason: &str) -> bool {
        let target = self.read_inner().players.get(name).map(|p| p.handle.clone());
        if let Some(h) = target {
            h.kick(reason);
            self.disconnect(h.conn_id).await;
            true
        } else {
            false
        }
    }

    pub async fn kick_all(&self, reason: &str) {
        let handles: Vec<ClientHandle> = self
            .read_inner()
            .players
            .values()
            .map(|p| p.handle.clone())
            .collect();
        for h in handles {
            h.kick(reason);
            self.disconnect(h.conn_id).await;
        }
    }

    pub async fn shutdown(&self) {
        self.set_locked(true).await;
        let rooms: Vec<Arc<Room>> = self.read_inner().rooms.values().cloned().collect();
        for r in rooms {
            r.shutdown().await;
        }
        self.kick_all("Server is shutting down").await;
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
            Some(other) => return format!("Unknown report scope '{other}'.\n{}", Self::report_help()),
        };

        let mut sections = Vec::new();
        let (online, locked, logins, attempts) = {
            let g = self.read_inner();
            (g.players.len(), g.locked, g.total_logins, g.total_attempts)
        };

        if mode == "all" {
            let up = self.started_at.elapsed().as_secs();
            sections.push(format!(
                "Server: Uptime {}h {}m {}s | Locked: {locked} | CPU pool: {}/{} active ({} queued)\n\
                 Connections: {online}/{} online ({logins} logged in / {attempts} attempted)",
                up / 3600,
                (up % 3600) / 60,
                up % 60,
                self.compute.active_jobs(),
                self.compute.num_threads(),
                self.compute.queued_jobs(),
                self.max_players
            ));
        }

        if mode == "player" || mode == "all" {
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
                for (i, p) in players.iter().enumerate() {
                    let tag = p["room_id"].as_u64().map(|r| format!(" (Room #{r})")).unwrap_or_default();
                    lines.push(format!(
                        "  {}. {} [{}]{tag}",
                        i + 1,
                        p["name"].as_str().unwrap_or("?"),
                        p["status"].as_str().unwrap_or("?")
                    ));
                }
            }
            sections.push(lines.join("\n"));
        }

        if mode == "bot" || mode == "all" {
            let bot_snap = self.bot_catalog.list_available_fresh().await;
            let mut lines = vec![
                format!("ONNX Models: {}", bot_snap.format_onnx_admin_status()),
                format!("Ollama: {}", bot_snap.format_admin_status()),
                "Available Bots:".to_string(),
            ];
            for b in &bot_snap.bots {
                lines.push(format!("  {:>2}: {:<22} {}", b.id, b.name, b.description));
            }
            sections.push(lines.join("\n"));
        }

        if mode == "room" || mode == "all" {
            let summaries = self.collect_room_summaries();
            let mut lines = vec!["Rooms:".to_string()];
            for s in summaries {
                let members: Vec<String> = s
                    .players
                    .iter()
                    .map(|p| {
                        if p.is_bot {
                            format!("{}[BOT:{}]", p.name, p.bot_model.as_deref().unwrap_or("bot"))
                        } else {
                            p.name.clone()
                        }
                    })
                    .collect();
                let mem_str = if members.is_empty() { "(empty)".to_string() } else { members.join(", ") };
                let spec_str = if s.spectators.is_empty() {
                    String::new()
                } else {
                    let names: Vec<&str> = s.spectators.iter().map(|sp| sp.name.as_str()).collect();
                    format!(" | Spectators: {}", names.join(", "))
                };
                lines.push(format!(
                    "  Room #{} [{}] - {} ({}/{}) | {mem_str}{spec_str}",
                    s.room_id, s.game, s.status, s.player_count, s.max_players
                ));
            }
            sections.push(lines.join("\n"));
        }

        sections.join("\n")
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
