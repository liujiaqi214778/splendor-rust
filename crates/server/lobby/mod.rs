//! Central Lobby coordinator routing logins, room lifecycles, chat, and admin reports.
//!
//! Strictly game-agnostic: callers inject a populated [`GameRegistry`] at construction time
//! (see `boardgame_server::builtin_game_registry()` for the default server binary wiring).

mod admin;
mod handlers;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use boardgame_engine::GameRegistry;
use boardgame_protocol::{ERR_AUTH, ERR_INVALID_REQ};
use rand::RngCore;
use serde_json::{Value, json};
use tokio::task::JoinHandle;
use tracing::info;

use crate::bot::BotCatalog;
use crate::compute::ComputePool;
use crate::room::{LobbyRoomSummary, Room, RoomResult, RoomSummary};
use crate::session::ClientHandle;

pub(super) type JsonObj = serde_json::Map<String, Value>;

/// Enforced default and maximum page sizes for `lobby.state` and embedded lobby snapshots.
pub const DEFAULT_LOBBY_ROOM_LIMIT: usize = 50;
pub const MAX_LOBBY_ROOM_LIMIT: usize = 100;
pub const DEFAULT_LOBBY_PLAYER_LIMIT: usize = 100;
pub const MAX_LOBBY_PLAYER_LIMIT: usize = 200;

/// Default grace period (seconds) to hold a disconnected player's active match seat.
pub const DEFAULT_RECONNECT_GRACE_SEC: u64 = 60;

#[derive(Clone)]
pub(super) struct PlayerEntry {
    pub(super) name: String,
    pub(super) handle: ClientHandle,
    pub(super) room_id: Option<u32>,
    pub(super) session_token: String,
}

pub(super) struct DisconnectedSession {
    pub(super) room_id: u32,
    pub(super) session_token: String,
    pub(super) grace_task: JoinHandle<()>,
}

pub(super) struct LobbyInner {
    pub(super) players: HashMap<String, PlayerEntry>,
    pub(super) disconnected_sessions: HashMap<String, DisconnectedSession>,
    pub(super) conn_to_name: HashMap<u64, String>,
    pub(super) rooms: BTreeMap<u32, Arc<Room>>,
    pub(super) next_room_id: u32,
    pub(super) locked: bool,
    pub(super) total_attempts: u64,
    pub(super) total_logins: u64,
}

pub struct LobbyManager {
    pub(super) max_players: usize,
    pub(super) max_rooms: usize,
    pub(super) default_game: String,
    pub(super) turn_timeout_override: Option<u64>,
    reconnect_grace_sec: AtomicU64,
    initial_room_ids: HashSet<u32>,
    pub(super) registry: GameRegistry,
    pub(super) compute: ComputePool,
    pub(super) bot_catalog: BotCatalog,
    pub(super) started_at: Instant,
    /// Short-lived synchronous RwLock (never held across `.await`) for concurrent read scaling.
    inner: RwLock<LobbyInner>,
}

impl LobbyManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        registry: GameRegistry,
        max_players: usize,
        max_rooms: usize,
        default_rooms: usize,
        default_game: &str,
        turn_timeout_override: Option<u64>,
        compute: ComputePool,
        bot_catalog: BotCatalog,
    ) -> Arc<Self> {
        Self::new_with_initial_rooms(
            registry,
            max_players,
            max_rooms,
            &[(default_game, default_rooms)],
            default_game,
            turn_timeout_override,
            compute,
            bot_catalog,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_initial_rooms(
        registry: GameRegistry,
        max_players: usize,
        max_rooms: usize,
        initial_rooms: &[(&str, usize)],
        default_game: &str,
        turn_timeout_override: Option<u64>,
        compute: ComputePool,
        bot_catalog: BotCatalog,
    ) -> Arc<Self> {
        let default_factory = registry
            .get(default_game)
            .expect("default game must be registered");
        let mut rooms = BTreeMap::new();
        let mut initial_room_ids = HashSet::new();
        let mut next_rid = 0u32;
        for &(game_name, count) in initial_rooms {
            let factory = registry
                .get(game_name)
                .expect("initial room game must be registered");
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
            reconnect_grace_sec: AtomicU64::new(DEFAULT_RECONNECT_GRACE_SEC),
            initial_room_ids,
            registry,
            compute,
            bot_catalog,
            started_at: Instant::now(),
            inner: RwLock::new(LobbyInner {
                players: HashMap::new(),
                disconnected_sessions: HashMap::new(),
                conn_to_name: HashMap::new(),
                rooms,
                next_room_id: next_rid,
                locked: false,
                total_attempts: 0,
                total_logins: 0,
            }),
        })
    }

    pub(super) fn read_inner(&self) -> RwLockReadGuard<'_, LobbyInner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn write_inner(&self) -> RwLockWriteGuard<'_, LobbyInner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Garbage-collect an empty dynamically-created room (startup rooms remain permanent).
    pub(super) async fn maybe_gc_dynamic_room(&self, room: &Arc<Room>) {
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

    pub fn max_players(&self) -> usize {
        self.max_players
    }

    pub fn reconnect_grace_sec(&self) -> u64 {
        self.reconnect_grace_sec.load(Ordering::Acquire)
    }

    pub fn set_reconnect_grace_sec(&self, secs: u64) {
        self.reconnect_grace_sec.store(secs, Ordering::Release);
    }

    pub fn is_conn_authenticated(&self, conn_id: u64) -> bool {
        self.read_inner().conn_to_name.contains_key(&conn_id)
    }

    pub(super) fn collect_room_summaries(&self) -> Vec<Arc<RoomSummary>> {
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

        let (mut players_meta, rooms) = {
            let g = self.read_inner();
            let players: Vec<(String, Option<u32>)> = g
                .players
                .values()
                .map(|e| (e.name.clone(), e.room_id))
                .collect();
            let rooms: Vec<Arc<Room>> = g.rooms.values().cloned().collect();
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

    /// Handle TCP disconnect for `conn_id`.
    ///
    /// When `immediate` is `false` and the player is actively seated in a `PLAYING` room with a
    /// non-zero reconnect grace window, their seat is preserved until either they reconnect with
    /// their `session_token` or the grace timer expires.
    pub async fn disconnect_with_mode(self: &Arc<Self>, conn_id: u64, immediate: bool) {
        let grace_sec = self.reconnect_grace_sec();
        if !immediate && grace_sec > 0 {
            let candidate = {
                let g = self.read_inner();
                g.conn_to_name.get(&conn_id).and_then(|name| {
                    let entry = g.players.get(name)?;
                    let rid = entry.room_id?;
                    let room = g.rooms.get(&rid)?.clone();
                    Some((name.clone(), rid, room, entry.session_token.clone()))
                })
            };

            if let Some((name, room_id, room, session_token)) = candidate
                && room
                    .mark_human_disconnected_if_conn(&name, conn_id, grace_sec)
                    .await
            {
                let weak: Weak<LobbyManager> = Arc::downgrade(self);
                let mut moved_to_grace = false;
                {
                    let mut g = self.write_inner();
                    if g.conn_to_name
                        .get(&conn_id)
                        .is_some_and(|mapped| mapped == &name)
                    {
                        g.conn_to_name.remove(&conn_id);
                        g.players.remove(&name);
                        let task_name = name.clone();
                        let task_token = session_token.clone();
                        let grace_task = tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_secs(grace_sec)).await;
                            if let Some(lobby) = weak.upgrade() {
                                lobby.expire_disconnected(&task_name, &task_token).await;
                            }
                        });
                        if let Some(prev) = g.disconnected_sessions.insert(
                            name.clone(),
                            DisconnectedSession {
                                room_id,
                                session_token,
                                grace_task,
                            },
                        ) {
                            prev.grace_task.abort();
                        }
                        moved_to_grace = true;
                    }
                }
                if moved_to_grace {
                    info!(
                        "Player '{}' disconnected mid-match (Room #{room_id}); holding seat for {grace_sec}s",
                        name
                    );
                    return;
                }
            }
        }

        self.disconnect_immediate(conn_id).await;
    }

    pub async fn disconnect(self: &Arc<Self>, conn_id: u64) {
        self.disconnect_with_mode(conn_id, false).await;
    }

    pub(super) async fn disconnect_immediate(&self, conn_id: u64) {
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
        if let Some(room) = removed.1
            && room.remove_player(&removed.0, "disconnected from").await
        {
            self.maybe_gc_dynamic_room(&room).await;
        }
        info!("Player '{}' disconnected", removed.0);
    }

    async fn expire_disconnected(&self, name: &str, expected_token: &str) {
        let expired_room = {
            let mut g = self.write_inner();
            let matches = g
                .disconnected_sessions
                .get(name)
                .is_some_and(|s| constant_time_eq(s.session_token.as_bytes(), expected_token.as_bytes()));
            if !matches {
                return;
            }
            let session = g.disconnected_sessions.remove(name).unwrap();
            g.rooms.get(&session.room_id).cloned()
        };
        if let Some(room) = expired_room
            && room.remove_player(name, "timed out after disconnecting from").await
        {
            self.maybe_gc_dynamic_room(&room).await;
        }
        info!("Player '{name}' reconnect grace period expired; removed from match");
    }
}

pub(super) fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

pub(super) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
