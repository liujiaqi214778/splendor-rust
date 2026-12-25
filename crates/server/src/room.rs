//! Per-room isolated async state machine with its own Tokio Mutex and turn timer.
//!
//! Locking a Room never blocks the Lobby or any other Room — even when a heavy
//! game offloads CPU work via `ComputePool::spawn_cpu`.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};
use std::time::Duration;

use boardgame_engine::{ComputePool, DomainEvent, GameFactory, GameMatch, RuleError};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::info;

use crate::session::ClientHandle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomStatus {
    Waiting,
    Playing,
}

impl RoomStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Waiting => "WAITING",
            Self::Playing => "PLAYING",
        }
    }
}

#[derive(Clone)]
pub struct RoomSeat {
    pub name: String,
    pub handle: ClientHandle,
    pub ready: bool,
    pub in_game: bool,
}

impl RoomSeat {
    pub fn to_summary(&self, room_id: u32) -> Value {
        let status = if self.in_game {
            "PLAYING"
        } else if self.ready {
            "READY"
        } else {
            "IN_ROOM"
        };
        json!({
            "name": self.name,
            "status": status,
            "room_id": room_id,
            "ready": self.ready,
        })
    }
}

pub struct RoomInner {
    pub room_id: u32,
    pub factory: Arc<dyn GameFactory>,
    pub config: BTreeMap<String, Value>,
    pub status: RoomStatus,
    pub seats: Vec<RoomSeat>,
    pub active_match: Option<Box<dyn GameMatch>>,
    pub timer_gen: u64,
    pub timer_task: Option<JoinHandle<()>>,
}

pub struct Room {
    pub room_id: u32,
    pub factory: Arc<dyn GameFactory>,
    compute: ComputePool,
    inner: Mutex<RoomInner>,
}

impl Room {
    pub fn new(
        room_id: u32,
        factory: Arc<dyn GameFactory>,
        compute: ComputePool,
        turn_timeout_override: Option<u64>,
    ) -> Arc<Self> {
        let timeout = turn_timeout_override.unwrap_or_else(|| factory.default_turn_timeout());
        let mut config = factory.default_config();
        config.insert("turn_timeout".to_string(), json!(timeout));

        Arc::new(Self {
            room_id,
            factory: factory.clone(),
            compute,
            inner: Mutex::new(RoomInner {
                room_id,
                factory,
                config,
                status: RoomStatus::Waiting,
                seats: Vec::new(),
                active_match: None,
                timer_gen: 0,
                timer_task: None,
            }),
        })
    }

    pub async fn summary(&self) -> Value {
        let guard = self.inner.lock().await;
        build_room_summary(&guard)
    }

    pub async fn is_playing(&self) -> bool {
        self.inner.lock().await.status == RoomStatus::Playing
    }

    pub async fn player_status(&self, name: &str) -> Option<(bool, bool)> {
        let guard = self.inner.lock().await;
        guard
            .seats
            .iter()
            .find(|s| s.name == name)
            .map(|s| (s.ready, s.in_game))
    }

    /// Add a player to a waiting room. Broadcasts `room.updated` to existing peers only
    /// (excluding the joining player to avoid duplicate output).
    pub async fn add_player(
        self: &Arc<Self>,
        name: String,
        handle: ClientHandle,
    ) -> Result<Value, (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Waiting {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                format!("Room #{} is already in game", guard.room_id),
            ));
        }
        if guard.seats.iter().any(|s| s.name == name) {
            return Ok(build_room_summary(&guard));
        }
        if guard.seats.len() >= guard.factory.max_players() {
            return Err((
                boardgame_protocol::ERR_FULL,
                format!("Room #{} is full", guard.room_id),
            ));
        }

        let joiner_conn = handle.conn_id;
        let notice = format!("{name} joined Room #{}.", guard.room_id);
        guard.seats.push(RoomSeat {
            name,
            handle,
            ready: false,
            in_game: false,
        });

        let summary = build_room_summary(&guard);
        broadcast_seats(
            &guard.seats,
            Some(joiner_conn),
            "room.updated",
            json!({
                "room": summary,
                "notice": notice,
            }),
        );
        Ok(summary)
    }

    /// Remove a player from the room (either waiting or mid-game forfeit).
    pub async fn remove_player(self: &Arc<Self>, name: &str, reason: &str) {
        let mut guard = self.inner.lock().await;
        let Some(pos) = guard.seats.iter().position(|s| s.name == name) else {
            return;
        };
        guard.seats.remove(pos);

        if guard.status == RoomStatus::Playing {
            if let Some(game) = guard.active_match.as_mut() {
                let events = game.remove_player(name);
                if game.is_over() {
                    finish_game_locked(&mut guard, events);
                } else {
                    broadcast_game_views_locked(&guard, &events);
                    arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
                }
            }
        } else {
            let notice = format!("{name} {reason} Room #{}.", guard.room_id);
            let summary = build_room_summary(&guard);
            broadcast_seats(
                &guard.seats,
                None,
                "room.updated",
                json!({
                    "room": summary,
                    "notice": notice,
                }),
            );
            maybe_auto_start_locked(Arc::downgrade(self), &mut guard);
        }
    }

    /// Update room or game-specific settings before the match starts.
    pub async fn update_config(
        &self,
        actor_name: &str,
        actor_conn: u64,
        updates: &serde_json::Map<String, Value>,
    ) -> Result<(BTreeMap<String, Value>, Value), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Waiting {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Settings can only be changed before the game starts".to_string(),
            ));
        }
        if updates.is_empty() {
            return Err((
                boardgame_protocol::ERR_INVALID_REQ,
                "No configuration parameters provided".to_string(),
            ));
        }

        let mut normalized = BTreeMap::new();
        for (raw_key, raw_val) in updates {
            let key_low = raw_key.trim().to_lowercase();
            if matches!(key_low.as_str(), "turn_timeout" | "timeout" | "time") {
                let sec = parse_timeout_value(raw_val)
                    .map_err(|e| (boardgame_protocol::ERR_RULE, e.0))?;
                normalized.insert("turn_timeout".to_string(), json!(sec));
            } else {
                let (k, v) = guard
                    .factory
                    .parse_config_option(raw_key, raw_val)
                    .map_err(|e| (boardgame_protocol::ERR_RULE, e.0))?;
                normalized.insert(k, v);
            }
        }

        for (k, v) in &normalized {
            guard.config.insert(k.clone(), v.clone());
        }

        let changes_desc: Vec<String> = normalized
            .iter()
            .map(|(k, v)| {
                if k == "turn_timeout" && v.as_u64() == Some(0) {
                    format!("{k}=Unlimited")
                } else {
                    format!("{k}={v}")
                }
            })
            .collect();

        let summary = build_room_summary(&guard);
        broadcast_seats(
            &guard.seats,
            Some(actor_conn),
            "room.updated",
            json!({
                "room": summary,
                "notice": format!("{actor_name} updated room settings: {}.", changes_desc.join(", ")),
            }),
        );
        Ok((normalized, summary))
    }

    /// Toggle ready status for a seated player; auto-starts when min_players reached & all ready.
    pub async fn toggle_ready(
        self: &Arc<Self>,
        name: &str,
    ) -> Result<(bool, Value), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Waiting {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Game has already started".to_string(),
            ));
        }
        let seat = guard
            .seats
            .iter_mut()
            .find(|s| s.name == name)
            .ok_or_else(|| {
                (
                    boardgame_protocol::ERR_ROOM_STATE,
                    "You are not in this room".to_string(),
                )
            })?;
        seat.ready = !seat.ready;
        let is_ready = seat.ready;
        let word = if is_ready { "READY" } else { "NOT READY" };

        let summary = build_room_summary(&guard);
        broadcast_seats(
            &guard.seats,
            None,
            "room.updated",
            json!({
                "room": summary,
                "notice": format!("{name} is now {word}."),
            }),
        );

        maybe_auto_start_locked(Arc::downgrade(self), &mut guard);
        let latest = build_room_summary(&guard);
        Ok((is_ready, latest))
    }

    /// Apply a player's game action while holding ONLY this room's Mutex.
    /// Heavy compute steps inside `apply_action` run on `self.compute` without blocking other rooms.
    pub async fn apply_player_action(
        self: &Arc<Self>,
        name: &str,
        action: Value,
    ) -> Result<Vec<DomainEvent>, (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Playing {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Room is not currently playing".to_string(),
            ));
        }

        let events = {
            let game = guard.active_match.as_mut().ok_or_else(|| {
                (
                    boardgame_protocol::ERR_ROOM_STATE,
                    "No active match in room".to_string(),
                )
            })?;
            game.apply_action(name, action, &self.compute)
                .await
                .map_err(|e| (boardgame_protocol::ERR_RULE, e.0))?
        };

        let over = guard
            .active_match
            .as_ref()
            .map(|g| g.is_over())
            .unwrap_or(false);
        if over {
            finish_game_locked(&mut guard, events.clone());
        } else {
            broadcast_game_views_locked(&guard, &events);
            arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
        }

        Ok(events)
    }

    pub async fn broadcast_chat(&self, from: &str, message: &str) {
        let guard = self.inner.lock().await;
        broadcast_seats(
            &guard.seats,
            None,
            "chat.message",
            json!({
                "scope": format!("room#{}", guard.room_id),
                "from": from,
                "message": message,
            }),
        );
    }

    pub async fn shutdown(&self) {
        let mut guard = self.inner.lock().await;
        cancel_timer_locked(&mut guard);
        guard.active_match = None;
        guard.status = RoomStatus::Waiting;
        guard.seats.clear();
    }

    async fn on_turn_timeout(self: &Arc<Self>, expected_gen: u64, actor: String) {
        let mut guard = self.inner.lock().await;
        if guard.timer_gen != expected_gen || guard.status != RoomStatus::Playing {
            return;
        }
        let Some(game) = guard.active_match.as_mut() else {
            return;
        };
        let events = game.handle_timeout(&actor);
        if game.is_over() {
            finish_game_locked(&mut guard, events);
        } else {
            broadcast_game_views_locked(&guard, &events);
            arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
        }
    }
}

// ----------------------------------------------------------------------
// Internal room helpers (always called while holding RoomInner lock)
// ----------------------------------------------------------------------

fn current_turn_timeout(inner: &RoomInner) -> u64 {
    inner
        .config
        .get("turn_timeout")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
}

fn build_room_summary(inner: &RoomInner) -> Value {
    let mut cfg_help = inner.factory.config_help();
    cfg_help.insert(
        "turn_timeout".to_string(),
        "Turn time limit in seconds (0 or 'off' = unlimited, default: 0)".to_string(),
    );
    let players: Vec<Value> = inner
        .seats
        .iter()
        .map(|s| s.to_summary(inner.room_id))
        .collect();
    json!({
        "room_id": inner.room_id,
        "game": inner.factory.name(),
        "status": inner.status.as_str(),
        "player_count": inner.seats.len(),
        "min_players": inner.factory.min_players(),
        "max_players": inner.factory.max_players(),
        "config": inner.config,
        "config_help": cfg_help,
        "players": players,
    })
}

fn broadcast_seats(
    seats: &[RoomSeat],
    exclude_conn: Option<u64>,
    event: &str,
    data: Value,
) {
    for seat in seats {
        if Some(seat.handle.conn_id) == exclude_conn {
            continue;
        }
        let _ = seat.handle.push(event, data.clone());
    }
}

fn maybe_auto_start_locked(weak_room: Weak<Room>, inner: &mut RoomInner) {
    if inner.status != RoomStatus::Waiting {
        return;
    }
    if inner.seats.len() < inner.factory.min_players() {
        return;
    }
    if !inner.seats.iter().all(|s| s.ready) {
        return;
    }

    let player_ids: Vec<String> = inner.seats.iter().map(|s| s.name.clone()).collect();
    let Ok(game) = inner.factory.create_match(&player_ids, None, &inner.config) else {
        return;
    };
    let turn_order = game.player_order();
    inner.active_match = Some(game);
    inner.status = RoomStatus::Playing;
    for seat in &mut inner.seats {
        seat.in_game = true;
    }

    let timeout = current_turn_timeout(inner);
    info!(
        "Room #{} started {} with {:?} (config={:?})",
        inner.room_id,
        inner.factory.name(),
        player_ids,
        inner.config
    );

    broadcast_seats(
        &inner.seats,
        None,
        "game.started",
        json!({
            "room_id": inner.room_id,
            "game": inner.factory.name(),
            "players": player_ids,
            "turn_timeout_sec": timeout,
            "config": inner.config,
        }),
    );

    let start_event = DomainEvent::new(
        "game_started",
        format!(
            "{} started! Turn order: {}.",
            inner.factory.name(),
            turn_order.join(", ")
        ),
    );
    broadcast_game_views_locked(inner, &[start_event]);
    arm_turn_timer_locked(weak_room, inner);
}

fn broadcast_game_views_locked(inner: &RoomInner, events: &[DomainEvent]) {
    let Some(game) = inner.active_match.as_ref() else {
        return;
    };
    let timeout = current_turn_timeout(inner);
    let serialized_events: Vec<Value> = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap_or_else(|_| json!({})))
        .collect();

    for seat in &inner.seats {
        let view = game.get_view(Some(&seat.name));
        let _ = seat.handle.push(
            "game.state",
            json!({
                "room_id": inner.room_id,
                "game": inner.factory.name(),
                "view": view,
                "events": serialized_events,
                "turn_timeout_sec": timeout,
            }),
        );
    }
}

fn finish_game_locked(inner: &mut RoomInner, events: Vec<DomainEvent>) {
    cancel_timer_locked(inner);
    broadcast_game_views_locked(inner, &events);
    let result = inner
        .active_match
        .as_ref()
        .and_then(|g| g.get_result())
        .unwrap_or_else(|| json!({}));

    broadcast_seats(
        &inner.seats,
        None,
        "game.ended",
        json!({
            "room_id": inner.room_id,
            "game": inner.factory.name(),
            "result": result,
        }),
    );
    info!(
        "Room #{} match ended: {}",
        inner.room_id,
        result
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    );

    inner.status = RoomStatus::Waiting;
    inner.active_match = None;
    for seat in &mut inner.seats {
        seat.in_game = false;
        seat.ready = false;
    }

    let summary = build_room_summary(inner);
    broadcast_seats(
        &inner.seats,
        None,
        "room.updated",
        json!({
            "room": summary,
            "notice": "Match finished. Type 'ready' to play again or 'leave' to return to lobby.",
        }),
    );
}

fn cancel_timer_locked(inner: &mut RoomInner) {
    inner.timer_gen = inner.timer_gen.wrapping_add(1);
    if let Some(handle) = inner.timer_task.take() {
        handle.abort();
    }
}

fn arm_turn_timer_locked(weak_room: Weak<Room>, inner: &mut RoomInner) {
    cancel_timer_locked(inner);
    let timeout = current_turn_timeout(inner);
    if inner.status != RoomStatus::Playing || timeout == 0 {
        return;
    }
    let Some(actor) = inner
        .active_match
        .as_ref()
        .and_then(|g| g.current_actors().into_iter().next())
    else {
        return;
    };
    let actor_handle = inner
        .seats
        .iter()
        .find(|s| s.name == actor)
        .map(|s| s.handle.clone());
    let expected_gen = inner.timer_gen;

    inner.timer_task = Some(tokio::spawn(async move {
        if timeout > 15 {
            tokio::time::sleep(Duration::from_secs(timeout - 10)).await;
            if let Some(h) = actor_handle {
                let _ = h.push("game.timer_warning", json!({"seconds_left": 10}));
            }
            tokio::time::sleep(Duration::from_secs(10)).await;
        } else {
            tokio::time::sleep(Duration::from_secs(timeout)).await;
        }
        if let Some(room) = weak_room.upgrade() {
            room.on_turn_timeout(expected_gen, actor).await;
        }
    }));
}

fn parse_timeout_value(raw: &Value) -> Result<u64, RuleError> {
    if let Some(n) = raw.as_u64() {
        if n > 3600 {
            return Err(RuleError::new(
                "'turn_timeout' must be between 0 and 3600 seconds",
            ));
        }
        return Ok(n);
    }
    if let Some(s) = raw.as_str() {
        let low = s.trim().to_lowercase();
        if matches!(low.as_str(), "0" | "off" | "none" | "unlimited") {
            return Ok(0);
        }
        let n = low.parse::<u64>().map_err(|_| {
            RuleError::new("'turn_timeout' must be a non-negative integer or 'off'")
        })?;
        if n > 3600 {
            return Err(RuleError::new(
                "'turn_timeout' must be between 0 and 3600 seconds",
            ));
        }
        return Ok(n);
    }
    Err(RuleError::new(
        "'turn_timeout' must be a non-negative integer or 'off'",
    ))
}
