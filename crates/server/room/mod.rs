//! Per-room isolated async state machine (Tokio Mutex per room):
//! fixed numbered seats (`1..=max_players`), spectator area, live bot delegation,
//! generation-guarded turn timers, and two-phase lock-free `BotAgent` dispatch.

mod inner;
mod summary;
#[cfg(test)]
mod tests;

pub use summary::{
    LobbyRoomSummary, LobbySeatBrief, RoomStatus, RoomSummary, SeatSlotSummary, SeatSummary,
    SpectatorSummary,
};

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, RwLock};

use boardgame_engine::{DomainEvent, GameFactory, RuleError};
use boardgame_protocol::{ERR_FULL, ERR_INVALID_REQ, ERR_NOT_FOUND, ERR_ROOM_STATE, ERR_RULE};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tracing::warn;

use crate::bot::{BotAgent, BotCatalogEntry, BotDecision, make_bot_seat_name};
use crate::compute::ComputePool;
use crate::session::ClientHandle;

use inner::{DelegatedBot, MAX_RECENT_EVENTS, RoomInner, RoomSeat, SeatKind, Spectator};

pub type RoomResult<T> = Result<T, (&'static str, String)>;

// ======================================================================
// Public Async Room Handle
// ======================================================================

pub struct Room {
    pub room_id: u32,
    game_name: &'static str,
    pub(super) compute: ComputePool,
    summary_cache: Arc<RwLock<Arc<RoomSummary>>>,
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
        let max_seats = factory.max_players();
        let game_name = factory.name();

        let placeholder = Arc::new(RoomSummary {
            room_id,
            game: game_name,
            status: RoomStatus::Waiting.as_str(),
            player_count: 0,
            spectator_count: 0,
            min_players: factory.min_players(),
            max_players: max_seats,
            config: config.clone(),
            config_help: BTreeMap::new(),
            players: Vec::new(),
            seats: Vec::new(),
            spectators: Vec::new(),
        });
        let summary_cache = Arc::new(RwLock::new(placeholder));

        let inner = RoomInner {
            room_id,
            factory,
            config,
            status: RoomStatus::Waiting,
            seats: vec![None; max_seats],
            spectators: Vec::new(),
            active_match: None,
            recent_events: VecDeque::with_capacity(MAX_RECENT_EVENTS),
            next_task_gen: 0,
            timer_tasks: HashMap::new(),
            bot_tasks: HashMap::new(),
            retired: false,
            summary_cache: summary_cache.clone(),
        };
        inner.sync_summary_cache();

        Arc::new(Self {
            room_id,
            game_name,
            compute,
            summary_cache,
            inner: Mutex::new(inner),
        })
    }

    pub fn game_name(&self) -> &'static str {
        self.game_name
    }

    /// Lock-free (relative to Room's async Mutex) cached snapshot for fast lobby listing.
    pub fn summary_cached(&self) -> Arc<RoomSummary> {
        self.summary_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub async fn summary_typed(&self) -> RoomSummary {
        (*self.summary_cached()).clone()
    }

    pub async fn summary(&self) -> Value {
        serde_json::to_value(self.summary_cached().as_ref()).unwrap_or_else(|_| json!({}))
    }

    pub async fn is_user_actively_playing(&self, name: &str) -> bool {
        let g = self.inner.lock().await;
        g.status == RoomStatus::Playing && g.find_seat(name).is_some()
    }

    /// Enter the room's spectator area (works for both WAITING and PLAYING rooms).
    pub async fn add_spectator(
        self: &Arc<Self>,
        name: String,
        handle: ClientHandle,
    ) -> RoomResult<(Value, Option<Value>)> {
        let mut g = self.inner.lock().await;
        if g.retired {
            return Err((ERR_NOT_FOUND, format!("Room #{} no longer exists", g.room_id)));
        }
        let conn = handle.conn_id;
        if g.find_seat(&name).is_none() && g.find_spectator(&name).is_none() {
            g.spectators.push(Spectator {
                name: name.clone(),
                handle,
            });
            g.broadcast_updated(Some(conn), format!("{name} entered Room #{} (spectating).", g.room_id));
        }

        let summary = g.summary_json();
        let live_state = (g.status == RoomStatus::Playing)
            .then(|| g.build_game_state_payload(None, &[], true))
            .flatten();
        Ok((summary, live_state))
    }

    /// Sit in a numbered seat (`Some(1..=max)`), auto-sit, or stand up to spectators (`None`).
    pub async fn select_seat(
        self: &Arc<Self>,
        name: &str,
        seat_num: Option<usize>,
        auto_sit: bool,
    ) -> RoomResult<(Option<usize>, Value)> {
        let mut g = self.inner.lock().await;
        let max_seats = g.seats.len();
        let old_seat = g.find_seat(name);
        let spec_idx = g.find_spectator(name);
        if old_seat.is_none() && spec_idx.is_none() {
            return Err((ERR_ROOM_STATE, "You are not in this room".to_string()));
        }

        if g.status != RoomStatus::Waiting {
            if old_seat.is_some() {
                return Err((ERR_ROOM_STATE, "Cannot change seat while a match is in progress".to_string()));
            }
            if auto_sit || seat_num.is_some_and(|n| (1..=max_seats).contains(&n)) {
                return Err((
                    ERR_ROOM_STATE,
                    "Match is already in progress; you can watch from the spectator area".to_string(),
                ));
            }
            return Ok((None, g.summary_json()));
        }

        let target = if auto_sit {
            match old_seat.or_else(|| g.seats.iter().position(|s| s.is_none())) {
                Some(idx) => Some(idx),
                None => {
                    return Err((
                        ERR_FULL,
                        format!("All {max_seats} seats in Room #{} are occupied", g.room_id),
                    ));
                }
            }
        } else {
            seat_num.filter(|&n| (1..=max_seats).contains(&n)).map(|n| n - 1)
        };

        if let Some(dst) = target {
            if old_seat == Some(dst) {
                return Ok((Some(dst + 1), g.summary_json()));
            }
            if let Some(occ) = &g.seats[dst] {
                return Err((ERR_FULL, format!("Seat #{} is already occupied by {}", dst + 1, occ.name)));
            }
            let handle = take_human_handle(&mut g, old_seat, spec_idx)?;
            g.seats[dst] = Some(RoomSeat {
                name: name.to_string(),
                kind: SeatKind::Human { handle: Some(handle) },
                ready: false,
                in_game: false,
                delegate: None,
            });
            let notice = match old_seat {
                Some(old) => format!("{name} moved from Seat #{} to Seat #{}.", old + 1, dst + 1),
                None => format!("{name} sat at Seat #{}.", dst + 1),
            };
            let summary = g.broadcast_updated(None, notice);
            Ok((Some(dst + 1), summary))
        } else {
            let Some(old) = old_seat else {
                return Ok((None, g.summary_json()));
            };
            let handle = take_human_handle(&mut g, Some(old), None)?;
            g.spectators.push(Spectator {
                name: name.to_string(),
                handle,
            });
            g.broadcast_updated(
                None,
                format!("{name} left Seat #{} and moved to the spectator area.", old + 1),
            );
            g.maybe_auto_start(self);
            Ok((None, g.summary_json()))
        }
    }

    pub async fn add_bot(
        self: &Arc<Self>,
        requester_name: &str,
        requester_conn: u64,
        entry: BotCatalogEntry,
        agent: Arc<dyn BotAgent>,
    ) -> RoomResult<(String, Value)> {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Waiting {
            return Err((ERR_ROOM_STATE, "Bots can only be added before the game starts".to_string()));
        }
        let Some(slot) = g.seats.iter().position(|s| s.is_none()) else {
            return Err((ERR_FULL, format!("Room #{} has no empty seats", g.room_id)));
        };

        let existing: Vec<String> = g.seats.iter().flatten().map(|s| s.name.clone()).collect();
        let bot_name = make_bot_seat_name(&entry.name, &existing);
        let notice = format!(
            "{requester_name} added bot {bot_name} ({}) at Seat #{} of Room #{}.",
            entry.name,
            slot + 1,
            g.room_id
        );
        g.seats[slot] = Some(RoomSeat {
            name: bot_name.clone(),
            kind: SeatKind::Bot {
                agent,
                model: entry.name,
            },
            ready: true,
            in_game: false,
            delegate: None,
        });
        g.broadcast_updated(Some(requester_conn), notice);
        g.maybe_auto_start(self);
        Ok((bot_name, g.summary_json()))
    }

    pub async fn remove_bot(
        self: &Arc<Self>,
        requester_name: &str,
        requester_conn: u64,
        target_name: Option<&str>,
    ) -> RoomResult<(String, Value)> {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Waiting {
            return Err((ERR_ROOM_STATE, "Bots can only be removed before the game starts".to_string()));
        }
        let pos = match target_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let q = raw.to_lowercase();
                g.seats
                    .iter()
                    .position(|s| s.as_ref().is_some_and(|x| x.is_bot() && x.name.to_lowercase() == q))
                    .ok_or_else(|| (ERR_NOT_FOUND, format!("No bot named '{raw}' in Room #{}", g.room_id)))?
            }
            None => g
                .seats
                .iter()
                .rposition(|s| s.as_ref().is_some_and(RoomSeat::is_bot))
                .ok_or_else(|| (ERR_NOT_FOUND, format!("No bots in Room #{}", g.room_id)))?,
        };
        let removed = g.seats[pos].take().unwrap();
        let summary = g.broadcast_updated(
            Some(requester_conn),
            format!("{requester_name} removed bot {} from Seat #{} of Room #{}.", removed.name, pos + 1, g.room_id),
        );
        Ok((removed.name, summary))
    }

    /// Atomically mark a dynamic room retired if it currently holds zero human players/spectators.
    pub async fn retire_if_empty(&self) -> bool {
        let mut g = self.inner.lock().await;
        if !g.has_any_human() {
            g.reset_empty();
            g.retired = true;
            true
        } else {
            false
        }
    }

    /// Mark a seated human temporarily disconnected inside an active match if their current
    /// connection still matches `expected_conn_id`.
    ///
    /// Returns `true` if the seat is preserved for the reconnect grace window, or `false` if the
    /// player is not seated in an active match (or already reattached to a newer connection).
    pub async fn mark_human_disconnected_if_conn(
        &self,
        name: &str,
        expected_conn_id: u64,
        grace_sec: u64,
    ) -> bool {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Playing {
            return false;
        }
        let Some(seat_idx) = g.find_seat(name) else {
            return false;
        };
        let Some(seat) = g.seats[seat_idx].as_mut() else {
            return false;
        };
        match &mut seat.kind {
            SeatKind::Human { handle }
                if handle.as_ref().is_some_and(|h| h.conn_id == expected_conn_id) =>
            {
                *handle = None;
                g.broadcast_updated(
                    None,
                    format!("{name} disconnected (waiting up to {grace_sec}s to reconnect)."),
                );
                true
            }
            _ => false,
        }
    }

    /// Reattach a human player's new `ClientHandle` after reconnect or session takeover.
    ///
    /// Works for both seated players (including disconnected seats) and spectators.
    /// Returns `(room_summary, optional_live_game_state)` if the player is present in this room.
    pub async fn reattach_human(
        &self,
        name: &str,
        new_handle: ClientHandle,
    ) -> Option<(Value, Option<Value>)> {
        let mut g = self.inner.lock().await;
        if let Some(seat_idx) = g.find_seat(name) {
            let was_disconnected = {
                let seat = g.seats[seat_idx].as_mut()?;
                match &mut seat.kind {
                    SeatKind::Human { handle } => {
                        let was_disc = handle.is_none();
                        *handle = Some(new_handle.clone());
                        was_disc
                    }
                    SeatKind::Bot { .. } => return None,
                }
            };
            let notice = if was_disconnected {
                format!("{name} reconnected to Room #{}.", g.room_id)
            } else {
                format!("{name} resumed session in Room #{}.", g.room_id)
            };
            let summary = g.broadcast_updated(Some(new_handle.conn_id), notice);
            let live_state = (g.status == RoomStatus::Playing)
                .then(|| g.build_game_state_payload(Some(name), &[], true))
                .flatten();
            return Some((summary, live_state));
        }
        if let Some(spec_idx) = g.find_spectator(name) {
            g.spectators[spec_idx].handle = new_handle;
            let summary = g.summary_json();
            let live_state = (g.status == RoomStatus::Playing)
                .then(|| g.build_game_state_payload(None, &[], true))
                .flatten();
            return Some((summary, live_state));
        }
        None
    }

    /// Remove a human player (spectator or seated); auto-clears all bots when last human leaves.
    /// Returns `true` if the room now has zero humans remaining.
    pub async fn remove_player(self: &Arc<Self>, name: &str, reason: &str) -> bool {
        let mut g = self.inner.lock().await;
        let was_spectator = if let Some(sp) = g.find_spectator(name) {
            g.spectators.remove(sp);
            true
        } else if let Some(seat) = g.find_seat(name) {
            g.seats[seat] = None;
            false
        } else {
            return !g.has_any_human();
        };

        if !g.has_any_human() {
            g.reset_empty();
            return true;
        }
        if was_spectator {
            g.broadcast_updated(None, format!("{name} (spectator) {reason} Room #{}.", g.room_id));
            return false;
        }
        if g.status == RoomStatus::Playing {
            g.cancel_actor_timer(name);
            // Mid-game disconnect alters seat count / bank state; re-snapshot active bots cleanly.
            g.cancel_all_bots();
            if let Some(events) = g.active_match.as_mut().map(|m| m.remove_player(name)) {
                g.after_match_step(self, events);
            }
            g.sync_summary_cache();
        } else {
            g.broadcast_updated(None, format!("{name} {reason} Room #{}.", g.room_id));
            g.maybe_auto_start(self);
        }
        !g.has_any_human()
    }

    pub async fn update_config(
        &self,
        actor_name: &str,
        actor_conn: u64,
        updates: &serde_json::Map<String, Value>,
    ) -> RoomResult<(BTreeMap<String, Value>, Value)> {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Waiting {
            return Err((ERR_ROOM_STATE, "Settings can only be changed before the game starts".to_string()));
        }
        if updates.is_empty() {
            return Err((ERR_INVALID_REQ, "No configuration parameters provided".to_string()));
        }

        let mut normalized = BTreeMap::new();
        for (raw_key, raw_val) in updates {
            if matches!(raw_key.trim().to_lowercase().as_str(), "turn_timeout" | "timeout" | "time") {
                let sec = parse_timeout_value(raw_val).map_err(|e| (ERR_RULE, e.0))?;
                normalized.insert("turn_timeout".to_string(), json!(sec));
            } else {
                let (k, v) = g.factory.parse_config_option(raw_key, raw_val).map_err(|e| (ERR_RULE, e.0))?;
                normalized.insert(k, v);
            }
        }
        for (k, v) in &normalized {
            g.config.insert(k.clone(), v.clone());
        }

        let desc: Vec<String> = normalized
            .iter()
            .map(|(k, v)| {
                if k == "turn_timeout" && v.as_u64() == Some(0) {
                    format!("{k}=Unlimited")
                } else {
                    format!("{k}={v}")
                }
            })
            .collect();
        let summary = g.broadcast_updated(
            Some(actor_conn),
            format!("{actor_name} updated room settings: {}.", desc.join(", ")),
        );
        Ok((normalized, summary))
    }

    pub async fn toggle_ready(self: &Arc<Self>, name: &str) -> RoomResult<(bool, Value)> {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Waiting {
            return Err((ERR_ROOM_STATE, "Game has already started".to_string()));
        }

        if let Some(idx) = g.find_seat(name) {
            let seat = g.seats[idx].as_mut().unwrap();
            seat.ready = !seat.ready;
            let is_ready = seat.ready;
            g.broadcast_updated(
                None,
                format!("{name} is now {}.", if is_ready { "READY" } else { "NOT READY" }),
            );
            g.maybe_auto_start(self);
            return Ok((is_ready, g.summary_json()));
        }

        if g.find_spectator(name).is_some() {
            if !g.has_seated_human() && g.seated_count() >= g.factory.min_players() {
                g.start_match(self);
                return Ok((true, g.summary_json()));
            }
            return Err((
                ERR_ROOM_STATE,
                format!(
                    "You are in the spectator area. Pick a seat first with 'cd 1..{}' before readying up (or add 2+ bots to start a bot match).",
                    g.seats.len()
                ),
            ));
        }

        Err((ERR_ROOM_STATE, "You are not in this room".to_string()))
    }

    pub async fn apply_player_action(
        self: &Arc<Self>,
        name: &str,
        action: Value,
    ) -> RoomResult<Vec<DomainEvent>> {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Playing {
            return Err((ERR_ROOM_STATE, "Room is not currently playing".to_string()));
        }
        let Some(seat_idx) = g.find_seat(name) else {
            return Err((ERR_ROOM_STATE, "You are spectating this match and cannot make moves".to_string()));
        };
        if let Some(d) = g.seats[seat_idx].as_ref().and_then(|s| s.delegate.as_ref()) {
            return Err((
                ERR_ROOM_STATE,
                format!("Auto-play is active (delegated to '{}'). Run 'auto off' to resume manual control.", d.model),
            ));
        }
        let game = g
            .active_match
            .as_mut()
            .ok_or_else(|| (ERR_ROOM_STATE, "No active match in room".to_string()))?;
        let events = game.apply_action(name, &action).map_err(|e| (ERR_RULE, e.0))?;
        g.cancel_actor_tasks(name);
        g.after_match_step(self, events.clone());
        Ok(events)
    }

    pub async fn set_delegate(
        self: &Arc<Self>,
        player_name: &str,
        target: Option<(String, Arc<dyn BotAgent>)>,
    ) -> RoomResult<(Option<String>, Value)> {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Playing {
            return Err((
                ERR_ROOM_STATE,
                "Auto-play delegation can only be toggled during an active match".to_string(),
            ));
        }
        let Some(seat_idx) = g.find_seat(player_name) else {
            return Err((
                ERR_ROOM_STATE,
                "Auto-play delegation is only available to seated players (you are spectating)".to_string(),
            ));
        };
        let seat = g.seats[seat_idx].as_mut().unwrap();
        if !seat.is_human() {
            return Err((ERR_NOT_FOUND, "You are not seated in this room".to_string()));
        }

        let (model_opt, notice) = match target {
            Some((model, agent)) => {
                seat.delegate = Some(DelegatedBot { agent, model: model.clone() });
                (Some(model.clone()), format!("{player_name} enabled auto-play (delegated to {model})."))
            }
            None => {
                seat.delegate = None;
                (None, format!("{player_name} disabled auto-play (manual control resumed)."))
            }
        };
        let summary = g.broadcast_updated(None, notice);

        let is_my_turn = g
            .active_match
            .as_ref()
            .is_some_and(|m| m.current_actors().iter().any(|a| a == player_name));
        if is_my_turn {
            if model_opt.is_some() {
                // Cancel any prior delegated bot for this seat (e.g. switching models) and dispatch new one.
                g.cancel_actor_bot(player_name);
                g.sync_bots(Arc::downgrade(self), &self.compute);
            } else {
                g.cancel_actor_bot(player_name);
                g.cancel_actor_timer(player_name);
                g.sync_timers(Arc::downgrade(self));
            }
        }
        Ok((model_opt, summary))
    }

    /// Phase 3 of lock-free bot dispatch: re-lock room, verify per-actor generation, commit move.
    pub(super) async fn commit_bot_decision(
        self: &Arc<Self>,
        expected_gen: u64,
        bot_name: String,
        decision: BotDecision,
    ) {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Playing
            || !g.bot_tasks.get(&bot_name).is_some_and(|(task_gen, _)| *task_gen == expected_gen)
        {
            return;
        }
        g.bot_tasks.remove(&bot_name);
        g.cancel_actor_timer(&bot_name);

        if let Some(msg) = decision.warn_log {
            warn!("[Room #{} | {}] {msg}", g.room_id, g.factory.name());
        }
        if let Some(notice) = decision.fallback_notice {
            g.broadcast(
                None,
                "chat.message",
                json!({ "scope": format!("room#{}", g.room_id), "from": "SERVER", "message": notice }),
            );
        }

        let (room_id, game_name) = (g.room_id, g.factory.name());
        let Some(game) = g.active_match.as_mut() else {
            return;
        };
        if !game.current_actors().iter().any(|a| a == &bot_name) {
            return;
        }
        let events = match game.apply_action(&bot_name, &decision.action) {
            Ok(evts) => evts,
            Err(err) => {
                warn!("[Room #{room_id} | {game_name}] Bot '{bot_name}' action rejected ({err}); using first legal fallback");
                let fallback = game
                    .legal_actions(&bot_name)
                    .into_iter()
                    .next()
                    .map(|la| la.action)
                    .unwrap_or_else(|| json!({"type": "pass"}));
                game.apply_action(&bot_name, &fallback).unwrap_or_default()
            }
        };

        if let Some(chat_msg) = decision.chat {
            g.broadcast(
                None,
                "chat.message",
                json!({ "scope": format!("room#{}", g.room_id), "from": bot_name, "message": chat_msg }),
            );
        }
        g.after_match_step(self, events);
    }

    pub async fn broadcast_chat(&self, from: &str, message: &str) {
        let g = self.inner.lock().await;
        g.broadcast(
            None,
            "chat.message",
            json!({ "scope": format!("room#{}", g.room_id), "from": from, "message": message }),
        );
    }

    pub async fn shutdown(&self) {
        self.inner.lock().await.reset_empty();
    }

    pub(super) async fn on_turn_timeout(self: &Arc<Self>, expected_gen: u64, actor: String) {
        let mut g = self.inner.lock().await;
        if g.status != RoomStatus::Playing
            || !g.timer_tasks.get(&actor).is_some_and(|(task_gen, _)| *task_gen == expected_gen)
        {
            return;
        }
        g.timer_tasks.remove(&actor);
        g.cancel_actor_bot(&actor);
        let still_actor = g
            .active_match
            .as_ref()
            .is_some_and(|m| m.current_actors().iter().any(|a| a == &actor));
        if !still_actor {
            return;
        }
        if let Some(events) = g.active_match.as_mut().map(|m| m.handle_timeout(&actor)) {
            g.after_match_step(self, events);
        }
    }
}

fn take_human_handle(
    g: &mut RoomInner,
    old_seat: Option<usize>,
    spec_idx: Option<usize>,
) -> RoomResult<ClientHandle> {
    if let Some(old) = old_seat {
        match g.seats[old].take() {
            Some(RoomSeat {
                kind: SeatKind::Human { handle: Some(h) },
                ..
            }) => Ok(h),
            _ => Err((ERR_ROOM_STATE, "Unable to move seat".to_string())),
        }
    } else {
        Ok(g.spectators.remove(spec_idx.unwrap()).handle)
    }
}

fn parse_timeout_value(raw: &Value) -> Result<u64, RuleError> {
    let sec = if let Some(n) = raw.as_u64() {
        n
    } else if let Some(s) = raw.as_str() {
        let low = s.trim().to_lowercase();
        if matches!(low.as_str(), "0" | "off" | "none" | "unlimited") {
            0
        } else {
            low.parse::<u64>()
                .map_err(|_| RuleError::new("'turn_timeout' must be a non-negative integer or 'off'"))?
        }
    } else {
        return Err(RuleError::new("'turn_timeout' must be a non-negative integer or 'off'"));
    };
    if sec > 3600 {
        return Err(RuleError::new("'turn_timeout' must be between 0 and 3600 seconds"));
    }
    Ok(sec)
}
