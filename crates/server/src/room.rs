//! Per-room isolated async state machine with its own Tokio Mutex,
//! fixed numbered seats (1..=max_players), spectator area, lock-free BotAgent
//! turn scheduling, and generation-guarded turn timers.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Weak};
use std::time::Duration;

use boardgame_engine::{ComputePool, DomainEvent, GameFactory, GameMatch, RuleError};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::bot::{BotAgent, BotCatalogEntry, BotDecision, BotTurnContext, make_bot_seat_name};
use crate::session::ClientHandle;

const MAX_RECENT_EVENTS: usize = 6;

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
pub struct DelegatedBot {
    pub agent: Arc<dyn BotAgent>,
    pub model: String,
}

#[derive(Clone)]
pub enum SeatKind {
    Human(ClientHandle),
    Bot {
        agent: Arc<dyn BotAgent>,
        model: String,
    },
}

#[derive(Clone)]
pub struct RoomSeat {
    pub name: String,
    pub kind: SeatKind,
    pub ready: bool,
    pub in_game: bool,
    /// Optional in-match auto-play delegation for human seats.
    pub delegate: Option<DelegatedBot>,
}

#[derive(Clone)]
pub struct Spectator {
    pub name: String,
    pub handle: ClientHandle,
}

impl RoomSeat {
    pub fn is_human(&self) -> bool {
        matches!(self.kind, SeatKind::Human(_))
    }

    pub fn is_bot(&self) -> bool {
        matches!(self.kind, SeatKind::Bot { .. })
    }

    pub fn active_bot_agent(&self) -> Option<Arc<dyn BotAgent>> {
        match &self.kind {
            SeatKind::Bot { agent, .. } => Some(agent.clone()),
            SeatKind::Human(_) => self.delegate.as_ref().map(|d| d.agent.clone()),
        }
    }

    pub fn to_summary(&self, room_id: u32, seat_num: usize) -> Value {
        let status = if self.in_game {
            "PLAYING"
        } else if self.ready {
            "READY"
        } else {
            "IN_ROOM"
        };
        let bot_model = match &self.kind {
            SeatKind::Bot { model, .. } => Some(model.clone()),
            SeatKind::Human(_) => None,
        };
        let delegate_model = self.delegate.as_ref().map(|d| d.model.clone());
        json!({
            "seat": seat_num,
            "name": self.name,
            "status": status,
            "room_id": room_id,
            "ready": self.ready,
            "is_bot": self.is_bot(),
            "bot_model": bot_model,
            "delegate_model": delegate_model,
        })
    }
}

pub struct RoomInner {
    pub room_id: u32,
    pub factory: Arc<dyn GameFactory>,
    pub config: BTreeMap<String, Value>,
    pub status: RoomStatus,
    /// Fixed-length seat slots (`0..max_players`, displayed as Seat 1..=max_players).
    pub seats: Vec<Option<RoomSeat>>,
    /// Human observers currently in the room's spectator area.
    pub spectators: Vec<Spectator>,
    pub active_match: Option<Box<dyn GameMatch>>,
    pub recent_events: VecDeque<String>,
    pub timer_gen: u64,
    pub timer_task: Option<JoinHandle<()>>,
    pub bot_gen: u64,
    pub bot_task: Option<JoinHandle<()>>,
}

impl RoomInner {
    fn seated_count(&self) -> usize {
        self.seats.iter().filter(|s| s.is_some()).count()
    }

    fn has_any_human(&self) -> bool {
        !self.spectators.is_empty()
            || self
                .seats
                .iter()
                .flatten()
                .any(RoomSeat::is_human)
    }

    fn has_seated_human(&self) -> bool {
        self.seats.iter().flatten().any(RoomSeat::is_human)
    }

    fn find_seat_index(&self, name: &str) -> Option<usize> {
        self.seats
            .iter()
            .position(|slot| slot.as_ref().map(|s| s.name == name).unwrap_or(false))
    }

    fn find_spectator_index(&self, name: &str) -> Option<usize> {
        self.spectators.iter().position(|sp| sp.name == name)
    }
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
        let max_seats = factory.max_players();

        Arc::new(Self {
            room_id,
            factory: factory.clone(),
            compute,
            inner: Mutex::new(RoomInner {
                room_id,
                factory,
                config,
                status: RoomStatus::Waiting,
                seats: vec![None; max_seats],
                spectators: Vec::new(),
                active_match: None,
                recent_events: VecDeque::with_capacity(MAX_RECENT_EVENTS),
                timer_gen: 0,
                timer_task: None,
                bot_gen: 0,
                bot_task: None,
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

    /// Returns `true` only if `name` is currently an active seated player in a running match.
    pub async fn is_user_actively_playing(&self, name: &str) -> bool {
        let guard = self.inner.lock().await;
        guard.status == RoomStatus::Playing && guard.find_seat_index(name).is_some()
    }

    /// Enter a room into the spectator area (allowed in both WAITING and PLAYING rooms).
    /// Returns `(room_summary, optional_live_game_state_payload)` so spectators joining an
    /// active match immediately receive the current board view (with hidden blind cards).
    pub async fn add_spectator(
        self: &Arc<Self>,
        name: String,
        handle: ClientHandle,
    ) -> Result<(Value, Option<Value>), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        let already_in =
            guard.find_seat_index(&name).is_some() || guard.find_spectator_index(&name).is_some();

        let joiner_conn = handle.conn_id;
        if !already_in {
            guard.spectators.push(Spectator {
                name: name.clone(),
                handle,
            });
            let notice = format!("{name} entered Room #{} (spectating).", guard.room_id);
            let summary = build_room_summary(&guard);
            broadcast_room(
                &guard,
                Some(joiner_conn),
                "room.updated",
                json!({
                    "room": summary,
                    "notice": notice,
                }),
            );
        }

        let summary = build_room_summary(&guard);
        let live_state = if guard.status == RoomStatus::Playing {
            guard.active_match.as_ref().map(|game| {
                json!({
                    "room_id": guard.room_id,
                    "game": guard.factory.name(),
                    "view": game.get_view(None),
                    "events": [],
                    "turn_timeout_sec": current_turn_timeout(&guard),
                })
            })
        } else {
            None
        };
        Ok((summary, live_state))
    }

    /// Sit in a numbered seat (`Some(1..=max_players)`), switch seats, or stand up back to
    /// the spectator area (`None`, or any number outside `1..=max_players`).
    /// Passing `auto_sit = true` picks the first empty seat automatically.
    pub async fn select_seat(
        self: &Arc<Self>,
        name: &str,
        seat_num: Option<usize>,
        auto_sit: bool,
    ) -> Result<(Option<usize>, Value), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        let max_seats = guard.seats.len();
        let old_seat_idx = guard.find_seat_index(name);
        let spec_idx = guard.find_spectator_index(name);

        if old_seat_idx.is_none() && spec_idx.is_none() {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "You are not in this room".to_string(),
            ));
        }

        if guard.status != RoomStatus::Waiting {
            if old_seat_idx.is_some() {
                return Err((
                    boardgame_protocol::ERR_ROOM_STATE,
                    "Cannot change seat while a match is in progress".to_string(),
                ));
            }
            // Spectator in a playing room
            let wants_seat = auto_sit
                || seat_num
                    .map(|n| n >= 1 && n <= max_seats)
                    .unwrap_or(false);
            if wants_seat {
                return Err((
                    boardgame_protocol::ERR_ROOM_STATE,
                    "Match is already in progress; you can watch from the spectator area".to_string(),
                ));
            }
            return Ok((None, build_room_summary(&guard)));
        }

        let target_idx: Option<usize> = if auto_sit {
            if let Some(cur) = old_seat_idx {
                Some(cur)
            } else {
                match guard.seats.iter().position(|s| s.is_none()) {
                    Some(free) => Some(free),
                    None => {
                        return Err((
                            boardgame_protocol::ERR_FULL,
                            format!("All {} seats in Room #{} are occupied", max_seats, guard.room_id),
                        ));
                    }
                }
            }
        } else {
            seat_num.and_then(|n| {
                if n >= 1 && n <= max_seats {
                    Some(n - 1)
                } else {
                    None
                }
            })
        };

        match target_idx {
            Some(dst) => {
                if old_seat_idx == Some(dst) {
                    return Ok((Some(dst + 1), build_room_summary(&guard)));
                }
                if let Some(occ) = &guard.seats[dst] {
                    return Err((
                        boardgame_protocol::ERR_FULL,
                        format!("Seat #{} is already occupied by {}", dst + 1, occ.name),
                    ));
                }

                let handle = if let Some(old) = old_seat_idx {
                    match guard.seats[old].take() {
                        Some(RoomSeat {
                            kind: SeatKind::Human(h),
                            ..
                        }) => h,
                        _ => {
                            return Err((
                                boardgame_protocol::ERR_ROOM_STATE,
                                "Unable to move seat".to_string(),
                            ));
                        }
                    }
                } else {
                    guard.spectators.remove(spec_idx.unwrap()).handle
                };

                guard.seats[dst] = Some(RoomSeat {
                    name: name.to_string(),
                    kind: SeatKind::Human(handle),
                    ready: false,
                    in_game: false,
                    delegate: None,
                });

                let notice = if let Some(old) = old_seat_idx {
                    format!("{name} moved from Seat #{} to Seat #{}.", old + 1, dst + 1)
                } else {
                    format!("{name} sat at Seat #{}.", dst + 1)
                };
                let summary = build_room_summary(&guard);
                broadcast_room(
                    &guard,
                    None,
                    "room.updated",
                    json!({
                        "room": summary,
                        "notice": notice,
                    }),
                );
                Ok((Some(dst + 1), summary))
            }
            None => {
                // Move to spectator area
                if old_seat_idx.is_none() {
                    return Ok((None, build_room_summary(&guard)));
                }
                let old = old_seat_idx.unwrap();
                let handle = match guard.seats[old].take() {
                    Some(RoomSeat {
                        kind: SeatKind::Human(h),
                        ..
                    }) => h,
                    _ => {
                        return Err((
                            boardgame_protocol::ERR_ROOM_STATE,
                            "Unable to stand up from seat".to_string(),
                        ));
                    }
                };
                guard.spectators.push(Spectator {
                    name: name.to_string(),
                    handle,
                });
                let notice = format!(
                    "{name} left Seat #{} and moved to the spectator area.",
                    old + 1
                );
                let summary = build_room_summary(&guard);
                broadcast_room(
                    &guard,
                    None,
                    "room.updated",
                    json!({
                        "room": summary,
                        "notice": notice,
                    }),
                );
                maybe_auto_start_locked(Arc::downgrade(self), &self.compute, &mut guard);
                Ok((None, build_room_summary(&guard)))
            }
        }
    }

    /// Add an AI bot into the first empty seat of a waiting room. Bots are automatically READY.
    pub async fn add_bot(
        self: &Arc<Self>,
        requester_name: &str,
        requester_conn: u64,
        entry: BotCatalogEntry,
        agent: Arc<dyn BotAgent>,
    ) -> Result<(String, Value), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Waiting {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Bots can only be added before the game starts".to_string(),
            ));
        }
        let Some(free_slot) = guard.seats.iter().position(|s| s.is_none()) else {
            return Err((
                boardgame_protocol::ERR_FULL,
                format!("Room #{} has no empty seats", guard.room_id),
            ));
        };

        let existing: Vec<String> = guard
            .seats
            .iter()
            .flatten()
            .map(|s| s.name.clone())
            .collect();
        let bot_name = make_bot_seat_name(&entry.name, &existing);
        let notice = format!(
            "{requester_name} added bot {bot_name} ({}) at Seat #{} of Room #{}.",
            entry.name,
            free_slot + 1,
            guard.room_id
        );

        guard.seats[free_slot] = Some(RoomSeat {
            name: bot_name.clone(),
            kind: SeatKind::Bot {
                agent,
                model: entry.name,
            },
            ready: true,
            in_game: false,
            delegate: None,
        });

        let summary = build_room_summary(&guard);
        broadcast_room(
            &guard,
            Some(requester_conn),
            "room.updated",
            json!({
                "room": summary,
                "notice": notice,
            }),
        );

        // Auto-start only if at least one human is seated and all seated players are ready.
        // If only bots are seated (spectator-only room), wait for a spectator to trigger `ready`/`start`.
        maybe_auto_start_locked(Arc::downgrade(self), &self.compute, &mut guard);
        let latest = build_room_summary(&guard);
        Ok((bot_name, latest))
    }

    /// Remove a bot seat from a waiting room (by exact name, or last bot if omitted).
    pub async fn remove_bot(
        self: &Arc<Self>,
        requester_name: &str,
        requester_conn: u64,
        target_name: Option<&str>,
    ) -> Result<(String, Value), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Waiting {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Bots can only be removed before the game starts".to_string(),
            ));
        }

        let pos = match target_name {
            Some(raw) if !raw.trim().is_empty() => {
                let q = raw.trim().to_lowercase();
                guard
                    .seats
                    .iter()
                    .position(|slot| {
                        slot.as_ref()
                            .map(|s| s.is_bot() && s.name.to_lowercase() == q)
                            .unwrap_or(false)
                    })
                    .ok_or_else(|| {
                        (
                            boardgame_protocol::ERR_NOT_FOUND,
                            format!("No bot named '{raw}' in Room #{}", guard.room_id),
                        )
                    })?
            }
            _ => guard
                .seats
                .iter()
                .rposition(|slot| slot.as_ref().map(RoomSeat::is_bot).unwrap_or(false))
                .ok_or_else(|| {
                    (
                        boardgame_protocol::ERR_NOT_FOUND,
                        format!("No bots in Room #{}", guard.room_id),
                    )
                })?,
        };

        let removed = guard.seats[pos].take().unwrap();
        let notice = format!(
            "{requester_name} removed bot {} from Seat #{} of Room #{}.",
            removed.name,
            pos + 1,
            guard.room_id
        );
        let summary = build_room_summary(&guard);
        broadcast_room(
            &guard,
            Some(requester_conn),
            "room.updated",
            json!({
                "room": summary,
                "notice": notice,
            }),
        );
        Ok((removed.name, summary))
    }

    /// Remove a human player (from either spectator area or a seat, waiting or mid-game).
    /// Cleans up all bots if no humans remain anywhere in the room (neither seated nor spectating).
    pub async fn remove_player(self: &Arc<Self>, name: &str, reason: &str) {
        let mut guard = self.inner.lock().await;

        let was_spectator = if let Some(sp_idx) = guard.find_spectator_index(name) {
            guard.spectators.remove(sp_idx);
            true
        } else if let Some(seat_idx) = guard.find_seat_index(name) {
            guard.seats[seat_idx] = None;
            false
        } else {
            return;
        };

        // If no human players remain in the room (neither seated nor spectating), reset room
        if !guard.has_any_human() {
            cancel_timer_locked(&mut guard);
            cancel_bot_task_locked(&mut guard);
            guard.status = RoomStatus::Waiting;
            guard.active_match = None;
            guard.recent_events.clear();
            for slot in &mut guard.seats {
                *slot = None;
            }
            guard.spectators.clear();
            return;
        }

        if was_spectator {
            let notice = format!("{name} (spectator) {reason} Room #{}.", guard.room_id);
            let summary = build_room_summary(&guard);
            broadcast_room(
                &guard,
                None,
                "room.updated",
                json!({
                    "room": summary,
                    "notice": notice,
                }),
            );
            return;
        }

        if guard.status == RoomStatus::Playing {
            cancel_bot_task_locked(&mut guard);
            let outcome = guard.active_match.as_mut().map(|game| {
                let events = game.remove_player(name);
                let is_over = game.is_over();
                (events, is_over)
            });
            if let Some((events, is_over)) = outcome {
                record_events_locked(&mut guard.recent_events, &events);
                if is_over {
                    finish_game_locked(&mut guard, events);
                } else {
                    broadcast_game_views_locked(&guard, &events);
                    arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
                    maybe_trigger_bot_locked(Arc::downgrade(self), &self.compute, &mut guard);
                }
            }
        } else {
            let notice = format!("{name} {reason} Room #{}.", guard.room_id);
            let summary = build_room_summary(&guard);
            broadcast_room(
                &guard,
                None,
                "room.updated",
                json!({
                    "room": summary,
                    "notice": notice,
                }),
            );
            maybe_auto_start_locked(Arc::downgrade(self), &self.compute, &mut guard);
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
        broadcast_room(
            &guard,
            Some(actor_conn),
            "room.updated",
            json!({
                "room": summary,
                "notice": format!("{actor_name} updated room settings: {}.", changes_desc.join(", ")),
            }),
        );
        Ok((normalized, summary))
    }

    /// Toggle ready status for a seated human player; auto-starts when ready.
    /// If called by a spectator when only bots (`>= min_players`) are seated, starts the bot match!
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

        if let Some(idx) = guard.find_seat_index(name) {
            let seat = guard.seats[idx].as_mut().unwrap();
            seat.ready = !seat.ready;
            let is_ready = seat.ready;
            let word = if is_ready { "READY" } else { "NOT READY" };

            let summary = build_room_summary(&guard);
            broadcast_room(
                &guard,
                None,
                "room.updated",
                json!({
                    "room": summary,
                    "notice": format!("{name} is now {word}."),
                }),
            );

            maybe_auto_start_locked(Arc::downgrade(self), &self.compute, &mut guard);
            let latest = build_room_summary(&guard);
            return Ok((is_ready, latest));
        }

        if guard.find_spectator_index(name).is_some() {
            // Allow spectators to launch an all-bot exhibition match when >= min_players bots are seated
            let seated = guard.seated_count();
            if !guard.has_seated_human() && seated >= guard.factory.min_players() {
                start_match_locked(Arc::downgrade(self), &self.compute, &mut guard);
                let latest = build_room_summary(&guard);
                return Ok((true, latest));
            }
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                format!(
                    "You are in the spectator area. Pick a seat first with 'cd 1..{}' before readying up (or add 2+ bots to start a bot match).",
                    guard.seats.len()
                ),
            ));
        }

        Err((
            boardgame_protocol::ERR_ROOM_STATE,
            "You are not in this room".to_string(),
        ))
    }

    /// Apply a human player's game action while holding ONLY this room's Mutex.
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

        let Some(seat_idx) = guard.find_seat_index(name) else {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "You are spectating this match and cannot make moves".to_string(),
            ));
        };

        if let Some(d) = guard.seats[seat_idx]
            .as_ref()
            .and_then(|s| s.delegate.as_ref())
        {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                format!(
                    "Auto-play is active (delegated to '{}'). Run 'auto off' to resume manual control.",
                    d.model
                ),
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
        record_events_locked(&mut guard.recent_events, &events);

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
            maybe_trigger_bot_locked(Arc::downgrade(self), &self.compute, &mut guard);
        }

        Ok(events)
    }

    /// Enable or disable live in-match bot delegation (auto-play) for a seated human player.
    pub async fn set_delegate(
        self: &Arc<Self>,
        player_name: &str,
        target: Option<(String, Arc<dyn BotAgent>)>,
    ) -> Result<(Option<String>, Value), (&'static str, String)> {
        let mut guard = self.inner.lock().await;
        if guard.status != RoomStatus::Playing {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Auto-play delegation can only be toggled during an active match".to_string(),
            ));
        }

        let Some(seat_idx) = guard.find_seat_index(player_name) else {
            return Err((
                boardgame_protocol::ERR_ROOM_STATE,
                "Auto-play delegation is only available to seated players (you are spectating)"
                    .to_string(),
            ));
        };

        let seat = guard.seats[seat_idx].as_mut().unwrap();
        if !seat.is_human() {
            return Err((
                boardgame_protocol::ERR_NOT_FOUND,
                "You are not seated in this room".to_string(),
            ));
        }

        let (model_opt, notice) = match target {
            Some((model, agent)) => {
                seat.delegate = Some(DelegatedBot {
                    agent,
                    model: model.clone(),
                });
                let n = format!("{player_name} enabled auto-play (delegated to {model}).");
                (Some(model), n)
            }
            None => {
                seat.delegate = None;
                let n = format!("{player_name} disabled auto-play (manual control resumed).");
                (None, n)
            }
        };

        let summary = build_room_summary(&guard);
        broadcast_room(
            &guard,
            None,
            "room.updated",
            json!({
                "room": summary,
                "notice": notice,
            }),
        );

        let is_my_turn = guard
            .active_match
            .as_ref()
            .and_then(|g| g.current_actors().into_iter().next())
            .map(|actor| actor == player_name)
            .unwrap_or(false);

        if is_my_turn {
            if model_opt.is_some() {
                maybe_trigger_bot_locked(Arc::downgrade(self), &self.compute, &mut guard);
            } else {
                cancel_bot_task_locked(&mut guard);
                arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
            }
        }

        Ok((model_opt, summary))
    }

    /// Phase 3 of lock-free bot scheduling: re-lock room, verify generation, commit action.
    async fn commit_bot_decision(
        self: &Arc<Self>,
        expected_gen: u64,
        bot_name: String,
        decision: BotDecision,
    ) {
        let mut guard = self.inner.lock().await;
        if guard.bot_gen != expected_gen || guard.status != RoomStatus::Playing {
            return;
        }

        if let Some(msg) = decision.warn_log {
            warn!("[Room #{} | {}] {msg}", guard.room_id, guard.factory.name());
        }

        if let Some(notice) = decision.fallback_notice {
            broadcast_room(
                &guard,
                None,
                "chat.message",
                json!({
                    "scope": format!("room#{}", guard.room_id),
                    "from": "SERVER",
                    "message": notice,
                }),
            );
        }

        let room_id = guard.room_id;
        let game_name = guard.factory.name();
        let events = {
            let Some(game) = guard.active_match.as_mut() else {
                return;
            };
            match game
                .apply_action(&bot_name, decision.action, &self.compute)
                .await
            {
                Ok(evts) => evts,
                Err(err) => {
                    warn!(
                        "[Room #{room_id} | {game_name}] Bot '{}' action rejected ({err}); applying first legal fallback",
                        bot_name
                    );
                    let fallback = game
                        .legal_actions(&bot_name)
                        .into_iter()
                        .next()
                        .map(|la| la.action)
                        .unwrap_or_else(|| json!({"type": "pass"}));
                    game.apply_action(&bot_name, fallback, &self.compute)
                        .await
                        .unwrap_or_default()
                }
            }
        };
        record_events_locked(&mut guard.recent_events, &events);

        if let Some(chat_msg) = decision.chat {
            broadcast_room(
                &guard,
                None,
                "chat.message",
                json!({
                    "scope": format!("room#{}", guard.room_id),
                    "from": bot_name,
                    "message": chat_msg,
                }),
            );
        }

        let over = guard
            .active_match
            .as_ref()
            .map(|g| g.is_over())
            .unwrap_or(false);
        if over {
            finish_game_locked(&mut guard, events);
        } else {
            broadcast_game_views_locked(&guard, &events);
            arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
            maybe_trigger_bot_locked(Arc::downgrade(self), &self.compute, &mut guard);
        }
    }

    pub async fn broadcast_chat(&self, from: &str, message: &str) {
        let guard = self.inner.lock().await;
        broadcast_room(
            &guard,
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
        cancel_bot_task_locked(&mut guard);
        guard.active_match = None;
        guard.status = RoomStatus::Waiting;
        for slot in &mut guard.seats {
            *slot = None;
        }
        guard.spectators.clear();
        guard.recent_events.clear();
    }

    async fn on_turn_timeout(self: &Arc<Self>, expected_gen: u64, actor: String) {
        let mut guard = self.inner.lock().await;
        if guard.timer_gen != expected_gen || guard.status != RoomStatus::Playing {
            return;
        }
        cancel_bot_task_locked(&mut guard);
        let outcome = guard.active_match.as_mut().map(|game| {
            let events = game.handle_timeout(&actor);
            let is_over = game.is_over();
            (events, is_over)
        });
        let Some((events, is_over)) = outcome else {
            return;
        };
        record_events_locked(&mut guard.recent_events, &events);
        if is_over {
            finish_game_locked(&mut guard, events);
        } else {
            broadcast_game_views_locked(&guard, &events);
            arm_turn_timer_locked(Arc::downgrade(self), &mut guard);
            maybe_trigger_bot_locked(Arc::downgrade(self), &self.compute, &mut guard);
        }
    }
}

// ----------------------------------------------------------------------
// Internal helpers (always called while holding RoomInner lock)
// ----------------------------------------------------------------------

fn record_events_locked(buf: &mut VecDeque<String>, events: &[DomainEvent]) {
    for ev in events {
        if !ev.message.is_empty() {
            if buf.len() >= MAX_RECENT_EVENTS {
                buf.pop_front();
            }
            buf.push_back(ev.message.clone());
        }
    }
}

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

    let mut players: Vec<Value> = Vec::new();
    let mut seats_view: Vec<Value> = Vec::with_capacity(inner.seats.len());
    for (idx, slot) in inner.seats.iter().enumerate() {
        let seat_num = idx + 1;
        if let Some(s) = slot {
            let ps = s.to_summary(inner.room_id, seat_num);
            players.push(ps.clone());
            seats_view.push(json!({
                "seat": seat_num,
                "occupant": ps,
            }));
        } else {
            seats_view.push(json!({
                "seat": seat_num,
                "occupant": Value::Null,
            }));
        }
    }

    let spectators: Vec<Value> = inner
        .spectators
        .iter()
        .map(|sp| {
            json!({
                "name": sp.name,
                "status": "SPECTATING",
                "room_id": inner.room_id,
            })
        })
        .collect();

    json!({
        "room_id": inner.room_id,
        "game": inner.factory.name(),
        "status": inner.status.as_str(),
        "player_count": players.len(),
        "spectator_count": spectators.len(),
        "min_players": inner.factory.min_players(),
        "max_players": inner.factory.max_players(),
        "config": inner.config,
        "config_help": cfg_help,
        "players": players,
        "seats": seats_view,
        "spectators": spectators,
    })
}

fn broadcast_room(inner: &RoomInner, exclude_conn: Option<u64>, event: &str, data: Value) {
    for seat in inner.seats.iter().flatten() {
        if let SeatKind::Human(handle) = &seat.kind {
            if Some(handle.conn_id) == exclude_conn {
                continue;
            }
            let _ = handle.push(event, data.clone());
        }
    }
    for spec in &inner.spectators {
        if Some(spec.handle.conn_id) == exclude_conn {
            continue;
        }
        let _ = spec.handle.push(event, data.clone());
    }
}

fn maybe_auto_start_locked(weak_room: Weak<Room>, compute: &ComputePool, inner: &mut RoomInner) {
    if inner.status != RoomStatus::Waiting {
        return;
    }
    if inner.seated_count() < inner.factory.min_players() {
        return;
    }
    if !inner.has_seated_human() {
        return;
    }
    if !inner.seats.iter().flatten().all(|s| s.ready) {
        return;
    }
    start_match_locked(weak_room, compute, inner);
}

fn start_match_locked(weak_room: Weak<Room>, compute: &ComputePool, inner: &mut RoomInner) {
    if inner.status != RoomStatus::Waiting {
        return;
    }
    let player_ids: Vec<String> = inner
        .seats
        .iter()
        .flatten()
        .map(|s| s.name.clone())
        .collect();
    if player_ids.len() < inner.factory.min_players() {
        return;
    }
    let Ok(game) = inner.factory.create_match(&player_ids, None, &inner.config) else {
        return;
    };
    let turn_order = game.player_order();
    inner.active_match = Some(game);
    inner.status = RoomStatus::Playing;
    inner.recent_events.clear();
    for seat in inner.seats.iter_mut().flatten() {
        seat.in_game = true;
    }

    let timeout = current_turn_timeout(inner);
    info!(
        "[Room #{} | {}] Started with {:?} ({} spectator(s), config={:?})",
        inner.room_id,
        inner.factory.name(),
        player_ids,
        inner.spectators.len(),
        inner.config
    );

    broadcast_room(
        inner,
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
    record_events_locked(&mut inner.recent_events, std::slice::from_ref(&start_event));
    broadcast_game_views_locked(inner, &[start_event]);
    arm_turn_timer_locked(weak_room.clone(), inner);
    maybe_trigger_bot_locked(weak_room, compute, inner);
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

    for seat in inner.seats.iter().flatten() {
        if let SeatKind::Human(handle) = &seat.kind {
            let view = game.get_view(Some(&seat.name));
            let _ = handle.push(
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

    if !inner.spectators.is_empty() {
        let spec_view = game.get_view(None);
        let payload = json!({
            "room_id": inner.room_id,
            "game": inner.factory.name(),
            "view": spec_view,
            "events": serialized_events,
            "turn_timeout_sec": timeout,
        });
        for spec in &inner.spectators {
            let _ = spec.handle.push("game.state", payload.clone());
        }
    }
}

fn finish_game_locked(inner: &mut RoomInner, events: Vec<DomainEvent>) {
    cancel_timer_locked(inner);
    cancel_bot_task_locked(inner);
    broadcast_game_views_locked(inner, &events);
    let result = inner
        .active_match
        .as_ref()
        .and_then(|g| g.get_result())
        .unwrap_or_else(|| json!({}));

    broadcast_room(
        inner,
        None,
        "game.ended",
        json!({
            "room_id": inner.room_id,
            "game": inner.factory.name(),
            "result": result,
        }),
    );
    info!(
        "[Room #{} | {}] Match ended: {}",
        inner.room_id,
        inner.factory.name(),
        result
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    );

    inner.status = RoomStatus::Waiting;
    inner.active_match = None;
    inner.recent_events.clear();
    for seat in inner.seats.iter_mut().flatten() {
        seat.in_game = false;
        seat.delegate = None;
        seat.ready = seat.is_bot();
    }

    let summary = build_room_summary(inner);
    broadcast_room(
        inner,
        None,
        "room.updated",
        json!({
            "room": summary,
            "notice": "Match finished. Type 'ready' to play again, 'cd 1-4' to switch seats, or 'leave' to return to lobby.",
        }),
    );
}

fn cancel_timer_locked(inner: &mut RoomInner) {
    inner.timer_gen = inner.timer_gen.wrapping_add(1);
    if let Some(handle) = inner.timer_task.take() {
        handle.abort();
    }
}

fn cancel_bot_task_locked(inner: &mut RoomInner) {
    inner.bot_gen = inner.bot_gen.wrapping_add(1);
    if let Some(handle) = inner.bot_task.take() {
        handle.abort();
    }
}

/// Phase 1 + Phase 2 of lock-free bot dispatch: extract context under lock, spawn decision off-lock.
fn maybe_trigger_bot_locked(weak_room: Weak<Room>, compute: &ComputePool, inner: &mut RoomInner) {
    cancel_bot_task_locked(inner);
    if inner.status != RoomStatus::Playing {
        return;
    }
    let Some(game) = inner.active_match.as_ref() else {
        return;
    };
    if game.is_over() {
        return;
    }
    let Some(actor) = game.current_actors().into_iter().next() else {
        return;
    };

    let Some(agent) = inner.seats.iter().flatten().find_map(|s| {
        if s.name == actor {
            s.active_bot_agent()
        } else {
            None
        }
    }) else {
        return;
    };

    let legal_actions = game.legal_actions(&actor);
    let heuristic_choice = game.heuristic_pick(&actor, &legal_actions);
    let match_snapshot = if agent.needs_match_snapshot() {
        game.clone_box().map(Arc::from)
    } else {
        None
    };
    let ctx = BotTurnContext {
        bot_name: actor.clone(),
        game_name: inner.factory.name().to_string(),
        rules_prompt: game.bot_rules_prompt(),
        board_summary: game.bot_prompt_summary(&actor),
        legal_actions,
        heuristic_choice,
        recent_events: inner.recent_events.iter().cloned().collect(),
        match_snapshot,
    };
    let expected_gen = inner.bot_gen;
    let pool = compute.clone();

    inner.bot_task = Some(tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let decision = agent.decide(ctx, &pool).await;
        if let Some(room) = weak_room.upgrade() {
            room.commit_bot_decision(expected_gen, actor, decision).await;
        }
    }));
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
    let actor_handle = inner.seats.iter().flatten().find_map(|s| {
        if s.name == actor
            && let SeatKind::Human(h) = &s.kind
        {
            return Some(h.clone());
        }
        None
    });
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
