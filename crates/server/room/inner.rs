//! Internal synchronous room state machine guarded by `Room`'s per-room `Mutex`:
//! seats, spectators, match start/step/finish, broadcast, and lock-free bot/timer scheduling.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;

use boardgame_engine::{DomainEvent, GameFactory, GameMatch};
use serde_json::{Value, json};
use tokio::task::JoinHandle;
use tracing::info;

use crate::bot::{BotAgent, BotTurnContext};
use crate::compute::ComputePool;
use crate::session::ClientHandle;

use super::Room;
use super::summary::{RoomStatus, RoomSummary, SeatSlotSummary, SeatSummary, SpectatorSummary};

pub(super) const MAX_RECENT_EVENTS: usize = 6;

#[derive(Clone)]
pub(super) struct DelegatedBot {
    pub(super) agent: Arc<dyn BotAgent>,
    pub(super) model: String,
}

#[derive(Clone)]
pub(super) enum SeatKind {
    Human {
        /// `None` while the human is temporarily disconnected inside the reconnect grace window.
        handle: Option<ClientHandle>,
    },
    Bot {
        agent: Arc<dyn BotAgent>,
        model: String,
    },
}

#[derive(Clone)]
pub(super) struct RoomSeat {
    pub(super) name: String,
    pub(super) kind: SeatKind,
    pub(super) ready: bool,
    pub(super) in_game: bool,
    pub(super) delegate: Option<DelegatedBot>,
}

#[derive(Clone)]
pub(super) struct Spectator {
    pub(super) name: String,
    pub(super) handle: ClientHandle,
}

impl RoomSeat {
    pub(super) fn is_human(&self) -> bool {
        matches!(self.kind, SeatKind::Human { .. })
    }

    pub(super) fn is_disconnected(&self) -> bool {
        matches!(self.kind, SeatKind::Human { handle: None })
    }

    pub(super) fn is_bot(&self) -> bool {
        matches!(self.kind, SeatKind::Bot { .. })
    }

    pub(super) fn active_bot_agent(&self) -> Option<Arc<dyn BotAgent>> {
        match &self.kind {
            SeatKind::Bot { agent, .. } => Some(agent.clone()),
            SeatKind::Human { .. } => self.delegate.as_ref().map(|d| d.agent.clone()),
        }
    }

    pub(super) fn to_summary(&self, room_id: u32, seat: usize) -> SeatSummary {
        let status = if self.in_game {
            "PLAYING"
        } else if self.ready {
            "READY"
        } else {
            "IN_ROOM"
        };
        let bot_model = match &self.kind {
            SeatKind::Bot { model, .. } => Some(model.clone()),
            SeatKind::Human { .. } => None,
        };
        SeatSummary {
            seat,
            name: self.name.clone(),
            status,
            room_id,
            ready: self.ready,
            is_bot: self.is_bot(),
            disconnected: self.is_disconnected(),
            bot_model,
            delegate_model: self.delegate.as_ref().map(|d| d.model.clone()),
        }
    }
}

pub(super) struct RoomInner {
    pub(super) room_id: u32,
    pub(super) factory: Arc<dyn GameFactory>,
    pub(super) config: BTreeMap<String, Value>,
    pub(super) status: RoomStatus,
    pub(super) seats: Vec<Option<RoomSeat>>,
    pub(super) spectators: Vec<Spectator>,
    pub(super) active_match: Option<Box<dyn GameMatch>>,
    pub(super) recent_events: VecDeque<String>,
    pub(super) next_task_gen: u64,
    pub(super) timer_tasks: HashMap<String, (u64, JoinHandle<()>)>,
    pub(super) bot_tasks: HashMap<String, (u64, JoinHandle<()>)>,
    pub(super) retired: bool,
    pub(super) summary_cache: Arc<RwLock<Arc<RoomSummary>>>,
}

impl RoomInner {
    pub(super) fn seated_count(&self) -> usize {
        self.seats.iter().filter(|s| s.is_some()).count()
    }

    pub(super) fn has_any_human(&self) -> bool {
        !self.spectators.is_empty() || self.has_seated_human()
    }

    pub(super) fn has_seated_human(&self) -> bool {
        self.seats.iter().flatten().any(RoomSeat::is_human)
    }

    pub(super) fn find_seat(&self, name: &str) -> Option<usize> {
        self.seats
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|s| s.name == name))
    }

    pub(super) fn find_spectator(&self, name: &str) -> Option<usize> {
        self.spectators.iter().position(|sp| sp.name == name)
    }

    pub(super) fn turn_timeout(&self) -> u64 {
        self.config
            .get("turn_timeout")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    }

    pub(super) fn build_summary(&self) -> RoomSummary {
        let mut config_help = self.factory.config_help();
        config_help.insert(
            "turn_timeout".to_string(),
            "Turn time limit in seconds (0 or 'off' = unlimited, default: 0)".to_string(),
        );

        let mut players = Vec::new();
        let mut seats = Vec::with_capacity(self.seats.len());
        for (idx, slot) in self.seats.iter().enumerate() {
            let occupant = slot.as_ref().map(|s| {
                let ps = s.to_summary(self.room_id, idx + 1);
                players.push(ps.clone());
                ps
            });
            seats.push(SeatSlotSummary {
                seat: idx + 1,
                occupant,
            });
        }

        let spectators: Vec<SpectatorSummary> = self
            .spectators
            .iter()
            .map(|sp| SpectatorSummary {
                name: sp.name.clone(),
                status: "SPECTATING",
                room_id: self.room_id,
            })
            .collect();

        RoomSummary {
            room_id: self.room_id,
            game: self.factory.name(),
            status: self.status.as_str(),
            player_count: players.len(),
            spectator_count: spectators.len(),
            min_players: self.factory.min_players(),
            max_players: self.factory.max_players(),
            config: self.config.clone(),
            config_help,
            players,
            seats,
            spectators,
        }
    }

    pub(super) fn summary_json(&self) -> Value {
        serde_json::to_value(self.build_summary()).unwrap_or_else(|_| json!({}))
    }

    /// Publish an immutable `Arc<RoomSummary>` snapshot for lock-free lobby reads.
    pub(super) fn sync_summary_cache(&self) {
        let summary = Arc::new(self.build_summary());
        let mut guard = self
            .summary_cache
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = summary;
    }

    pub(super) fn broadcast(&self, exclude_conn: Option<u64>, event: &str, data: Value) {
        let human_handles = self
            .seats
            .iter()
            .flatten()
            .filter_map(|s| match &s.kind {
                SeatKind::Human { handle: Some(h) } => Some(h),
                SeatKind::Human { handle: None } | SeatKind::Bot { .. } => None,
            })
            .chain(self.spectators.iter().map(|sp| &sp.handle));

        for handle in human_handles {
            if Some(handle.conn_id) != exclude_conn {
                let _ = handle.push(event, data.clone());
            }
        }
    }

    pub(super) fn broadcast_updated(
        &self,
        exclude_conn: Option<u64>,
        notice: impl Into<String>,
    ) -> Value {
        self.sync_summary_cache();
        let summary = self.summary_json();
        self.broadcast(
            exclude_conn,
            "room.updated",
            json!({ "room": summary, "notice": notice.into() }),
        );
        summary
    }

    pub(super) fn record_events(&mut self, events: &[DomainEvent]) {
        for ev in events {
            if !ev.message.is_empty() {
                if self.recent_events.len() >= MAX_RECENT_EVENTS {
                    self.recent_events.pop_front();
                }
                self.recent_events.push_back(ev.message.clone());
            }
        }
    }

    fn alloc_gen(&mut self) -> u64 {
        self.next_task_gen = self.next_task_gen.wrapping_add(1);
        self.next_task_gen
    }

    pub(super) fn cancel_all_timers(&mut self) {
        for (_, (_, h)) in self.timer_tasks.drain() {
            h.abort();
        }
    }

    pub(super) fn cancel_all_bots(&mut self) {
        for (_, (_, h)) in self.bot_tasks.drain() {
            h.abort();
        }
    }

    pub(super) fn cancel_actor_timer(&mut self, actor: &str) {
        if let Some((_, h)) = self.timer_tasks.remove(actor) {
            h.abort();
        }
    }

    pub(super) fn cancel_actor_bot(&mut self, actor: &str) {
        if let Some((_, h)) = self.bot_tasks.remove(actor) {
            h.abort();
        }
    }

    pub(super) fn cancel_actor_tasks(&mut self, actor: &str) {
        self.cancel_actor_timer(actor);
        self.cancel_actor_bot(actor);
    }

    pub(super) fn reset_empty(&mut self) {
        self.cancel_all_timers();
        self.cancel_all_bots();
        self.status = RoomStatus::Waiting;
        self.active_match = None;
        self.recent_events.clear();
        self.seats.fill(None);
        self.spectators.clear();
        self.sync_summary_cache();
    }

    pub(super) fn maybe_auto_start(&mut self, room: &Arc<Room>) {
        if self.status == RoomStatus::Waiting
            && self.seated_count() >= self.factory.min_players()
            && self.has_seated_human()
            && self.seats.iter().flatten().all(|s| s.ready)
        {
            self.start_match(room);
        }
    }

    pub(super) fn start_match(&mut self, room: &Arc<Room>) {
        if self.status != RoomStatus::Waiting {
            return;
        }
        let player_ids: Vec<String> = self.seats.iter().flatten().map(|s| s.name.clone()).collect();
        if player_ids.len() < self.factory.min_players() {
            return;
        }
        let Ok(game) = self.factory.create_match(&player_ids, None, &self.config) else {
            return;
        };
        let turn_order = game.player_order();
        self.active_match = Some(game);
        self.status = RoomStatus::Playing;
        self.recent_events.clear();
        for seat in self.seats.iter_mut().flatten() {
            seat.in_game = true;
            if let SeatKind::Bot { agent, .. } = &seat.kind {
                agent.reset_match_state();
            }
        }
        self.sync_summary_cache();

        let timeout = self.turn_timeout();
        info!(
            "[Room #{} | {}] Started with {:?} ({} spectator(s), config={:?})",
            self.room_id,
            self.factory.name(),
            player_ids,
            self.spectators.len(),
            self.config
        );

        let rules_prompt = self
            .active_match
            .as_ref()
            .map(|g| g.bot_rules_prompt())
            .unwrap_or_default();
        self.broadcast(
            None,
            "game.started",
            json!({
                "room_id": self.room_id,
                "game": self.factory.name(),
                "players": player_ids,
                "turn_timeout_sec": timeout,
                "config": self.config,
                "rules_prompt": rules_prompt,
            }),
        );

        let start_event = DomainEvent::new(
            "game_started",
            format!("{} started! Turn order: {}.", self.factory.name(), turn_order.join(", ")),
        );
        self.cancel_all_timers();
        self.cancel_all_bots();
        self.record_events(std::slice::from_ref(&start_event));
        self.broadcast_game_views(&[start_event]);
        self.sync_timers(Arc::downgrade(room));
        self.sync_bots(Arc::downgrade(room), &room.compute);
    }

    /// Unified post-step transition shared by human moves, bot moves, timeouts, and forfeits.
    pub(super) fn after_match_step(&mut self, room: &Arc<Room>, events: Vec<DomainEvent>) {
        self.record_events(&events);
        let over = self.active_match.as_ref().is_some_and(|g| g.is_over());
        if over {
            self.finish_match(events);
        } else {
            self.broadcast_game_views(&events);
            self.sync_timers(Arc::downgrade(room));
            self.sync_bots(Arc::downgrade(room), &room.compute);
        }
    }

    pub(super) fn build_game_state_payload(
        &self,
        viewer_name: Option<&str>,
        serialized_events: &[Value],
        include_rules_prompt: bool,
    ) -> Option<Value> {
        let game = self.active_match.as_ref()?;
        let current_actors = game.current_actors();
        let legal_actions = match viewer_name {
            Some(name)
                if !game.is_over() && current_actors.iter().any(|actor| actor == name) =>
            {
                game.legal_actions(name)
            }
            _ => Vec::new(),
        };
        let mut payload = json!({
            "room_id": self.room_id,
            "game": self.factory.name(),
            "view": game.get_view(viewer_name),
            "current_actors": current_actors,
            "legal_actions": legal_actions,
            "events": serialized_events,
            "turn_timeout_sec": self.turn_timeout(),
        });
        if include_rules_prompt
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert("rules_prompt".to_string(), json!(game.bot_rules_prompt()));
        }
        Some(payload)
    }

    fn broadcast_game_views(&self, events: &[DomainEvent]) {
        if self.active_match.is_none() {
            return;
        }
        let serialized_events: Vec<Value> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap_or_else(|_| json!({})))
            .collect();

        for seat in self.seats.iter().flatten() {
            if let SeatKind::Human { handle: Some(handle) } = &seat.kind
                && let Some(payload) =
                    self.build_game_state_payload(Some(&seat.name), &serialized_events, false)
            {
                let _ = handle.push("game.state", payload);
            }
        }

        if !self.spectators.is_empty()
            && let Some(payload) = self.build_game_state_payload(None, &serialized_events, false)
        {
            for spec in &self.spectators {
                let _ = spec.handle.push("game.state", payload.clone());
            }
        }
    }

    fn finish_match(&mut self, events: Vec<DomainEvent>) {
        self.cancel_all_timers();
        self.cancel_all_bots();
        self.broadcast_game_views(&events);
        let result = self
            .active_match
            .as_ref()
            .and_then(|g| g.get_result())
            .unwrap_or_else(|| json!({}));

        self.broadcast(
            None,
            "game.ended",
            json!({
                "room_id": self.room_id,
                "game": self.factory.name(),
                "result": result,
            }),
        );
        info!(
            "[Room #{} | {}] Match ended: {}",
            self.room_id,
            self.factory.name(),
            result.get("summary").and_then(|v| v.as_str()).unwrap_or("")
        );

        self.status = RoomStatus::Waiting;
        self.active_match = None;
        self.recent_events.clear();
        for seat in self.seats.iter_mut().flatten() {
            seat.in_game = false;
            seat.delegate = None;
            seat.ready = seat.is_bot();
            if let SeatKind::Bot { agent, .. } = &seat.kind {
                agent.reset_match_state();
            }
        }
        self.broadcast_updated(
            None,
            format!(
                "Match finished. Type 'ready' to play again, 'cd 1-{}' to switch seats, or 'leave' to return to lobby.",
                self.seats.len()
            ),
        );
    }

    /// Reconcile per-actor bot tasks against `GameMatch::current_actors()`.
    ///
    /// Supports both sequential (1 actor) and simultaneous-action (N actors) games:
    /// - Aborts tasks for actors no longer in `current_actors()` or whose bot/delegation was removed.
    /// - Preserves in-flight bot tasks for actors still waiting in the same simultaneous turn.
    /// - Spawns lock-free off-room tasks for newly eligible bot/delegated actors.
    pub(super) fn sync_bots(&mut self, weak_room: Weak<Room>, compute: &ComputePool) {
        if self.status != RoomStatus::Playing {
            self.cancel_all_bots();
            return;
        }
        let Some(actors) = self
            .active_match
            .as_ref()
            .filter(|g| !g.is_over())
            .map(|g| g.current_actors())
        else {
            self.cancel_all_bots();
            return;
        };

        let active_set: HashSet<&str> = actors.iter().map(String::as_str).collect();
        let mut stale: Vec<String> = Vec::new();
        for actor in self.bot_tasks.keys() {
            let still_bot = active_set.contains(actor.as_str())
                && self
                    .seats
                    .iter()
                    .flatten()
                    .find(|s| s.name == *actor)
                    .and_then(RoomSeat::active_bot_agent)
                    .is_some();
            if !still_bot {
                stale.push(actor.clone());
            }
        }
        for actor in stale {
            self.cancel_actor_bot(&actor);
        }

        let Some(game) = self.active_match.as_ref() else {
            return;
        };

        let mut to_spawn: Vec<(String, Arc<dyn BotAgent>, BotTurnContext)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let recent_events: Vec<String> = self.recent_events.iter().cloned().collect();
        let game_name = self.factory.name().to_string();

        for actor in actors {
            if !seen.insert(actor.clone()) || self.bot_tasks.contains_key(&actor) {
                continue;
            }
            let Some(agent) = self
                .seats
                .iter()
                .flatten()
                .find(|s| s.name == actor)
                .and_then(RoomSeat::active_bot_agent)
            else {
                continue;
            };

            let legal_actions = game.legal_actions(&actor);
            let heuristic_choice = game.heuristic_pick(&actor, &legal_actions);
            let (rules_prompt, board_summary) = if agent.needs_prompt() {
                (game.bot_rules_prompt(), game.bot_prompt_summary(&actor))
            } else {
                (String::new(), String::new())
            };
            let neural_state = if agent.needs_neural_state() {
                game.neural_state()
            } else {
                None
            };

            let ctx = BotTurnContext {
                bot_name: actor.clone(),
                game_name: game_name.clone(),
                rules_prompt,
                board_summary,
                legal_actions,
                heuristic_choice,
                recent_events: recent_events.clone(),
                neural_state,
            };
            to_spawn.push((actor, agent, ctx));
        }

        for (actor, agent, ctx) in to_spawn {
            let expected_gen = self.alloc_gen();
            let pool = compute.clone();
            let weak = weak_room.clone();
            let actor_key = actor.clone();
            let handle = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(200)).await;
                let decision = agent.decide(ctx, &pool).await;
                if let Some(room) = weak.upgrade() {
                    room.commit_bot_decision(expected_gen, actor, decision).await;
                }
            });
            self.bot_tasks.insert(actor_key, (expected_gen, handle));
        }
    }

    /// Reconcile independent per-actor turn timers against `GameMatch::current_actors()`.
    ///
    /// Other pending simultaneous actors keep their original countdown undisturbed when one actor submits.
    pub(super) fn sync_timers(&mut self, weak_room: Weak<Room>) {
        let timeout = self.turn_timeout();
        if self.status != RoomStatus::Playing || timeout == 0 {
            self.cancel_all_timers();
            return;
        }
        let Some(actors) = self
            .active_match
            .as_ref()
            .filter(|g| !g.is_over())
            .map(|g| g.current_actors())
        else {
            self.cancel_all_timers();
            return;
        };

        let active_set: HashSet<&str> = actors.iter().map(String::as_str).collect();
        let stale: Vec<String> = self
            .timer_tasks
            .keys()
            .filter(|a| !active_set.contains(a.as_str()))
            .cloned()
            .collect();
        for actor in stale {
            self.cancel_actor_timer(&actor);
        }

        let mut seen: HashSet<String> = HashSet::new();
        for actor in actors {
            if !seen.insert(actor.clone()) || self.timer_tasks.contains_key(&actor) {
                continue;
            }
            let actor_handle = self.seats.iter().flatten().find_map(|s| match &s.kind {
                SeatKind::Human { handle: Some(h) } if s.name == actor => Some(h.clone()),
                _ => None,
            });
            let expected_gen = self.alloc_gen();
            let weak = weak_room.clone();
            let actor_key = actor.clone();
            let handle = tokio::spawn(async move {
                if timeout > 15 {
                    tokio::time::sleep(Duration::from_secs(timeout - 10)).await;
                    if let Some(h) = actor_handle {
                        let _ = h.push("game.timer_warning", json!({"seconds_left": 10}));
                    }
                    tokio::time::sleep(Duration::from_secs(10)).await;
                } else {
                    tokio::time::sleep(Duration::from_secs(timeout)).await;
                }
                if let Some(room) = weak.upgrade() {
                    room.on_turn_timeout(expected_gen, actor).await;
                }
            });
            self.timer_tasks.insert(actor_key, (expected_gen, handle));
        }
    }
}
