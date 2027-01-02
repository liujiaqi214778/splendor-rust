//! Per-room isolated async state machine (Tokio Mutex per room):
//! fixed numbered seats (1..=max_players), spectator area, live bot delegation,
//! generation-guarded turn timers, and two-phase lock-free BotAgent dispatch.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;

use boardgame_engine::{DomainEvent, GameFactory, GameMatch, RuleError};
use boardgame_protocol::{ERR_FULL, ERR_INVALID_REQ, ERR_NOT_FOUND, ERR_ROOM_STATE, ERR_RULE};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::bot::{BotAgent, BotCatalogEntry, BotDecision, BotTurnContext, make_bot_seat_name};
use crate::compute::ComputePool;
use crate::session::ClientHandle;

const MAX_RECENT_EVENTS: usize = 6;

pub type RoomResult<T> = Result<T, (&'static str, String)>;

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

// ======================================================================
// Typed Wire-Compatible Room Summaries (replaces raw JSON re-parsing)
// ======================================================================

#[derive(Debug, Clone, Serialize)]
pub struct SeatSummary {
    pub seat: usize,
    pub name: String,
    pub status: &'static str,
    pub room_id: u32,
    pub ready: bool,
    pub is_bot: bool,
    pub disconnected: bool,
    pub bot_model: Option<String>,
    pub delegate_model: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeatSlotSummary {
    pub seat: usize,
    pub occupant: Option<SeatSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpectatorSummary {
    pub name: String,
    pub status: &'static str,
    pub room_id: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LobbySeatBrief {
    pub name: String,
    pub is_bot: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bot_model: Option<String>,
}

/// Lean room summary for paginated lobby listings (omits `config_help`, `seats`, `spectators`).
#[derive(Debug, Clone, Serialize)]
pub struct LobbyRoomSummary {
    pub room_id: u32,
    pub game: &'static str,
    pub status: &'static str,
    pub player_count: usize,
    pub spectator_count: usize,
    pub max_players: usize,
    pub config: BTreeMap<String, Value>,
    pub players: Vec<LobbySeatBrief>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoomSummary {
    pub room_id: u32,
    pub game: &'static str,
    pub status: &'static str,
    pub player_count: usize,
    pub spectator_count: usize,
    pub min_players: usize,
    pub max_players: usize,
    pub config: BTreeMap<String, Value>,
    pub config_help: BTreeMap<String, String>,
    pub players: Vec<SeatSummary>,
    pub seats: Vec<SeatSlotSummary>,
    pub spectators: Vec<SpectatorSummary>,
}

impl RoomSummary {
    /// Project into the compact lobby-list wire representation.
    pub fn to_lobby_summary(&self) -> LobbyRoomSummary {
        LobbyRoomSummary {
            room_id: self.room_id,
            game: self.game,
            status: self.status,
            player_count: self.player_count,
            spectator_count: self.spectator_count,
            max_players: self.max_players,
            config: self.config.clone(),
            players: self
                .players
                .iter()
                .map(|p| LobbySeatBrief {
                    name: p.name.clone(),
                    is_bot: p.is_bot,
                    bot_model: p.bot_model.clone(),
                })
                .collect(),
        }
    }
}

// ======================================================================
// Room Seat & Inner State
// ======================================================================

#[derive(Clone)]
struct DelegatedBot {
    agent: Arc<dyn BotAgent>,
    model: String,
}

#[derive(Clone)]
enum SeatKind {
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
struct RoomSeat {
    name: String,
    kind: SeatKind,
    ready: bool,
    in_game: bool,
    delegate: Option<DelegatedBot>,
}

#[derive(Clone)]
struct Spectator {
    name: String,
    handle: ClientHandle,
}

impl RoomSeat {
    fn is_human(&self) -> bool {
        matches!(self.kind, SeatKind::Human { .. })
    }

    fn is_disconnected(&self) -> bool {
        matches!(self.kind, SeatKind::Human { handle: None })
    }

    fn is_bot(&self) -> bool {
        matches!(self.kind, SeatKind::Bot { .. })
    }

    fn active_bot_agent(&self) -> Option<Arc<dyn BotAgent>> {
        match &self.kind {
            SeatKind::Bot { agent, .. } => Some(agent.clone()),
            SeatKind::Human { .. } => self.delegate.as_ref().map(|d| d.agent.clone()),
        }
    }

    fn to_summary(&self, room_id: u32, seat: usize) -> SeatSummary {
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

struct RoomInner {
    room_id: u32,
    factory: Arc<dyn GameFactory>,
    config: BTreeMap<String, Value>,
    status: RoomStatus,
    seats: Vec<Option<RoomSeat>>,
    spectators: Vec<Spectator>,
    active_match: Option<Box<dyn GameMatch>>,
    recent_events: VecDeque<String>,
    next_task_gen: u64,
    timer_tasks: HashMap<String, (u64, JoinHandle<()>)>,
    bot_tasks: HashMap<String, (u64, JoinHandle<()>)>,
    retired: bool,
    summary_cache: Arc<RwLock<Arc<RoomSummary>>>,
}

impl RoomInner {
    fn seated_count(&self) -> usize {
        self.seats.iter().filter(|s| s.is_some()).count()
    }

    fn has_any_human(&self) -> bool {
        !self.spectators.is_empty() || self.has_seated_human()
    }

    fn has_seated_human(&self) -> bool {
        self.seats.iter().flatten().any(RoomSeat::is_human)
    }

    fn find_seat(&self, name: &str) -> Option<usize> {
        self.seats
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|s| s.name == name))
    }

    fn find_spectator(&self, name: &str) -> Option<usize> {
        self.spectators.iter().position(|sp| sp.name == name)
    }

    fn turn_timeout(&self) -> u64 {
        self.config
            .get("turn_timeout")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    }

    fn build_summary(&self) -> RoomSummary {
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

    fn summary_json(&self) -> Value {
        serde_json::to_value(self.build_summary()).unwrap_or_else(|_| json!({}))
    }

    /// Publish an immutable `Arc<RoomSummary>` snapshot for lock-free lobby reads.
    fn sync_summary_cache(&self) {
        let summary = Arc::new(self.build_summary());
        let mut guard = self
            .summary_cache
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = summary;
    }

    fn broadcast(&self, exclude_conn: Option<u64>, event: &str, data: Value) {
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

    fn broadcast_updated(&self, exclude_conn: Option<u64>, notice: impl Into<String>) -> Value {
        self.sync_summary_cache();
        let summary = self.summary_json();
        self.broadcast(
            exclude_conn,
            "room.updated",
            json!({ "room": summary, "notice": notice.into() }),
        );
        summary
    }

    fn record_events(&mut self, events: &[DomainEvent]) {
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

    fn cancel_all_timers(&mut self) {
        for (_, (_, h)) in self.timer_tasks.drain() {
            h.abort();
        }
    }

    fn cancel_all_bots(&mut self) {
        for (_, (_, h)) in self.bot_tasks.drain() {
            h.abort();
        }
    }

    fn cancel_actor_timer(&mut self, actor: &str) {
        if let Some((_, h)) = self.timer_tasks.remove(actor) {
            h.abort();
        }
    }

    fn cancel_actor_bot(&mut self, actor: &str) {
        if let Some((_, h)) = self.bot_tasks.remove(actor) {
            h.abort();
        }
    }

    fn cancel_actor_tasks(&mut self, actor: &str) {
        self.cancel_actor_timer(actor);
        self.cancel_actor_bot(actor);
    }

    fn reset_empty(&mut self) {
        self.cancel_all_timers();
        self.cancel_all_bots();
        self.status = RoomStatus::Waiting;
        self.active_match = None;
        self.recent_events.clear();
        self.seats.fill(None);
        self.spectators.clear();
        self.sync_summary_cache();
    }

    fn maybe_auto_start(&mut self, room: &Arc<Room>) {
        if self.status == RoomStatus::Waiting
            && self.seated_count() >= self.factory.min_players()
            && self.has_seated_human()
            && self.seats.iter().flatten().all(|s| s.ready)
        {
            self.start_match(room);
        }
    }

    fn start_match(&mut self, room: &Arc<Room>) {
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
    fn after_match_step(&mut self, room: &Arc<Room>, events: Vec<DomainEvent>) {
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

    fn build_game_state_payload(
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
    fn sync_bots(&mut self, weak_room: Weak<Room>, compute: &ComputePool) {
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
    fn sync_timers(&mut self, weak_room: Weak<Room>) {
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

// ======================================================================
// Public Async Room Handle
// ======================================================================

pub struct Room {
    pub room_id: u32,
    game_name: &'static str,
    compute: ComputePool,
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
    async fn commit_bot_decision(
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

    async fn on_turn_timeout(self: &Arc<Self>, expected_gen: u64, actor: String) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    use boardgame_engine::LegalAction;
    use boardgame_protocol::Envelope;
    use futures::future::BoxFuture;
    use tokio::sync::{Notify, mpsc};

    struct SimultaneousPickFactory {
        rounds_total: u32,
        timeouts_log: Arc<StdMutex<Vec<String>>>,
    }

    impl GameFactory for SimultaneousPickFactory {
        fn name(&self) -> &'static str {
            "SimPick"
        }
        fn min_players(&self) -> usize {
            2
        }
        fn max_players(&self) -> usize {
            4
        }
        fn create_match(
            &self,
            player_ids: &[String],
            _seed: Option<u64>,
            _config: &BTreeMap<String, Value>,
        ) -> Result<Box<dyn GameMatch>, RuleError> {
            Ok(Box::new(SimultaneousPickMatch {
                players: player_ids.to_vec(),
                pending: player_ids.to_vec(),
                round: 1,
                rounds_total: self.rounds_total,
                is_over: false,
                timeouts_log: self.timeouts_log.clone(),
            }))
        }
    }

    struct SimultaneousPickMatch {
        players: Vec<String>,
        pending: Vec<String>,
        round: u32,
        rounds_total: u32,
        is_over: bool,
        timeouts_log: Arc<StdMutex<Vec<String>>>,
    }

    impl SimultaneousPickMatch {
        fn record_submission(&mut self, player_id: &str, kind: &str) -> Vec<DomainEvent> {
            self.pending.retain(|p| p != player_id);
            let mut events = vec![DomainEvent::new(kind, format!("{player_id} acted ({kind})."))];
            if self.pending.is_empty() {
                if self.round >= self.rounds_total {
                    self.is_over = true;
                    events.push(DomainEvent::new("game_over", "All rounds resolved."));
                } else {
                    self.round += 1;
                    self.pending = self.players.clone();
                    events.push(DomainEvent::new("round_advanced", format!("Round {} started.", self.round)));
                }
            }
            events
        }
    }

    impl GameMatch for SimultaneousPickMatch {
        fn game_name(&self) -> &'static str {
            "SimPick"
        }
        fn player_order(&self) -> Vec<String> {
            self.players.clone()
        }
        fn current_actors(&self) -> Vec<String> {
            if self.is_over {
                Vec::new()
            } else {
                self.pending.clone()
            }
        }
        fn legal_actions(&self, player_id: &str) -> Vec<LegalAction> {
            if self.pending.iter().any(|p| p == player_id) {
                vec![LegalAction {
                    action: json!({"type": "pick", "choice": 1}),
                    label: "pick 1".to_string(),
                }]
            } else {
                Vec::new()
            }
        }
        fn apply_action(&mut self, player_id: &str, _action: &Value) -> Result<Vec<DomainEvent>, RuleError> {
            if !self.pending.iter().any(|p| p == player_id) {
                return Err(RuleError::new(format!("{player_id} already acted this round")));
            }
            Ok(self.record_submission(player_id, "pick"))
        }
        fn handle_timeout(&mut self, player_id: &str) -> Vec<DomainEvent> {
            self.timeouts_log.lock().unwrap().push(player_id.to_string());
            if !self.pending.iter().any(|p| p == player_id) {
                return Vec::new();
            }
            self.record_submission(player_id, "timeout")
        }
        fn remove_player(&mut self, player_id: &str) -> Vec<DomainEvent> {
            self.players.retain(|p| p != player_id);
            self.pending.retain(|p| p != player_id);
            if self.players.len() < 2 {
                self.is_over = true;
            }
            vec![DomainEvent::new("player_left", format!("{player_id} left."))]
        }
        fn get_view(&self, _viewer_id: Option<&str>) -> Value {
            json!({
                "game": "SimPick",
                "round": self.round,
                "pending": self.pending,
                "current_player": self.pending.first().cloned(),
                "players": self.players.iter().map(|n| json!({"name": n})).collect::<Vec<_>>(),
                "is_over": self.is_over,
            })
        }
        fn is_over(&self) -> bool {
            self.is_over
        }
        fn get_result(&self) -> Option<Value> {
            self.is_over.then(|| json!({"summary": "SimPick finished."}))
        }
    }

    struct DelayedBot {
        label: String,
        delay: Duration,
        calls: Arc<AtomicUsize>,
    }

    impl BotAgent for DelayedBot {
        fn model_label(&self) -> String {
            self.label.clone()
        }
        fn decide<'a>(
            &'a self,
            _ctx: BotTurnContext,
            _compute: &'a ComputePool,
        ) -> BoxFuture<'a, BotDecision> {
            let delay = self.delay;
            let calls = self.calls.clone();
            Box::pin(async move {
                calls.fetch_add(1, Ordering::SeqCst);
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                BotDecision {
                    action: json!({"type": "pick", "choice": 1}),
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                }
            })
        }
    }

    fn mock_human(conn_id: u64) -> (ClientHandle, mpsc::Receiver<Envelope>) {
        let (tx, rx) = mpsc::channel(128);
        let handle = ClientHandle::new(
            conn_id,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 10000 + conn_id as u16),
            tx,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            Arc::new(Notify::new()),
        );
        (handle, rx)
    }

    fn mock_bot_entry(name: &str) -> BotCatalogEntry {
        BotCatalogEntry {
            id: 0,
            name: name.to_string(),
            kind: "mock".to_string(),
            description: "mock bot".to_string(),
            game: None,
            model_path: None,
        }
    }

    async fn wait_for_event<F>(rx: &mut mpsc::Receiver<Envelope>, timeout: Duration, mut pred: F) -> Value
    where
        F: FnMut(&str, &Value) -> bool,
    {
        tokio::time::timeout(timeout, async {
            while let Some(env) = rx.recv().await {
                if let Envelope::Event { event, data } = env
                    && pred(&event, &data)
                {
                    return data;
                }
            }
            panic!("channel closed before expected event");
        })
        .await
        .expect("timed out waiting for expected room event")
    }

    #[tokio::test]
    async fn simultaneous_bots_run_concurrently_without_cancelling_other_actors() {
        let timeouts = Arc::new(StdMutex::new(Vec::new()));
        let factory = Arc::new(SimultaneousPickFactory {
            rounds_total: 2,
            timeouts_log: timeouts,
        });
        let compute = ComputePool::new(2).unwrap();
        let room = Room::new(1, factory, compute, Some(0));

        let (alice_h, mut alice_rx) = mock_human(1);
        room.add_spectator("alice".to_string(), alice_h).await.unwrap();
        room.select_seat("alice", Some(1), false).await.unwrap();

        let fast_calls = Arc::new(AtomicUsize::new(0));
        let slow_calls = Arc::new(AtomicUsize::new(0));
        let fast_bot: Arc<dyn BotAgent> = Arc::new(DelayedBot {
            label: "fast".to_string(),
            delay: Duration::from_millis(0),
            calls: fast_calls.clone(),
        });
        let slow_bot: Arc<dyn BotAgent> = Arc::new(DelayedBot {
            label: "slow".to_string(),
            delay: Duration::from_millis(180),
            calls: slow_calls.clone(),
        });
        let (fast_name, _) = room.add_bot("alice", 1, mock_bot_entry("fast"), fast_bot).await.unwrap();
        let (slow_name, _) = room.add_bot("alice", 1, mock_bot_entry("slow"), slow_bot).await.unwrap();

        // Readying Alice starts the match with all 3 actors active simultaneously.
        room.toggle_ready("alice").await.unwrap();

        let r1_state = wait_for_event(&mut alice_rx, Duration::from_secs(2), |ev, d| {
            ev == "game.state" && d["view"]["round"] == json!(1)
        })
        .await;
        let actors: Vec<String> = r1_state["current_actors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(actors, vec!["alice".to_string(), fast_name.clone(), slow_name.clone()]);

        // Alice submits immediately while FastBot and SlowBot are still thinking.
        room.apply_player_action("alice", json!({"type": "pick", "choice": 1}))
            .await
            .unwrap();

        // Wait until both bots finish Round 1 and Round 2 begins.
        let r2_state = wait_for_event(&mut alice_rx, Duration::from_secs(2), |ev, d| {
            ev == "game.state" && d["view"]["round"] == json!(2)
        })
        .await;
        assert_eq!(r2_state["current_actors"].as_array().unwrap().len(), 3);
        // SlowBot must have been invoked once for Round 1 (not cancelled/restarted by Alice or FastBot).
        assert_eq!(slow_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fast_calls.load(Ordering::SeqCst), 1);

        // Finish Round 2 and confirm match ends cleanly.
        room.apply_player_action("alice", json!({"type": "pick", "choice": 1}))
            .await
            .unwrap();
        wait_for_event(&mut alice_rx, Duration::from_secs(2), |ev, _| ev == "game.ended").await;
        assert_eq!(slow_calls.load(Ordering::SeqCst), 2);
        assert_eq!(fast_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn simultaneous_per_actor_timeout_preserves_other_countdown() {
        let timeouts = Arc::new(StdMutex::new(Vec::new()));
        let factory = Arc::new(SimultaneousPickFactory {
            rounds_total: 2,
            timeouts_log: timeouts.clone(),
        });
        let compute = ComputePool::new(1).unwrap();
        let room = Room::new(2, factory, compute, Some(1));

        let (alice_h, mut alice_rx) = mock_human(1);
        let (bob_h, _bob_rx) = mock_human(2);
        room.add_spectator("alice".to_string(), alice_h).await.unwrap();
        room.add_spectator("bob".to_string(), bob_h).await.unwrap();
        room.select_seat("alice", Some(1), false).await.unwrap();
        room.select_seat("bob", Some(2), false).await.unwrap();

        let t_start = Instant::now();
        room.toggle_ready("alice").await.unwrap();
        room.toggle_ready("bob").await.unwrap();

        // Alice submits at 400ms; Bob's original 1s timer must NOT be reset.
        tokio::time::sleep(Duration::from_millis(400)).await;
        room.apply_player_action("alice", json!({"type": "pick", "choice": 1}))
            .await
            .unwrap();

        wait_for_event(&mut alice_rx, Duration::from_secs(2), |ev, d| {
            ev == "game.state" && d["view"]["round"] == json!(2)
        })
        .await;
        let elapsed = t_start.elapsed();
        assert!(
            elapsed < Duration::from_millis(1350),
            "Bob's 1s timer appears to have been reset by Alice's move (elapsed={elapsed:?})"
        );
        assert_eq!(*timeouts.lock().unwrap(), vec!["bob".to_string()]);
        room.shutdown().await;
    }

    #[tokio::test]
    async fn simultaneous_delegate_auto_off_cancels_only_self_bot() {
        let timeouts = Arc::new(StdMutex::new(Vec::new()));
        let factory = Arc::new(SimultaneousPickFactory {
            rounds_total: 2,
            timeouts_log: timeouts,
        });
        let compute = ComputePool::new(2).unwrap();
        let room = Room::new(3, factory, compute, Some(0));

        let (alice_h, mut alice_rx) = mock_human(1);
        room.add_spectator("alice".to_string(), alice_h).await.unwrap();
        room.select_seat("alice", Some(1), false).await.unwrap();

        let slow_calls = Arc::new(AtomicUsize::new(0));
        let slow_bot: Arc<dyn BotAgent> = Arc::new(DelayedBot {
            label: "slow".to_string(),
            delay: Duration::from_millis(150),
            calls: slow_calls.clone(),
        });
        room.add_bot("alice", 1, mock_bot_entry("slow"), slow_bot).await.unwrap();
        room.toggle_ready("alice").await.unwrap();

        // Alice enables slow delegation then disables it before it fires.
        let alice_auto_calls = Arc::new(AtomicUsize::new(0));
        let alice_bot: Arc<dyn BotAgent> = Arc::new(DelayedBot {
            label: "alice_auto".to_string(),
            delay: Duration::from_millis(300),
            calls: alice_auto_calls,
        });
        room.set_delegate("alice", Some(("alice_auto".to_string(), alice_bot)))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        room.set_delegate("alice", None).await.unwrap();

        // SlowBot must still commit undisturbed, leaving only Alice pending in Round 1.
        let after_bot = wait_for_event(&mut alice_rx, Duration::from_secs(2), |ev, d| {
            ev == "game.state"
                && d["view"]["round"] == json!(1)
                && d["current_actors"] == json!(["alice"])
        })
        .await;
        assert_eq!(after_bot["current_actors"], json!(["alice"]));
        assert_eq!(slow_calls.load(Ordering::SeqCst), 1);

        // Wait past Alice's aborted delegate window to confirm Alice never auto-acted.
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(room.apply_player_action("alice", json!({"type": "pick", "choice": 1})).await.is_ok());
        room.shutdown().await;
    }

    struct ResetTrackingBot {
        resets: Arc<AtomicUsize>,
    }

    impl BotAgent for ResetTrackingBot {
        fn model_label(&self) -> String {
            "reset_tracker".to_string()
        }
        fn reset_match_state(&self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
        fn decide<'a>(
            &'a self,
            _ctx: BotTurnContext,
            _compute: &'a ComputePool,
        ) -> BoxFuture<'a, BotDecision> {
            Box::pin(async move {
                BotDecision {
                    action: json!({"type": "pick", "choice": 1}),
                    chat: None,
                    fallback_notice: None,
                    warn_log: None,
                }
            })
        }
    }

    #[tokio::test]
    async fn seated_bot_match_state_resets_on_start_finish_and_rematch() {
        let timeouts = Arc::new(StdMutex::new(Vec::new()));
        let factory = Arc::new(SimultaneousPickFactory {
            rounds_total: 1,
            timeouts_log: timeouts,
        });
        let compute = ComputePool::new(2).unwrap();
        let room = Room::new(4, factory, compute, Some(0));

        let (alice_h, mut alice_rx) = mock_human(1);
        room.add_spectator("alice".to_string(), alice_h).await.unwrap();
        room.select_seat("alice", Some(1), false).await.unwrap();

        let resets = Arc::new(AtomicUsize::new(0));
        let bot: Arc<dyn BotAgent> = Arc::new(ResetTrackingBot {
            resets: resets.clone(),
        });
        room.add_bot("alice", 1, mock_bot_entry("tracker"), bot).await.unwrap();
        assert_eq!(resets.load(Ordering::SeqCst), 0);

        // Match 1 start -> 1 reset
        room.toggle_ready("alice").await.unwrap();
        assert_eq!(resets.load(Ordering::SeqCst), 1);

        // Finish Match 1 -> 2nd reset
        room.apply_player_action("alice", json!({"type": "pick", "choice": 1}))
            .await
            .unwrap();
        wait_for_event(&mut alice_rx, Duration::from_secs(2), |ev, _| ev == "game.ended").await;
        assert_eq!(resets.load(Ordering::SeqCst), 2);

        // Match 2 rematch start -> 3rd reset
        room.toggle_ready("alice").await.unwrap();
        assert_eq!(resets.load(Ordering::SeqCst), 3);
        room.shutdown().await;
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
