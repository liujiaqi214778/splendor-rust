//! Unit tests for `Room` simultaneous-actor scheduling, per-actor timers, delegation, and bot reset.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use boardgame_engine::{DomainEvent, GameFactory, GameMatch, LegalAction, RuleError};
use boardgame_protocol::Envelope;
use futures::future::BoxFuture;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};

use crate::bot::{BotAgent, BotCatalogEntry, BotDecision, BotTurnContext};
use crate::compute::ComputePool;
use crate::session::ClientHandle;

use super::Room;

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
                events.push(DomainEvent::new(
                    "round_advanced",
                    format!("Round {} started.", self.round),
                ));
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
