//! Unit and scalability tests for indexed, paginated `LobbyManager::lobby_snapshot_page`.

use std::collections::{BTreeMap, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use boardgame_engine::{DomainEvent, GameFactory, GameMatch, GameRegistry, LegalAction, RuleError};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};

use crate::bot::BotCatalog;
use crate::compute::ComputePool;
use crate::room::RoomSummary;
use crate::session::ClientHandle;

use super::{LobbyManager, PlayerEntry};

struct DummyMatch {
    game: &'static str,
    players: Vec<String>,
    over: bool,
}

impl GameMatch for DummyMatch {
    fn game_name(&self) -> &'static str {
        self.game
    }
    fn player_order(&self) -> Vec<String> {
        self.players.clone()
    }
    fn current_actors(&self) -> Vec<String> {
        if self.over {
            Vec::new()
        } else {
            vec![self.players[0].clone()]
        }
    }
    fn legal_actions(&self, _player_id: &str) -> Vec<LegalAction> {
        vec![LegalAction {
            action: json!({"type": "pass"}),
            label: "pass".to_string(),
        }]
    }
    fn apply_action(&mut self, _player_id: &str, _action: &Value) -> Result<Vec<DomainEvent>, RuleError> {
        self.over = true;
        Ok(Vec::new())
    }
    fn handle_timeout(&mut self, _player_id: &str) -> Vec<DomainEvent> {
        self.over = true;
        Vec::new()
    }
    fn remove_player(&mut self, _player_id: &str) -> Vec<DomainEvent> {
        self.over = true;
        Vec::new()
    }
    fn get_view(&self, _viewer_id: Option<&str>) -> Value {
        json!({})
    }
    fn is_over(&self) -> bool {
        self.over
    }
    fn get_result(&self) -> Option<Value> {
        self.over.then(|| json!({"winners": self.players}))
    }
}

struct DummyFactory(&'static str);

impl GameFactory for DummyFactory {
    fn name(&self) -> &'static str {
        self.0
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
        Ok(Box::new(DummyMatch {
            game: self.0,
            players: player_ids.to_vec(),
            over: false,
        }))
    }
}

fn make_test_handle(conn_id: u64) -> ClientHandle {
    let (tx, _rx) = mpsc::channel(4);
    let peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    ClientHandle::new(
        conn_id,
        peer,
        tx,
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
        Arc::new(Notify::new()),
    )
}

fn make_test_lobby(initial_alpha: usize, initial_beta: usize) -> Arc<LobbyManager> {
    let mut reg = GameRegistry::new();
    reg.register(Arc::new(DummyFactory("Alpha")));
    reg.register(Arc::new(DummyFactory("Beta")));
    let compute = ComputePool::new(1).expect("test compute pool");
    let catalog = BotCatalog::new("http://127.0.0.1:1", Duration::from_millis(50));
    LobbyManager::new_with_initial_rooms(
        reg,
        10_000,
        10_000,
        &[("Alpha", initial_alpha), ("Beta", initial_beta)],
        "Alpha",
        Some(30),
        compute,
        catalog,
    )
}

#[tokio::test]
async fn lobby_snapshot_page_indexes_match_full_scan_and_gc_cleans_secondary_index() {
    let lobby = make_test_lobby(2, 2);

    // Seed 6 players spanning all 5 statuses: LOBBY, SPECTATING, IN_ROOM, READY, PLAYING.
    let mut handles = HashMap::new();
    for (idx, name) in ["zoe", "alice", "charlie", "bob", "dave", "eve"].into_iter().enumerate() {
        let cid = (idx + 1) as u64;
        let h = make_test_handle(cid);
        handles.insert(name, h.clone());
        let mut g = lobby.write_inner();
        g.conn_to_name.insert(cid, name.to_string());
        g.players.insert(
            name.to_string(),
            PlayerEntry {
                name: name.to_string(),
                handle: h,
                room_id: None,
                session_token: format!("tok-{cid}"),
            },
        );
    }

    // Room #0 (Alpha): alice (READY) + bob (PLAYING once both ready!) -> wait, let's keep bob IN_ROOM in #0
    // and start a match in Room #2 (Beta) with dave + eve!
    let r0 = lobby.read_inner().rooms.get(&0).unwrap().clone();
    let r2 = lobby.read_inner().rooms.get(&2).unwrap().clone();

    r0.add_spectator("alice".into(), handles["alice"].clone()).await.unwrap();
    r0.select_seat("alice", Some(1), false).await.unwrap();
    r0.toggle_ready("alice").await.unwrap();

    r0.add_spectator("bob".into(), handles["bob"].clone()).await.unwrap();
    r0.select_seat("bob", Some(2), false).await.unwrap();

    r0.add_spectator("charlie".into(), handles["charlie"].clone()).await.unwrap();

    r2.add_spectator("dave".into(), handles["dave"].clone()).await.unwrap();
    r2.select_seat("dave", Some(1), false).await.unwrap();
    r2.toggle_ready("dave").await.unwrap();

    r2.add_spectator("eve".into(), handles["eve"].clone()).await.unwrap();
    r2.select_seat("eve", Some(2), false).await.unwrap();
    r2.toggle_ready("eve").await.unwrap(); // starts match -> PLAYING

    {
        let mut g = lobby.write_inner();
        g.players.get_mut("alice").unwrap().room_id = Some(0);
        g.players.get_mut("bob").unwrap().room_id = Some(0);
        g.players.get_mut("charlie").unwrap().room_id = Some(0);
        g.players.get_mut("dave").unwrap().room_id = Some(2);
        g.players.get_mut("eve").unwrap().room_id = Some(2);
    }

    // Create dynamic room #4 (Beta) and then GC it after leaving to test secondary index cleanup.
    let created = lobby
        .handle_room_create("zoe", &handles["zoe"], &serde_json::from_value(json!({"game": "Beta"})).unwrap())
        .await
        .unwrap();
    let dyn_rid = created["room"]["room_id"].as_u64().unwrap() as u32;
    assert_eq!(dyn_rid, 4);

    let snap_beta = lobby.lobby_snapshot_page(0, 10, 0, 10, Some("bEtA"));
    assert_eq!(snap_beta["total_rooms"], json!(3));
    assert_eq!(snap_beta["rooms"].as_array().unwrap().len(), 3);

    // Leave dynamic room -> triggers GC from both `rooms` and `rooms_by_game`.
    lobby.handle_room_leave("zoe").await.unwrap();
    let snap_beta_after_gc = lobby.lobby_snapshot_page(0, 10, 0, 10, Some("beta"));
    assert_eq!(snap_beta_after_gc["total_rooms"], json!(2));
    assert!(lobby.lobby_snapshot_page(0, 10, 0, 10, Some("unknown"))["rooms"]
        .as_array()
        .unwrap()
        .is_empty());

    // Verify sorted player statuses across paginated slices.
    let full = lobby.lobby_snapshot_page(0, 10, 0, 10, None);
    let players = full["players"].as_array().unwrap();
    let pairs: Vec<(&str, &str, bool)> = players
        .iter()
        .map(|p| {
            (
                p["name"].as_str().unwrap(),
                p["status"].as_str().unwrap(),
                p["ready"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("alice", "READY", true),
            ("bob", "IN_ROOM", false),
            ("charlie", "SPECTATING", false),
            ("dave", "PLAYING", true),
            ("eve", "PLAYING", true),
            ("zoe", "LOBBY", false),
        ]
    );

    // Verify player & room pagination flags and slices.
    let page1 = lobby.lobby_snapshot_page(1, 2, 2, 2, None);
    assert_eq!(page1["total_rooms"], json!(4));
    assert_eq!(page1["has_more_rooms"], json!(true));
    assert_eq!(page1["rooms"].as_array().unwrap().len(), 2);
    assert_eq!(page1["rooms"][0]["room_id"], json!(1));
    assert_eq!(page1["rooms"][1]["room_id"], json!(2));
    assert_eq!(page1["total_players"], json!(6));
    assert_eq!(page1["has_more_players"], json!(true));
    let p_names: Vec<&str> = page1["players"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(p_names, vec!["charlie", "dave"]);
}

/// Legacy O(P log P + R) reference implementation retained only inside tests to benchmark
/// against the indexed `lobby_snapshot_page` at thousands of players and rooms.
fn legacy_full_scan_snapshot(
    lobby: &LobbyManager,
    room_offset: usize,
    room_limit: usize,
    player_offset: usize,
    player_limit: usize,
    game_filter: Option<&str>,
) -> Value {
    let clamped_room_limit = room_limit.clamp(1, super::MAX_LOBBY_ROOM_LIMIT);
    let clamped_player_limit = player_limit.clamp(1, super::MAX_LOBBY_PLAYER_LIMIT);

    let (mut players_meta, rooms) = {
        let g = lobby.read_inner();
        let players: Vec<(String, Option<u32>)> =
            g.players.values().map(|e| (e.name.clone(), e.room_id)).collect();
        let rooms = g.rooms.values().cloned().collect::<Vec<_>>();
        (players, rooms)
    };
    players_meta.sort_by(|a, b| a.0.cmp(&b.0));

    let all_summaries: Vec<Arc<RoomSummary>> = rooms.into_iter().map(|r| r.summary_cached()).collect();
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
    let rooms_page: Vec<_> = filtered_rooms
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
        "games": lobby.registry.list_specs(),
        "total_rooms": total_rooms,
        "total_players": total_players,
        "offset": room_offset,
        "limit": clamped_room_limit,
        "has_more_rooms": has_more_rooms,
        "has_more_players": has_more_players,
    })
}

#[test]
fn lobby_snapshot_page_scales_at_thousands_of_players_and_rooms() {
    let n_rooms_per_game = 1_000usize; // 2,000 rooms total
    let n_players = 5_000usize;
    let lobby = make_test_lobby(n_rooms_per_game, n_rooms_per_game);
    {
        let mut g = lobby.write_inner();
        for i in 0..n_players {
            let name = format!("player_{i:05}");
            let cid = (i + 1) as u64;
            let rid = if i % 3 == 0 {
                None
            } else {
                Some((i % (n_rooms_per_game * 2)) as u32)
            };
            g.conn_to_name.insert(cid, name.clone());
            g.players.insert(
                name.clone(),
                PlayerEntry {
                    name,
                    handle: make_test_handle(cid),
                    room_id: rid,
                    session_token: format!("t{cid}"),
                },
            );
        }
    }

    // Exact JSON parity on unfiltered and game-filtered queries.
    assert_eq!(
        lobby.lobby_snapshot_page(0, 50, 0, 100, None),
        legacy_full_scan_snapshot(&lobby, 0, 50, 0, 100, None)
    );
    assert_eq!(
        lobby.lobby_snapshot_page(10, 50, 200, 100, Some("beta")),
        legacy_full_scan_snapshot(&lobby, 10, 50, 200, 100, Some("beta"))
    );

    let iters = 50usize;
    let t_old = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(legacy_full_scan_snapshot(&lobby, 0, 50, 0, 100, Some("beta")));
    }
    let old_us = t_old.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_new = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(lobby.lobby_snapshot_page(0, 50, 0, 100, Some("beta")));
    }
    let new_us = t_new.elapsed().as_secs_f64() * 1e6 / iters as f64;

    println!(
        "[Lobby Snapshot Bench] P={n_players}, R={} (page 50r/100p, filter='beta') | legacy={old_us:.1}us | indexed={new_us:.1}us | speedup={:.1}x",
        n_rooms_per_game * 2,
        old_us / new_us
    );
}
