//! End-to-end TCP integration tests for `boardgame-server`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use boardgame_protocol::{Envelope, JsonStream, PROTOCOL_VERSION};
use boardgame_server::{ComputePool, GameServer, builtin_game_registry};
use boardgame_server::lobby::LobbyManager;
use boardgame_server::session::{ClientHandle, OUTBOUND_QUEUE_CAPACITY};
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc};

#[tokio::test]
async fn test_server_room_config_blind_view_and_timeout() {
    let pool = ComputePool::new(2).unwrap();
    let catalog = boardgame_server::bot::BotCatalog::new(
        "http://127.0.0.1:1",
        std::time::Duration::from_secs(2),
    );
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        2,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let server = Arc::new(GameServer::new(lobby.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    let mut alice = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    let mut bob = JsonStream::new(TcpStream::connect(addr).await.unwrap());

    // Login both
    alice
        .send(&Envelope::request_with_id(
            "l1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice"}),
        ))
        .await
        .unwrap();
    let res = alice.recv().await.unwrap().unwrap();
    assert!(matches!(res, Envelope::Response { ok: true, .. }));

    bob.send(&Envelope::request_with_id(
        "l2",
        "auth.login",
        json!({"version": PROTOCOL_VERSION, "name": "bob"}),
    ))
    .await
    .unwrap();
    let res = bob.recv().await.unwrap().unwrap();
    assert!(matches!(res, Envelope::Response { ok: true, .. }));

    // Alice joins Room #0 (enters spectator area first), sits at Seat #1 & configures room
    alice
        .send(&Envelope::request_with_id(
            "j1",
            "room.join",
            json!({"room_id": 0}),
        ))
        .await
        .unwrap();
    let join_res = alice.recv().await.unwrap().unwrap();
    assert!(matches!(join_res, Envelope::Response { id, ok: true, .. } if id == "j1"));

    alice
        .send(&Envelope::request_with_id("s1", "room.seat", json!({"seat": 1})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, .. } = alice.recv().await.unwrap().unwrap()
            && id == "s1"
        {
            assert!(ok);
            break;
        }
    }

    alice
        .send(&Envelope::request_with_id(
            "c1",
            "room.config",
            json!({"settings": {"timeout": "1", "target_score": "12"}}),
        ))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap()
            && id == "c1"
        {
            assert!(ok);
            assert_eq!(data["room"]["config"]["turn_timeout"], json!(1));
            assert_eq!(data["room"]["config"]["target_score"], json!(12));
            break;
        }
    }

    // Bob joins Room #0, sits at Seat #2 & both ready
    bob.send(&Envelope::request_with_id(
        "j2",
        "room.join",
        json!({"room_id": 0}),
    ))
    .await
    .unwrap();
    let _ = bob.recv().await.unwrap().unwrap();

    bob.send(&Envelope::request_with_id("s2", "room.seat", json!({"seat": 2})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, .. } = bob.recv().await.unwrap().unwrap()
            && id == "s2"
        {
            assert!(ok);
            break;
        }
    }

    alice
        .send(&Envelope::request_with_id("r1", "room.ready", json!({})))
        .await
        .unwrap();
    bob.send(&Envelope::request_with_id("r2", "room.ready", json!({})))
        .await
        .unwrap();

    // Wait until Alice receives initial game.state
    let first_turn = loop {
        if let Envelope::Event { event, data } = alice.recv().await.unwrap().unwrap() {
            if event == "game.state" {
                assert_eq!(data["view"]["winning_score"], json!(12));
                break data["view"]["current_player"].as_str().unwrap().to_string();
            }
        }
    };

    // Wait >1s for coroutine timer to auto-pass turn
    let next_turn = loop {
        if let Envelope::Event { event, data } = alice.recv().await.unwrap().unwrap() {
            if event == "game.state" {
                break data["view"]["current_player"].as_str().unwrap().to_string();
            }
        }
    };
    assert_ne!(first_turn, next_turn);

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_bot_catalog_mock_ollama_retry_plan_memo_and_cleanup() {
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // Start a minimal mock Ollama HTTP server on 127.0.0.1:0
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let chat_calls = Arc::new(AtomicUsize::new(0));
    let saw_prev_plan = Arc::new(AtomicBool::new(false));
    let calls_c = chat_calls.clone();
    let plan_c = saw_prev_plan.clone();

    let mock_task = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = mock_listener.accept().await else {
                break;
            };
            let calls = calls_c.clone();
            let saw_plan = plan_c.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 32 * 1024];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let body = if req.starts_with("GET /api/tags") {
                    r#"{"models":[{"name":"qwen3:8b","size":5368709120,"details":{"family":"qwen3","parameter_size":"8.2B","quantization_level":"Q4_K_M"}}]}"#.to_string()
                } else if req.starts_with("POST /api/chat") {
                    if req.contains("Your Previous Plan: Rush green cards") {
                        saw_plan.store(true, Ordering::SeqCst);
                    }
                    let call_no = calls.fetch_add(1, Ordering::SeqCst);
                    if call_no == 0 {
                        // First call returns out-of-range index to verify 1-shot retry
                        r#"{"message":{"content":"{\"choice\":999}"}}"#.to_string()
                    } else {
                        r#"{"message":{"content":"{\"choice\":0,\"plan\":\"Rush green cards\",\"chat\":\"Let's play!\"}"}}"#.to_string()
                    }
                } else {
                    "{}".to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });

    let pool = ComputePool::new(2).unwrap();
    let catalog = boardgame_server::bot::BotCatalog::new(
        format!("http://{mock_addr}"),
        std::time::Duration::from_secs(5),
    )
    .with_models_dir("__nonexistent_test_models_dir__", 0);
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        2,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let _ = lobby.bot_catalog().refresh(false).await;
    let server = Arc::new(GameServer::new(lobby.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    let mut alice = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    alice
        .send(&Envelope::request_with_id(
            "l1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice"}),
        ))
        .await
        .unwrap();
    let _ = alice.recv().await.unwrap().unwrap();

    // 1. bot.list discovers both built-in heuristic (0) and mock model qwen3:8b (1)
    //    and hides all Ollama backend infrastructure details from clients.
    alice
        .send(&Envelope::request_with_id("bl", "bot.list", json!({})))
        .await
        .unwrap();
    if let Envelope::Response { ok, data, .. } = alice.recv().await.unwrap().unwrap() {
        assert!(ok);
        assert!(data.get("ollama_online").is_none());
        assert!(data.get("ollama_url").is_none());
        assert!(data.get("notice").is_none());
        assert_eq!(data["bots"][0]["name"], json!("heuristic"));
        assert!(data["bots"][0].get("kind").is_none());
        assert_eq!(data["bots"][1]["id"], json!(1));
        assert_eq!(data["bots"][1]["name"], json!("qwen3:8b"));
        assert_eq!(
            data["bots"][1]["description"],
            json!("qwen3 · 8.2B · Q4_K_M (5.0 GB)")
        );
    } else {
        panic!("Expected bot.list response");
    }

    // 1b. Admin `report` subcommands (empty/-h/p/b/r/a) & `ollama serve` guard
    let rep_empty = server.execute_admin_command("report").await;
    let rep_h = server.execute_admin_command("report -h").await;
    assert_eq!(rep_empty, rep_h);
    assert!(rep_h.contains("report p | player"));

    let rep_p = server.execute_admin_command("report p").await;
    assert!(rep_p.contains("alice"));
    assert!(!rep_p.contains("Ollama:"));

    let rep_b = server.execute_admin_command("report b").await;
    assert!(rep_b.contains("Ollama: ONLINE"));
    assert!(rep_b.contains("1 model(s)"));
    assert!(rep_b.contains("qwen3:8b"));

    let rep_r = server.execute_admin_command("report r").await;
    assert!(rep_r.contains("Room #0 [Splendor]"));

    let rep_a = server.execute_admin_command("report a").await;
    assert!(rep_a.contains("Ollama: ONLINE"));
    assert!(rep_a.contains("Players:"));
    assert!(rep_a.contains("Rooms:"));

    let blocked = server.execute_admin_command("ollama serve").await;
    assert!(blocked.contains("blocked"));

    // 2. Join Room #0, sit at Seat #1, add bot by numeric ID "1" (qwen3:8b), and ready up -> starts match
    alice
        .send(&Envelope::request_with_id("j1", "room.join", json!({"room_id": 0})))
        .await
        .unwrap();
    let _ = alice.recv().await.unwrap().unwrap();

    alice
        .send(&Envelope::request_with_id("s1", "room.seat", json!({"seat": 1})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, .. } = alice.recv().await.unwrap().unwrap()
            && id == "s1"
        {
            assert!(ok);
            break;
        }
    }

    alice
        .send(&Envelope::request_with_id("ba", "room.bot_add", json!({"target": "1"})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap()
            && id == "ba"
        {
            assert!(ok);
            assert_eq!(data["model"], json!("qwen3:8b"));
            break;
        }
    }

    alice
        .send(&Envelope::request_with_id("r1", "room.ready", json!({})))
        .await
        .unwrap();

    // Play until the Ollama bot has taken at least 2 turns (verifying retry + plan memo!)
    let mut bot_turns_seen = 0usize;
    while bot_turns_seen < 2 {
        let env = tokio::time::timeout(std::time::Duration::from_secs(5), alice.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Envelope::Event { event, data } = env {
            if event == "game.state" {
                let curr = data["view"]["current_player"].as_str().unwrap_or("");
                if curr == "alice" {
                    // Alice passes to let Bot take another turn
                    alice
                        .send(&Envelope::request(
                            "game.action",
                            json!({"action": {"type": "pass"}}),
                        ))
                        .await
                        .unwrap();
                }
                if let Some(evts) = data["events"].as_array() {
                    if evts.iter().any(|e| {
                        e["message"]
                            .as_str()
                            .map(|m| m.starts_with("Bot_qwen3"))
                            .unwrap_or(false)
                    }) {
                        bot_turns_seen += 1;
                    }
                }
            }
        }
    }

    assert!(chat_calls.load(Ordering::SeqCst) >= 3); // 1 out-of-range + 1 retry + 2nd turn
    assert!(saw_prev_plan.load(Ordering::SeqCst));

    // 2b. Live in-match auto-play delegation (`game.delegate`):
    //     Alice delegates herself to heuristic (0), watches her own bot move live,
    //     gets manual action rejected while delegated, then turns auto-play off.
    alice
        .send(&Envelope::request_with_id(
            "del_on",
            "game.delegate",
            json!({"target": "0"}),
        ))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap() {
            if id == "del_on" {
                assert!(ok);
                assert_eq!(data["delegated"], json!(true));
                assert_eq!(data["model"], json!("heuristic"));
                break;
            }
        }
    }

    // Manual move must be rejected while delegated
    alice
        .send(&Envelope::request_with_id(
            "man_rej",
            "game.action",
            json!({"action": {"type": "pass"}}),
        ))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, .. } = alice.recv().await.unwrap().unwrap() {
            if id == "man_rej" {
                assert!(!ok);
                break;
            }
        }
    }

    // Observe Alice's delegated bot make at least 1 live move
    let mut saw_alice_auto_move = false;
    for _ in 0..20 {
        let env = tokio::time::timeout(std::time::Duration::from_secs(5), alice.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Envelope::Event { event, data } = env {
            if event == "game.state" {
                if let Some(evts) = data["events"].as_array() {
                    if evts.iter().any(|e| {
                        e["message"]
                            .as_str()
                            .map(|m| m.starts_with("alice "))
                            .unwrap_or(false)
                    }) {
                        saw_alice_auto_move = true;
                        break;
                    }
                }
            }
        }
    }
    assert!(saw_alice_auto_move);

    alice
        .send(&Envelope::request_with_id(
            "del_off",
            "game.delegate",
            json!({"off": true}),
        ))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap() {
            if id == "del_off" {
                assert!(ok);
                assert_eq!(data["delegated"], json!(false));
                break;
            }
        }
    }

    // 3. Last human leaves -> room auto-clears all bots!
    alice
        .send(&Envelope::request_with_id("lv", "room.leave", json!({})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, .. } = alice.recv().await.unwrap().unwrap() {
            if id == "lv" {
                assert!(ok);
                break;
            }
        }
    }
    let snap = lobby.lobby_snapshot().await;
    assert_eq!(snap["rooms"][0]["player_count"], json!(0));

    mock_task.abort();
    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_onnx_mcts_bot_discovery_and_live_match() {
    let models_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let target_model = if models_dir.join("splendor/splendor_ppo_2.onnx").is_file()
        || models_dir.join("splendor_ppo_2.onnx").is_file()
    {
        "splendor_ppo_2"
    } else if models_dir.join("splendor/splendor_ppo.onnx").is_file()
        || models_dir.join("splendor_ppo.onnx").is_file()
    {
        "splendor_ppo"
    } else {
        return;
    };

    let pool = ComputePool::new(2).unwrap();
    let catalog = boardgame_server::bot::BotCatalog::new(
        "http://127.0.0.1:1",
        std::time::Duration::from_secs(2),
    )
    .with_models_dir(&models_dir, 16);
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        2,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let _ = lobby.bot_catalog().refresh(false).await;
    let server = Arc::new(GameServer::new(lobby.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    let mut alice = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    alice
        .send(&Envelope::request_with_id(
            "l1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice"}),
        ))
        .await
        .unwrap();
    let _ = alice.recv().await.unwrap().unwrap();

    // 1. bot.list returns server-registered built-in ONNX model with `(built-in)` marker
    alice
        .send(&Envelope::request_with_id("bl", "bot.list", json!({})))
        .await
        .unwrap();
    if let Envelope::Response { ok, data, .. } = alice.recv().await.unwrap().unwrap() {
        assert!(ok);
        let bots = data["bots"].as_array().unwrap();
        let entry = bots
            .iter()
            .find(|b| b["name"] == json!(target_model))
            .expect("built-in ONNX model should be listed");
        assert!(
            entry["description"]
                .as_str()
                .unwrap_or("")
                .contains("(built-in)"),
            "built-in model description must contain '(built-in)': {entry}"
        );
    } else {
        panic!("Expected bot.list response");
    }

    // Admin `report b` shows ONNX model count
    let rep_b = server.execute_admin_command("report b").await;
    assert!(rep_b.contains("ONNX Models:"));
    assert!(rep_b.contains(target_model));

    // 2. Join Room #0, sit at Seat #1, add ONNX model by name, ready up, and verify bot plays legally
    alice
        .send(&Envelope::request_with_id("j1", "room.join", json!({"room_id": 0})))
        .await
        .unwrap();
    let _ = alice.recv().await.unwrap().unwrap();

    alice
        .send(&Envelope::request_with_id("s1", "room.seat", json!({"seat": 1})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, .. } = alice.recv().await.unwrap().unwrap()
            && id == "s1"
        {
            assert!(ok);
            break;
        }
    }

    alice
        .send(&Envelope::request_with_id(
            "ba",
            "room.bot_add",
            json!({"target": target_model}),
        ))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap()
            && id == "ba"
        {
            assert!(ok);
            assert_eq!(data["model"], json!(target_model));
            break;
        }
    }

    alice
        .send(&Envelope::request_with_id("r1", "room.ready", json!({})))
        .await
        .unwrap();

    let mut onnx_turns = 0usize;
    while onnx_turns < 2 {
        let env = tokio::time::timeout(std::time::Duration::from_secs(10), alice.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Envelope::Event { event, data } = env
            && event == "game.state"
        {
            let curr = data["view"]["current_player"].as_str().unwrap_or("");
            if curr == "alice" {
                alice
                    .send(&Envelope::request(
                        "game.action",
                        json!({"action": {"type": "pass"}}),
                    ))
                    .await
                    .unwrap();
            }
            if let Some(evts) = data["events"].as_array()
                && evts.iter().any(|e| {
                    e["message"]
                        .as_str()
                        .map(|m| m.starts_with("Bot_splendor"))
                        .unwrap_or(false)
                })
            {
                onnx_turns += 1;
            }
        }
    }
    assert!(onnx_turns >= 2);

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_spectator_mode_seat_selection_live_watch_and_bot_exhibition() {
    let pool = ComputePool::new(2).unwrap();
    let catalog = boardgame_server::bot::BotCatalog::new(
        "http://127.0.0.1:1",
        std::time::Duration::from_secs(2),
    )
    .with_models_dir("__nonexistent_test_models_dir__", 0);
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        2,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let server = Arc::new(GameServer::new(lobby.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    async fn recv_resp(
        stream: &mut JsonStream<TcpStream>,
        target_id: &str,
    ) -> (bool, serde_json::Value) {
        loop {
            match tokio::time::timeout(std::time::Duration::from_secs(5), stream.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            {
                Envelope::Response { id, ok, data, .. } if id == target_id => {
                    return (ok, data);
                }
                _ => continue,
            }
        }
    }

    let mut alice = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    let mut bob = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    let mut watcher = JsonStream::new(TcpStream::connect(addr).await.unwrap());

    for (stream, id, name) in [
        (&mut alice, "la", "alice"),
        (&mut bob, "lb", "bob"),
        (&mut watcher, "lw", "watcher"),
    ] {
        stream
            .send(&Envelope::request_with_id(
                id,
                "auth.login",
                json!({"version": PROTOCOL_VERSION, "name": name}),
            ))
            .await
            .unwrap();
        let (ok, _) = recv_resp(stream, id).await;
        assert!(ok);
    }

    // 1. Joining a room puts the player in the spectator area first
    alice
        .send(&Envelope::request_with_id("ja", "room.join", json!({"room_id": 0})))
        .await
        .unwrap();
    let (ok, data) = recv_resp(&mut alice, "ja").await;
    assert!(ok);
    assert_eq!(data["room"]["player_count"], json!(0));
    assert_eq!(data["room"]["spectator_count"], json!(1));
    assert_eq!(data["room"]["spectators"][0]["name"], json!("alice"));
    assert_eq!(data["room"]["seats"].as_array().unwrap().len(), 4);

    // 2. Fixed numbered seat selection: sit at #2, reject occupied #2, switch to #4, stand up via null
    alice
        .send(&Envelope::request_with_id("sa2", "room.seat", json!({"seat": 2})))
        .await
        .unwrap();
    let (ok, data) = recv_resp(&mut alice, "sa2").await;
    assert!(ok);
    assert_eq!(data["seat"], json!(2));
    assert_eq!(data["room"]["seats"][1]["occupant"]["name"], json!("alice"));

    bob.send(&Envelope::request_with_id("jb", "room.join", json!({"room_id": 0})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut bob, "jb").await;
    assert!(ok);

    // Seat 2 is occupied -> rejected
    bob.send(&Envelope::request_with_id("sb2", "room.seat", json!({"seat": 2})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut bob, "sb2").await;
    assert!(!ok);

    // Bob sits at Seat 1
    bob.send(&Envelope::request_with_id("sb1", "room.seat", json!({"seat": 1})))
        .await
        .unwrap();
    let (ok, data) = recv_resp(&mut bob, "sb1").await;
    assert!(ok);
    assert_eq!(data["seat"], json!(1));

    // Alice switches to Seat 4, stands up back to spectator area, then sits at Seat 3
    alice
        .send(&Envelope::request_with_id("sa4", "room.seat", json!({"seat": 4})))
        .await
        .unwrap();
    let (ok, data) = recv_resp(&mut alice, "sa4").await;
    assert!(ok);
    assert!(data["room"]["seats"][1]["occupant"].is_null());
    assert_eq!(data["room"]["seats"][3]["occupant"]["name"], json!("alice"));

    alice
        .send(&Envelope::request_with_id("sa0", "room.seat", json!({"seat": null})))
        .await
        .unwrap();
    let (ok, data) = recv_resp(&mut alice, "sa0").await;
    assert!(ok);
    assert!(data["seat"].is_null());
    assert_eq!(data["room"]["player_count"], json!(1));
    assert_eq!(data["room"]["spectator_count"], json!(1));

    alice
        .send(&Envelope::request_with_id("sa3", "room.seat", json!({"seat": 3})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut alice, "sa3").await;
    assert!(ok);

    // 3. Ready up -> match starts; watcher enters mid-game and sees live state with blind cards hidden
    alice
        .send(&Envelope::request_with_id("ra", "room.ready", json!({})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut alice, "ra").await;
    assert!(ok);
    bob.send(&Envelope::request_with_id("rb", "room.ready", json!({})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut bob, "rb").await;
    assert!(ok);

    let first_turn = loop {
        if let Envelope::Event { event, data } = alice.recv().await.unwrap().unwrap()
            && event == "game.state"
        {
            break data["view"]["current_player"].as_str().unwrap().to_string();
        }
    };

    // Watcher joins Room #0 while PLAYING
    watcher
        .send(&Envelope::request_with_id("jw", "room.join", json!({"room_id": 0})))
        .await
        .unwrap();
    let mut saw_join_ok = false;
    let mut saw_live_state = false;
    while !(saw_join_ok && saw_live_state) {
        match tokio::time::timeout(std::time::Duration::from_secs(5), watcher.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            Envelope::Response { id, ok, data, .. } if id == "jw" => {
                assert!(ok);
                assert_eq!(data["room"]["status"], json!("PLAYING"));
                saw_join_ok = true;
            }
            Envelope::Event { event, data } if event == "game.state" => {
                assert_eq!(data["view"]["game"], json!("Splendor"));
                saw_live_state = true;
            }
            _ => {}
        }
    }

    // Watcher cannot submit actions or sit down while PLAYING
    watcher
        .send(&Envelope::request_with_id(
            "wa",
            "game.action",
            json!({"action": {"type": "pass"}}),
        ))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "wa").await;
    assert!(!ok);

    watcher
        .send(&Envelope::request_with_id("ws", "room.seat", json!({"seat": 2})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "ws").await;
    assert!(!ok);

    // Active player blind-reserves Tier 1 -> watcher receives live push with hidden=true
    let active_stream = if first_turn == "alice" { &mut alice } else { &mut bob };
    active_stream
        .send(&Envelope::request_with_id(
            "br",
            "game.action",
            json!({"action": {"type": "reserve", "tier": 1, "slot": null}}),
        ))
        .await
        .unwrap();
    let (ok, _) = recv_resp(active_stream, "br").await;
    assert!(ok);

    let watcher_view = loop {
        if let Envelope::Event { event, data } =
            tokio::time::timeout(std::time::Duration::from_secs(5), watcher.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            && event == "game.state"
        {
            break data["view"].clone();
        }
    };
    let active_p = watcher_view["players"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == json!(first_turn))
        .unwrap();
    assert_eq!(active_p["reserved"][0]["hidden"], json!(true));

    // Watcher leaving does NOT forfeit Room #0's active match
    watcher
        .send(&Envelope::request_with_id("lw0", "room.leave", json!({})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "lw0").await;
    assert!(ok);
    let snap = lobby.lobby_snapshot().await;
    assert_eq!(snap["rooms"][0]["status"], json!("PLAYING"));

    // 4. Spectator launches an all-bot exhibition match in Room #1 and watches live moves
    watcher
        .send(&Envelope::request_with_id("jw1", "room.join", json!({"room_id": 1})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "jw1").await;
    assert!(ok);

    for bid in ["b1", "b2"] {
        watcher
            .send(&Envelope::request_with_id(
                bid,
                "room.bot_add",
                json!({"target": "0"}),
            ))
            .await
            .unwrap();
        let (ok, _) = recv_resp(&mut watcher, bid).await;
        assert!(ok);
    }

    watcher
        .send(&Envelope::request_with_id("start_bots", "room.ready", json!({})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "start_bots").await;
    assert!(ok);

    // Watcher receives live bot move events in Room #1
    let mut bot_events = 0usize;
    while bot_events < 2 {
        if let Envelope::Event { event, data } =
            tokio::time::timeout(std::time::Duration::from_secs(5), watcher.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            && event == "game.state"
            && data["events"]
                .as_array()
                .map(|a| !a.is_empty())
                .unwrap_or(false)
        {
            bot_events += 1;
        }
    }

    // Last human spectator leaves Room #1 -> bots & match are auto-cleaned
    watcher
        .send(&Envelope::request_with_id("lw1", "room.leave", json!({})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "lw1").await;
    assert!(ok);
    let snap = lobby.lobby_snapshot().await;
    assert_eq!(snap["rooms"][1]["player_count"], json!(0));
    assert_eq!(snap["rooms"][1]["status"], json!("WAITING"));

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_holdem_room_create_alias_and_six_bot_exhibition() {
    async fn recv_resp(stream: &mut JsonStream<TcpStream>, expected_id: &str) -> (bool, serde_json::Value) {
        loop {
            match stream.recv().await.unwrap().unwrap() {
                Envelope::Response { id, ok, data, .. } if id == expected_id => return (ok, data),
                _ => continue,
            }
        }
    }

    let compute = ComputePool::new(2).unwrap();
    let models_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let catalog = boardgame_server::bot::BotCatalog::new("http://127.0.0.1:1", std::time::Duration::from_millis(50))
        .with_models_dir(&models_dir, 16);
    let lobby = LobbyManager::new_with_initial_rooms(
        builtin_game_registry(),
        10,
        10,
        &[("Splendor", 2), ("TexasHoldem", 2)],
        "Splendor",
        None,
        compute,
        catalog,
    );
    let _ = lobby.bot_catalog().refresh(false).await;
    let snap0 = lobby.lobby_snapshot().await;
    assert_eq!(snap0["rooms"][0]["game"], json!("Splendor"));
    assert_eq!(snap0["rooms"][1]["game"], json!("Splendor"));
    assert_eq!(snap0["rooms"][2]["game"], json!("TexasHoldem"));
    assert_eq!(snap0["rooms"][3]["game"], json!("TexasHoldem"));
    let server = Arc::new(GameServer::new(lobby.clone()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    let mut watcher = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    watcher
        .send(&Envelope::request_with_id(
            "l1",
            "auth.login",
            json!({"name": "watcher", "version": PROTOCOL_VERSION}),
        ))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "l1").await;
    assert!(ok);

    // Create a Texas Hold'em room via alias "holdem" (supports 2..=10 seats)
    watcher
        .send(&Envelope::request_with_id("cr", "room.create", json!({"game": "holdem"})))
        .await
        .unwrap();
    let (ok, data) = recv_resp(&mut watcher, "cr").await;
    assert!(ok);
    assert_eq!(data["room"]["game"], json!("TexasHoldem"));
    assert_eq!(data["room"]["min_players"], json!(2));
    assert_eq!(data["room"]["max_players"], json!(10));

    // Bot catalog inside Hold'em room MUST filter out Splendor ONNX bots
    watcher
        .send(&Envelope::request_with_id("bl", "bot.list", json!({})))
        .await
        .unwrap();
    let (ok, bl_data) = recv_resp(&mut watcher, "bl").await;
    assert!(ok);
    let listed_bots = bl_data["bots"].as_array().unwrap();
    assert!(listed_bots.iter().any(|b| b["name"] == json!("heuristic")));
    assert!(
        !listed_bots
            .iter()
            .any(|b| b["name"].as_str().unwrap_or("").starts_with("splendor")),
        "Splendor bots must NOT appear inside a TexasHoldem room: {listed_bots:?}"
    );

    // Configure 2-hand exhibition and add 6 Heuristic bots
    watcher
        .send(&Envelope::request_with_id(
            "cfg",
            "room.config",
            json!({"settings": {"max_hands": 2, "starting_chips": 500, "small_blind": 5}}),
        ))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "cfg").await;
    assert!(ok);

    for i in 0..6 {
        let rid = format!("b{i}");
        watcher
            .send(&Envelope::request_with_id(&rid, "room.bot_add", json!({"target": "0"})))
            .await
            .unwrap();
        let (ok, _) = recv_resp(&mut watcher, &rid).await;
        assert!(ok);
    }

    // Start 6-bot exhibition as spectator and verify hole cards remain hidden
    watcher
        .send(&Envelope::request_with_id("go", "room.ready", json!({})))
        .await
        .unwrap();
    let (ok, _) = recv_resp(&mut watcher, "go").await;
    assert!(ok);

    let mut saw_ended = false;
    let mut saw_hidden_view = false;
    for _ in 0..300 {
        let env = tokio::time::timeout(std::time::Duration::from_secs(10), watcher.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Envelope::Event { event, data } = env {
            if event == "game.state" {
                if let Some(players) = data["view"]["players"].as_array() {
                    if players.iter().any(|p| p["hole"][0]["hidden"] == json!(true)) {
                        saw_hidden_view = true;
                    }
                }
            } else if event == "game.ended" {
                saw_ended = true;
                break;
            }
        }
    }
    assert!(saw_hidden_view, "spectator must not see bots' live hole cards");
    assert!(saw_ended, "6-bot 2-hand Hold'em exhibition must complete cleanly");

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_bounded_outbound_queue_evicts_slow_consumer() {
    let (tx, _rx) = mpsc::channel::<Envelope>(OUTBOUND_QUEUE_CAPACITY);
    let closed = Arc::new(AtomicBool::new(false));
    let evicted = Arc::new(AtomicBool::new(false));
    let notify = Arc::new(Notify::new());
    let handle = ClientHandle::new(
        1,
        "127.0.0.1:9999".parse().unwrap(),
        tx,
        closed.clone(),
        evicted.clone(),
        notify.clone(),
    );

    let notified = notify.notified();
    for i in 0..OUTBOUND_QUEUE_CAPACITY {
        assert!(
            handle.push("chat.message", json!({ "seq": i })),
            "messages within queue capacity must succeed"
        );
    }
    assert!(!handle.is_closed());
    assert!(!handle.is_evicted());

    // Exceeding bounded capacity immediately evicts the slow consumer without blocking.
    assert!(!handle.push("chat.message", json!({ "seq": OUTBOUND_QUEUE_CAPACITY })));
    assert!(handle.is_closed());
    assert!(handle.is_evicted());
    tokio::time::timeout(Duration::from_millis(50), notified)
        .await
        .expect("eviction must immediately wake the connection loop");
}

#[tokio::test]
async fn test_lobby_snapshot_pagination_budget_and_dynamic_room_gc() {
    let pool = ComputePool::new(2).unwrap();
    let catalog =
        boardgame_server::bot::BotCatalog::new("http://127.0.0.1:1", Duration::from_millis(50));
    let lobby = LobbyManager::new_with_initial_rooms(
        builtin_game_registry(),
        10,
        10,
        &[("Splendor", 2), ("TexasHoldem", 1)],
        "Splendor",
        None,
        pool,
        catalog,
    );
    let server = Arc::new(GameServer::new(lobby.clone()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    let mut alice = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    alice
        .send(&Envelope::request_with_id(
            "l1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice"}),
        ))
        .await
        .unwrap();
    let res = alice.recv().await.unwrap().unwrap();
    assert!(matches!(res, Envelope::Response { ok: true, .. }));

    // Dynamic room creation adds Room #3
    alice
        .send(&Envelope::request_with_id(
            "cr1",
            "room.create",
            json!({"game": "Splendor"}),
        ))
        .await
        .unwrap();
    let dyn_rid = loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap()
            && id == "cr1"
        {
            assert!(ok);
            break data["room"]["room_id"].as_u64().unwrap();
        }
    };
    assert_eq!(dyn_rid, 3);

    // Lean lobby projection + enforced pagination + game filter on lobby.state
    alice
        .send(&Envelope::request_with_id(
            "ls1",
            "lobby.state",
            json!({"game": "Splendor", "offset": 1, "limit": 1}),
        ))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap()
            && id == "ls1"
        {
            assert!(ok);
            assert_eq!(data["total_rooms"], json!(3));
            assert_eq!(data["rooms"].as_array().unwrap().len(), 1);
            assert_eq!(data["rooms"][0]["room_id"], json!(1));
            // Lean lobby summary strips verbose per-room detail fields
            assert!(data["rooms"][0].get("config_help").is_none());
            assert!(data["rooms"][0].get("seats").is_none());
            assert!(data["rooms"][0].get("spectators").is_none());
            assert_eq!(data["has_more_rooms"], json!(true));
            break;
        }
    }

    // Enforced default pagination clamps oversized limits to MAX_LOBBY_ROOM_LIMIT
    let clamped_snap = lobby.lobby_snapshot_page(0, 9999, 0, 9999, None);
    assert_eq!(clamped_snap["limit"], json!(boardgame_server::lobby::MAX_LOBBY_ROOM_LIMIT));
    assert_eq!(clamped_snap["has_more_rooms"], json!(false));

    // Leaving the dynamic room auto-GCs it, while initial rooms (#0..#2) stay permanent
    alice
        .send(&Envelope::request_with_id("lv1", "room.leave", json!({})))
        .await
        .unwrap();
    loop {
        if let Envelope::Response { id, ok, data, .. } = alice.recv().await.unwrap().unwrap()
            && id == "lv1"
        {
            assert!(ok);
            let rooms = data["lobby"]["rooms"].as_array().unwrap();
            assert_eq!(rooms.len(), 3);
            assert!(rooms.iter().all(|r| r["room_id"] != json!(dyn_rid)));
            break;
        }
    }

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_bot_catalog_init_once_refresh_and_onnx_reload() {
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let tag_hits = Arc::new(AtomicUsize::new(0));
    let hits_c = tag_hits.clone();

    let mock_task = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = mock_listener.accept().await else {
                break;
            };
            let hits = hits_c.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8 * 1024];
                let _ = sock.read(&mut buf).await;
                hits.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(30)).await;
                let body = r#"{"models":[{"name":"qwen3:8b","size":5368709120}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });

    let pool = ComputePool::new(2).unwrap();
    let models_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let catalog = boardgame_server::bot::BotCatalog::new(format!("http://{mock_addr}"), Duration::from_secs(2))
        .with_models_dir(&models_dir, 16)
        .with_compute_pool(pool);

    // 1. Heuristic fast-path and read-only list_available NEVER hit Ollama /api/tags
    let (h_entry, _) = catalog.create_bot_for_game("0", Some("Splendor")).await.unwrap();
    assert_eq!(h_entry.name, "heuristic");
    let futs: Vec<_> = (0..8)
        .map(|_| {
            let c = catalog.clone();
            tokio::spawn(async move { c.list_available_for_game(Some("Splendor")).await })
        })
        .collect();
    for f in futs {
        let snap = f.await.unwrap();
        assert_eq!(snap.ollama_model_count, 0);
    }
    assert_eq!(
        tag_hits.load(Ordering::SeqCst),
        0,
        "client bot.list must be strictly read-only and never probe Ollama"
    );

    // 2. Explicit admin refresh probes Ollama once and verifies ONNX cache; subsequent reads stay zero-IO
    let snap_after = catalog.refresh(false).await;
    assert!(snap_after.ollama_online);
    assert_eq!(snap_after.ollama_model_count, 1);
    assert_eq!(tag_hits.load(Ordering::SeqCst), 1);

    let cached_snap = catalog.list_available_for_game(Some("Splendor")).await;
    assert!(cached_snap.ollama_online);
    assert_eq!(cached_snap.ollama_model_count, 1);
    assert_eq!(tag_hits.load(Ordering::SeqCst), 1);

    // 3. Another explicit admin refresh re-probes Ollama and re-verifies ONNX cache
    let fresh = catalog.refresh(false).await;
    assert!(fresh.ollama_online);
    assert_eq!(tag_hits.load(Ordering::SeqCst), 2);

    // 4. Concurrent ONNX loads share one Arc; unchanged refresh keeps it warm; force reload replaces it
    if models_dir.join("splendor/splendor_ppo_2.onnx").is_file()
        || models_dir.join("splendor_ppo_2.onnx").is_file()
    {
        let load_futs: Vec<_> = (0..4)
            .map(|_| {
                let c = catalog.clone();
                tokio::spawn(async move {
                    c.create_bot_for_game("splendor_ppo_2", Some("Splendor"))
                        .await
                        .unwrap()
                })
            })
            .collect();
        let mut agents = Vec::new();
        for f in load_futs {
            agents.push(f.await.unwrap().1);
        }
        for agent in &agents[1..] {
            assert!(Arc::ptr_eq(&agents[0], agent), "concurrent ONNX loads must share one Arc");
        }

        // Unchanged file: normal refresh keeps the warm Arc in memory
        let _ = catalog.refresh(false).await;
        let (_, after_soft_refresh) = catalog
            .create_bot_for_game("splendor_ppo_2", Some("Splendor"))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&agents[0], &after_soft_refresh));

        // Forced reload: evicts cache so new rooms get a freshly loaded Arc while old Arc stays valid
        let _ = catalog.refresh(true).await;
        let (_, after_force_refresh) = catalog
            .create_bot_for_game("splendor_ppo_2", Some("Splendor"))
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&agents[0], &after_force_refresh));
    }

    mock_task.abort();
}

#[tokio::test]
async fn test_connection_hardening_limits_timeouts_and_rate_limit() {
    use boardgame_protocol::ERR_RATE_LIMIT;
    use boardgame_server::ServerSecurityConfig;

    let pool = ComputePool::new(2).unwrap();
    let catalog =
        boardgame_server::bot::BotCatalog::new("http://127.0.0.1:1", Duration::from_millis(50));
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        1,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let security = ServerSecurityConfig {
        max_connections: 10,
        max_unauth_connections: 1,
        login_timeout: Duration::from_millis(250),
        idle_timeout: Duration::from_millis(400),
        rate_limit_per_sec: 5.0,
        rate_limit_burst: 3.0,
        rate_limit_max_strikes: 3,
    };
    let server = Arc::new(GameServer::new(lobby.clone()).with_security_config(security));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    // 1. max_unauth_connections=1: first idle unauth socket occupies slot; second is rejected immediately.
    let mut slowloris1 = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    tokio::time::sleep(Duration::from_millis(30)).await;
    let mut slowloris2 = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    let second_eof = tokio::time::timeout(Duration::from_millis(200), slowloris2.recv())
        .await
        .expect("rejected unauth socket should close promptly");
    assert!(matches!(second_eof, Ok(None) | Err(_)));

    // 2. login_timeout evicts slowloris1 after ~250ms.
    let mut saw_login_timeout_close = false;
    for _ in 0..3 {
        match tokio::time::timeout(Duration::from_millis(500), slowloris1.recv()).await {
            Ok(Ok(Some(Envelope::Event { event, .. }))) if event == "server.closed" => {
                saw_login_timeout_close = true;
            }
            Ok(Ok(None)) | Ok(Err(_)) => {
                saw_login_timeout_close = true;
                break;
            }
            _ => break,
        }
    }
    assert!(saw_login_timeout_close, "unauthenticated peer must be evicted on login_timeout");

    // 3. Authenticated peer kept alive by ping, then evicted once idle past idle_timeout.
    let mut pinger = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    pinger
        .send(&Envelope::request_with_id(
            "l1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "pinger"}),
        ))
        .await
        .unwrap();
    let res = pinger.recv().await.unwrap().unwrap();
    assert!(matches!(res, Envelope::Response { ok: true, .. }));

    // Send pings every 200ms (< 400ms idle_timeout) -> stays alive past 500ms total.
    for i in 0..3 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        pinger
            .send(&Envelope::request_with_id(format!("p{i}"), "ping", json!({})))
            .await
            .unwrap();
        let resp = pinger.recv().await.unwrap().unwrap();
        assert!(matches!(resp, Envelope::Response { ok: true, .. }));
    }

    // Now stay silent past 400ms -> server kicks on idle timeout.
    let mut saw_idle_close = false;
    for _ in 0..3 {
        match tokio::time::timeout(Duration::from_millis(700), pinger.recv()).await {
            Ok(Ok(Some(Envelope::Event { event, data }))) if event == "server.closed" => {
                assert!(data["reason"].as_str().unwrap_or("").contains("Idle"));
                saw_idle_close = true;
            }
            Ok(Ok(None)) | Ok(Err(_)) => {
                saw_idle_close = true;
                break;
            }
            _ => break,
        }
    }
    assert!(saw_idle_close, "silent authenticated peer must be evicted on idle_timeout");

    // 4. Token-bucket rate limiter returns ERR_RATE_LIMIT then kicks sustained abuser.
    let mut flooder = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    flooder
        .send(&Envelope::request_with_id(
            "fl",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "flooder"}),
        ))
        .await
        .unwrap();
    let _ = flooder.recv().await.unwrap().unwrap();

    for i in 0..8 {
        let _ = flooder
            .send(&Envelope::request_with_id(format!("f{i}"), "ping", json!({})))
            .await;
    }
    let mut saw_rate_limit_err = false;
    let mut saw_flood_kick = false;
    for _ in 0..12 {
        match tokio::time::timeout(Duration::from_millis(400), flooder.recv()).await {
            Ok(Ok(Some(Envelope::Response { ok: false, error: Some(e), .. })))
                if e.code == ERR_RATE_LIMIT =>
            {
                saw_rate_limit_err = true;
            }
            Ok(Ok(Some(Envelope::Event { event, .. }))) if event == "server.closed" => {
                saw_flood_kick = true;
            }
            Ok(Ok(None)) | Ok(Err(_)) => {
                saw_flood_kick = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_rate_limit_err, "rate limiter must emit RATE_LIMITED error");
    assert!(saw_flood_kick, "sustained rate limit abuser must be kicked");

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_session_token_reconnect_impostor_rejection_takeover_and_grace_expiry() {
    use boardgame_protocol::ERR_AUTH;

    async fn recv_resp(stream: &mut JsonStream<TcpStream>, expected_id: &str) -> (bool, serde_json::Value, Option<String>) {
        loop {
            match tokio::time::timeout(Duration::from_secs(5), stream.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            {
                Envelope::Response { id, ok, data, error } if id == expected_id => {
                    return (ok, data, error.map(|e| e.code));
                }
                _ => continue,
            }
        }
    }

    let pool = ComputePool::new(2).unwrap();
    let catalog =
        boardgame_server::bot::BotCatalog::new("http://127.0.0.1:1", Duration::from_millis(50));
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        1,
        "Splendor",
        None,
        pool,
        catalog,
    );
    lobby.set_reconnect_grace_sec(1);
    let server = Arc::new(GameServer::new(lobby.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    // Alice & Bob login and start a Splendor match in Room #0.
    let mut alice = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    let mut bob = JsonStream::new(TcpStream::connect(addr).await.unwrap());

    alice
        .send(&Envelope::request_with_id(
            "la",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice"}),
        ))
        .await
        .unwrap();
    let (ok, la_data, _) = recv_resp(&mut alice, "la").await;
    assert!(ok);
    let alice_token = la_data["session_token"].as_str().unwrap().to_string();
    assert_eq!(alice_token.len(), 64);
    assert_eq!(la_data["resumed"], json!(false));

    bob.send(&Envelope::request_with_id(
        "lb",
        "auth.login",
        json!({"version": PROTOCOL_VERSION, "name": "bob"}),
    ))
    .await
    .unwrap();
    let (ok, lb_data, _) = recv_resp(&mut bob, "lb").await;
    assert!(ok);
    let bob_token = lb_data["session_token"].as_str().unwrap().to_string();

    for (stream, id, seat) in [(&mut alice, "ja", 1), (&mut bob, "jb", 2)] {
        stream
            .send(&Envelope::request_with_id(id, "room.join", json!({"room_id": 0, "seat": seat})))
            .await
            .unwrap();
        let (ok, _, _) = recv_resp(stream, id).await;
        assert!(ok);
    }
    alice.send(&Envelope::request_with_id("ra", "room.ready", json!({}))).await.unwrap();
    let (ok, _, _) = recv_resp(&mut alice, "ra").await;
    assert!(ok);
    bob.send(&Envelope::request_with_id("rb", "room.ready", json!({}))).await.unwrap();

    // Wait for initial game.state on both Alice and Bob (Bob's game.state arrives before rb reply).
    let mut bob_state: Option<serde_json::Value> = None;
    let mut saw_rb_ok = false;
    while !(saw_rb_ok && bob_state.is_some()) {
        match tokio::time::timeout(Duration::from_secs(3), bob.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            Envelope::Response { id, ok, .. } if id == "rb" => {
                assert!(ok);
                saw_rb_ok = true;
            }
            Envelope::Event { event, data } if event == "game.state" => {
                bob_state = Some(data);
            }
            _ => {}
        }
    }
    let alice_state = loop {
        if let Envelope::Event { event, data } =
            tokio::time::timeout(Duration::from_secs(3), alice.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            && event == "game.state"
        {
            break data;
        }
    };
    let saw_legal_actions = [&alice_state, bob_state.as_ref().unwrap()]
        .iter()
        .any(|st| !st["legal_actions"].as_array().unwrap().is_empty());
    assert!(saw_legal_actions, "active actor must receive game-agnostic legal_actions");

    // 1. Alice drops TCP unexpectedly -> match stays PLAYING during grace period.
    drop(alice);
    let disc_notice = loop {
        if let Envelope::Event { event, data } =
            tokio::time::timeout(Duration::from_secs(3), bob.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            && event == "room.updated"
            && data["notice"].as_str().unwrap_or("").contains("disconnected")
        {
            break data;
        }
    };
    assert_eq!(disc_notice["room"]["status"], json!("PLAYING"));
    let alice_seat = disc_notice["room"]["players"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == json!("alice"))
        .unwrap();
    assert_eq!(alice_seat["disconnected"], json!(true));

    // 2. Impostor attempting to claim 'alice' without or with wrong session_token is rejected.
    let mut impostor = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    impostor
        .send(&Envelope::request_with_id(
            "imp",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice", "session_token": "wrong"}),
        ))
        .await
        .unwrap();
    let (ok, _, code) = recv_resp(&mut impostor, "imp").await;
    assert!(!ok);
    assert_eq!(code.as_deref(), Some(ERR_AUTH));
    drop(impostor);

    // 3. Real Alice reconnects with valid session_token -> resumes seat & receives full game.state!
    let mut alice2 = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    alice2
        .send(&Envelope::request_with_id(
            "re1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "alice", "session_token": alice_token}),
        ))
        .await
        .unwrap();
    let mut saw_resumed_resp = false;
    let mut saw_replayed_state = false;
    while !(saw_resumed_resp && saw_replayed_state) {
        match tokio::time::timeout(Duration::from_secs(3), alice2.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            Envelope::Response { id, ok, data, .. } if id == "re1" => {
                assert!(ok);
                assert_eq!(data["resumed"], json!(true));
                assert_eq!(data["room"]["status"], json!("PLAYING"));
                saw_resumed_resp = true;
            }
            Envelope::Event { event, data } if event == "game.state" => {
                assert_eq!(data["game"], json!("Splendor"));
                assert!(data["rules_prompt"].as_str().is_some_and(|s| !s.is_empty()));
                saw_replayed_state = true;
            }
            _ => {}
        }
    }

    // 4. Online session takeover: Bob connects on a second socket with bob_token -> old socket kicked, match preserved.
    let mut bob2 = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    bob2.send(&Envelope::request_with_id(
        "bt",
        "auth.login",
        json!({"version": PROTOCOL_VERSION, "name": "bob", "session_token": bob_token}),
    ))
    .await
    .unwrap();
    let (ok, bt_data, _) = recv_resp(&mut bob2, "bt").await;
    assert!(ok);
    assert_eq!(bt_data["resumed"], json!(true));
    drop(bob);

    // 5. Alice drops again and does NOT reconnect within 1s grace -> match forfeits & finishes.
    drop(alice2);
    let saw_forfeit_end = loop {
        match tokio::time::timeout(Duration::from_secs(4), bob2.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            Envelope::Event { event, .. } if event == "game.ended" => break true,
            _ => continue,
        }
    };
    assert!(saw_forfeit_end, "grace period expiry must forfeit match cleanly");

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_server_tls_handshake_and_encrypted_gameplay() {
    use boardgame_server::tls::acceptor_from_pem;
    use rustls::pki_types::ServerName;
    use tokio_rustls::TlsConnector;

    let ck = rcgen::generate_simple_self_signed(vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
    ])
    .unwrap();
    let cert_pem = ck.cert.pem();
    let key_pem = ck.signing_key.serialize_pem();
    let acceptor = acceptor_from_pem(cert_pem.as_bytes(), key_pem.as_bytes()).unwrap();

    let pool = ComputePool::new(2).unwrap();
    let catalog =
        boardgame_server::bot::BotCatalog::new("http://127.0.0.1:1", Duration::from_millis(50));
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        1,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let server = Arc::new(GameServer::new(lobby.clone()).with_tls(acceptor));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    // 1. Plaintext client fails against TLS server.
    let mut plain = JsonStream::new(TcpStream::connect(addr).await.unwrap());
    let _ = plain
        .send(&Envelope::request_with_id(
            "p1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "plain"}),
        ))
        .await;
    let plain_res = tokio::time::timeout(Duration::from_secs(2), plain.recv())
        .await
        .expect("plaintext peer must fail promptly against TLS server");
    assert!(matches!(plain_res, Ok(None) | Err(_)));

    // 2. TLS client trusting the ephemeral CA succeeds cleanly.
    let mut roots = rustls::RootCertStore::empty();
    for cert in rustls_pemfile::certs(&mut std::io::BufReader::new(cert_pem.as_bytes())) {
        roots.add(cert.unwrap()).unwrap();
    }
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let client_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = TlsConnector::from(Arc::new(client_cfg));
    let tcp = TcpStream::connect(addr).await.unwrap();
    let tls_stream = connector
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .unwrap();
    let mut tls_client = JsonStream::new(tls_stream);

    tls_client
        .send(&Envelope::request_with_id(
            "t1",
            "auth.login",
            json!({"version": PROTOCOL_VERSION, "name": "tls_alice"}),
        ))
        .await
        .unwrap();
    let resp = tls_client.recv().await.unwrap().unwrap();
    match resp {
        Envelope::Response { id, ok, data, .. } => {
            assert_eq!(id, "t1");
            assert!(ok);
            assert_eq!(data["name"], json!("tls_alice"));
            assert!(data["session_token"].as_str().is_some_and(|t| t.len() == 64));
        }
        other => panic!("expected login response over TLS, got {other:?}"),
    }

    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}

#[tokio::test]
async fn test_builtin_corrupt_quarantine_no_auto_models_and_admin_model_add_rm() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let tmp_cache = std::env::temp_dir().join(format!(
        "boardgame-cache-admin-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_cache);
    let sp_cache = tmp_cache.join("splendor");
    std::fs::create_dir_all(&sp_cache).unwrap();

    // Plant a corrupted built-in ONNX file in cache.
    let corrupt_path = sp_cache.join("splendor_ppo_2.onnx");
    std::fs::write(&corrupt_path, b"corrupted-not-valid-onnx").unwrap();

    let pool = ComputePool::new(2).unwrap();
    let catalog = boardgame_server::bot::BotCatalog::new(
        "http://127.0.0.1:1",
        Duration::from_millis(50),
    )
    .with_models_dir(&tmp_cache, 16);
    let lobby = LobbyManager::new(
        builtin_game_registry(),
        10,
        10,
        1,
        "Splendor",
        None,
        pool,
        catalog,
    );
    let server = Arc::new(GameServer::new(lobby.clone()));

    // 1. `--no-auto-models` (`sync_startup(false)`) does NOT load or quarantine anything.
    lobby.bot_catalog().sync_startup(false).await;
    assert_eq!(lobby.bot_catalog().snapshot_for_game(None).onnx_model_count, 0);
    assert!(corrupt_path.is_file());

    // 2. Admin `refresh` verifies cache -> detects hash mismatch, renames corrupt file, logs warning!
    let _ = server.execute_admin_command("refresh").await;
    assert!(
        !corrupt_path.exists(),
        "corrupt cached ONNX must be renamed away on hash mismatch"
    );
    let quarantined = std::fs::read_dir(&sp_cache)
        .unwrap()
        .flatten()
        .any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("splendor_ppo_2.onnx.corrupt."))
        });
    assert!(quarantined, "renamed .corrupt.<ts> file must exist in cache");

    let status_out = server.execute_admin_command("model status").await;
    assert!(status_out.contains("splendor_ppo_2"), "{status_out}");
    assert!(status_out.contains("ERROR:"), "{status_out}");
    assert!(status_out.contains("Recent Model Events & Warnings"), "{status_out}");

    // 3. Admin `model add` (direct local path + HTTP URL + `--meta`) & `model rm` when local ONNX is available.
    let repo_onnx = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/splendor/splendor_ppo_2.onnx");
    if repo_onnx.is_file() {
        // 3a. Direct local path with optional quoted description -> auto-detects params & file size.
        let add_cmd = format!(
            "model add Splendor \"{}\" --name local_custom \"Custom local bot\"",
            repo_onnx.display()
        );
        let add_out = server.execute_admin_command(&add_cmd).await;
        assert!(add_out.contains("Added ONNX model 'local_custom'"), "{add_out}");
        assert!(add_out.contains("params"), "{add_out}");
        assert!(add_out.contains("MB"), "{add_out}");
        assert!(add_out.contains("obs=541 -> act=72"), "{add_out}");

        let snap = lobby.bot_catalog().snapshot_for_game(Some("Splendor"));
        assert!(snap.bots.iter().any(|b| b.name == "local_custom"));
        // Filtered out of TexasHoldem rooms!
        let hd_snap = lobby.bot_catalog().snapshot_for_game(Some("TexasHoldem"));
        assert!(!hd_snap.bots.iter().any(|b| b.name == "local_custom"));

        // 3b. Direct HTTP URL download + auto-inspection + `--meta` manifest with SHA-256.
        let onnx_bytes = Arc::new(std::fs::read(&repo_onnx).unwrap());
        let onnx_sha = boardgame_server::model_zoo::compute_sha256_hex(&repo_onnx).unwrap();
        let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_addr = http_listener.local_addr().unwrap();
        let bytes_c = onnx_bytes.clone();
        let http_task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = http_listener.accept().await else {
                    break;
                };
                let body = bytes_c.clone();
                tokio::spawn(async move {
                    let mut req_buf = vec![0u8; 4096];
                    let _ = sock.read(&mut req_buf).await;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                });
            }
        });

        let url_cmd = format!("model add Splendor http://{http_addr}/remote_sp.onnx");
        let url_out = server.execute_admin_command(&url_cmd).await;
        assert!(url_out.contains("Added ONNX model 'remote_sp'"), "{url_out}");
        assert!(sp_cache.join("remote_sp.onnx").is_file());

        let meta_path = tmp_cache.join("meta_sp.meta.json");
        std::fs::write(
            &meta_path,
            serde_json::to_string_pretty(&json!({
                "game": "Splendor",
                "description": "Manifest test bot",
                "download_url": format!("http://{http_addr}/meta_sp.onnx"),
                "sha256": onnx_sha,
                "size_bytes": onnx_bytes.len(),
            }))
            .unwrap(),
        )
        .unwrap();
        let meta_cmd = format!("model add --meta \"{}\"", meta_path.display());
        let meta_out = server.execute_admin_command(&meta_cmd).await;
        assert!(meta_out.contains("Added ONNX model 'meta_sp'"), "{meta_out}");

        // 3c. Admin `model rm` unregisters cleanly.
        let rm_out = server.execute_admin_command("model rm local_custom").await;
        assert!(rm_out.contains("Removed ONNX model 'local_custom'"), "{rm_out}");
        assert!(
            !lobby
                .bot_catalog()
                .snapshot_for_game(Some("Splendor"))
                .bots
                .iter()
                .any(|b| b.name == "local_custom")
        );

        http_task.abort();
    }

    let _ = std::fs::remove_dir_all(&tmp_cache);
}
