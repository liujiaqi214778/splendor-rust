//! End-to-end TCP integration tests for `boardgame-server`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use boardgame_protocol::{Envelope, JsonStream, PROTOCOL_VERSION};
use boardgame_server::{ComputePool, GameServer};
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
    let lobby = LobbyManager::new(10, 10, 2, "Splendor", None, pool, catalog);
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
    let lobby = LobbyManager::new(10, 10, 2, "Splendor", None, pool, catalog);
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
    let lobby = LobbyManager::new(10, 10, 2, "Splendor", None, pool, catalog);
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

    // 1. bot.list discovers local ONNX model alongside heuristic
    alice
        .send(&Envelope::request_with_id("bl", "bot.list", json!({})))
        .await
        .unwrap();
    if let Envelope::Response { ok, data, .. } = alice.recv().await.unwrap().unwrap() {
        assert!(ok);
        let bots = data["bots"].as_array().unwrap();
        assert!(bots.iter().any(|b| b["name"] == json!(target_model)));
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
    let lobby = LobbyManager::new(10, 10, 2, "Splendor", None, pool, catalog);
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
        10,
        10,
        &[("Splendor", 2), ("TexasHoldem", 2)],
        "Splendor",
        None,
        compute,
        catalog,
    );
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

    // 1. Heuristic fast-path avoids hitting Ollama /api/tags completely
    let (h_entry, _) = catalog.create_bot_for_game("0", Some("Splendor")).await.unwrap();
    assert_eq!(h_entry.name, "heuristic");
    assert_eq!(tag_hits.load(Ordering::SeqCst), 0);

    // 2. 8 concurrent list_available calls coalesce into 1 single init probe, and subsequent calls reuse cache
    let futs: Vec<_> = (0..8)
        .map(|_| {
            let c = catalog.clone();
            tokio::spawn(async move { c.list_available_for_game(Some("Splendor")).await })
        })
        .collect();
    for f in futs {
        let snap = f.await.unwrap();
        assert!(snap.ollama_online);
        assert_eq!(snap.ollama_model_count, 1);
    }
    let _ = catalog.list_available_for_game(Some("Splendor")).await;
    assert_eq!(tag_hits.load(Ordering::SeqCst), 1);

    // 3. Explicit admin refresh re-probes Ollama and re-scans ONNX dir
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
