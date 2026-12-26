//! Tokio multi-threaded async TCP server library.

pub mod bot;
pub mod lobby;
pub mod room;
pub mod session;

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use boardgame_protocol::transport::{read_envelope, write_envelope};
use boardgame_protocol::{Envelope, PROTOCOL_VERSION, ProtocolError};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc};
use tracing::{info, warn};

use crate::lobby::LobbyManager;
use crate::session::ClientHandle;

pub struct GameServer {
    pub lobby: Arc<LobbyManager>,
    next_conn_id: Arc<AtomicU64>,
    shutdown_notify: Arc<Notify>,
}

impl GameServer {
    pub fn new(lobby: Arc<LobbyManager>) -> Self {
        Self {
            lobby,
            next_conn_id: Arc::new(AtomicU64::new(1)),
            shutdown_notify: Arc::new(Notify::new()),
        }
    }

    pub fn shutdown_handle(&self) -> Arc<Notify> {
        self.shutdown_notify.clone()
    }

    /// Bind and accept connections until notified to shut down.
    pub async fn serve_listener(&self, listener: TcpListener) -> std::io::Result<()> {
        let local_addr = listener.local_addr()?;
        info!(
            "Rust Board Game Server (protocol v{PROTOCOL_VERSION}) listening on {local_addr} (CPU pool: {} threads)",
            self.lobby.compute_pool().num_threads()
        );

        loop {
            tokio::select! {
                _ = self.shutdown_notify.notified() => {
                    info!("Shutdown signal received.");
                    break;
                }
                accept_res = listener.accept() => {
                    match accept_res {
                        Ok((stream, peer)) => {
                            let conn_id = self.next_conn_id.fetch_add(1, Ordering::Relaxed);
                            let lobby = self.lobby.clone();
                            tokio::spawn(async move {
                                handle_connection(conn_id, peer, stream, lobby).await;
                            });
                        }
                        Err(e) => {
                            warn!("Accept error: {e}");
                        }
                    }
                }
            }
        }

        self.lobby.shutdown().await;
        Ok(())
    }

    pub async fn execute_admin_command(&self, raw_line: &str) -> String {
        let parts: Vec<&str> = raw_line.split_whitespace().collect();
        if parts.is_empty() {
            return String::new();
        }
        let cmd = parts[0].to_lowercase();
        let args = &parts[1..];

        match cmd.as_str() {
            "help" => {
                "Admin commands: report [-h|p|b|r|a] | ollama <args...> | lock | unlock | kick <user...> | kickall | quit"
                    .to_string()
            }
            "report" => self.lobby.format_report(args.first().copied()).await,
            "ollama" => self.run_admin_ollama(args).await,
            "lock" => {
                self.lobby.set_locked(true).await;
                "Server locked (new logins rejected).".to_string()
            }
            "unlock" => {
                self.lobby.set_locked(false).await;
                "Server unlocked.".to_string()
            }
            "kick" => {
                if args.is_empty() {
                    return "Usage: kick <username...>".to_string();
                }
                let mut results = Vec::new();
                for target in args {
                    if self
                        .lobby
                        .kick_player(target, "Kicked by server administrator")
                        .await
                    {
                        results.push(format!("Kicked {target}"));
                    } else {
                        results.push(format!("No such user: {target}"));
                    }
                }
                results.join("; ")
            }
            "kickall" => {
                self.lobby.kick_all("Kicked by administrator").await;
                "All online players kicked.".to_string()
            }
            "quit" | "exit" => {
                self.shutdown_notify.notify_waiters();
                "Shutting down server...".to_string()
            }
            _ => format!("Unknown admin command '{cmd}'. Type 'help' for commands."),
        }
    }

    async fn run_admin_ollama(&self, args: &[&str]) -> String {
        if args.is_empty() {
            return "Usage: ollama <list|ps|show <model>|pull <model>|rm <model>|--version>".to_string();
        }
        let sub = args[0].to_lowercase();
        if matches!(sub.as_str(), "serve" | "start" | "run") {
            return format!(
                "Interactive/long-running 'ollama {sub}' is blocked inside the admin console to avoid locking stdin. Run it in a separate terminal."
            );
        }
        let ollama_host = self.lobby.ollama_url().to_string();
        let output = tokio::process::Command::new("ollama")
            .args(args)
            .env("OLLAMA_HOST", &ollama_host)
            .output()
            .await;

        match output {
            Ok(out) => {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let mut combined = String::new();
                if !stdout.trim().is_empty() {
                    combined.push_str(stdout.trim_end());
                }
                if !stderr.trim().is_empty() {
                    if !combined.is_empty() {
                        combined.push('\n');
                    }
                    combined.push_str(stderr.trim_end());
                }
                if combined.is_empty() {
                    if out.status.success() {
                        "(ok)".to_string()
                    } else {
                        format!("ollama exited with status {}", out.status)
                    }
                } else {
                    combined
                }
            }
            Err(e) => format!("Failed to execute 'ollama': {e} (is Ollama installed and on PATH?)"),
        }
    }
}

async fn handle_connection(
    conn_id: u64,
    peer: SocketAddr,
    stream: TcpStream,
    lobby: Arc<LobbyManager>,
) {
    let _ = stream.set_nodelay(true);
    let (mut reader, mut writer) = stream.into_split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Envelope>();
    let closed = Arc::new(AtomicBool::new(false));
    let handle = ClientHandle::new(conn_id, peer, tx, closed.clone());

    let writer_closed = closed.clone();
    let writer_task = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            if write_envelope(&mut writer, &env).await.is_err() {
                break;
            }
            if writer_closed.load(Ordering::Relaxed) {
                break;
            }
        }
    });

    loop {
        if closed.load(Ordering::Relaxed) {
            break;
        }
        match read_envelope(&mut reader).await {
            Ok(Some(Envelope::Request { id, action, data })) => {
                if action == "auth.logout" {
                    break;
                }
                lobby.handle_request(&handle, &id, &action, data).await;
            }
            Ok(Some(_)) => continue,
            Ok(None) => break,
            Err(ProtocolError::Io(_)) => break,
            Err(err) => {
                warn!("Protocol error from {peer}: {err}");
                break;
            }
        }
    }

    closed.store(true, Ordering::Relaxed);
    lobby.disconnect(conn_id).await;
    drop(handle);
    let _ = writer_task.await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use boardgame_engine::ComputePool;
    use boardgame_protocol::JsonStream;
    use serde_json::json;

    #[tokio::test]
    async fn test_server_room_config_blind_view_and_timeout() {
        let pool = ComputePool::new(2).unwrap();
        let catalog = crate::bot::BotCatalog::new(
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

        // Alice joins Room #0 & sets turn_timeout=1, target_score=12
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
            .send(&Envelope::request_with_id(
                "c1",
                "room.config",
                json!({"settings": {"timeout": "1", "target_score": "12"}}),
            ))
            .await
            .unwrap();
        let cfg_res = alice.recv().await.unwrap().unwrap();
        if let Envelope::Response { ok, data, .. } = cfg_res {
            assert!(ok);
            assert_eq!(data["room"]["config"]["turn_timeout"], json!(1));
            assert_eq!(data["room"]["config"]["target_score"], json!(12));
        } else {
            panic!("Expected response for room.config");
        }

        // Bob joins Room #0 & both ready
        bob.send(&Envelope::request_with_id(
            "j2",
            "room.join",
            json!({"room_id": 0}),
        ))
        .await
        .unwrap();
        let _ = bob.recv().await.unwrap().unwrap();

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
        let catalog = crate::bot::BotCatalog::new(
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

        // 2. Join Room #0, add bot by numeric ID "1" (qwen3:8b), and ready up -> starts match
        alice
            .send(&Envelope::request_with_id("j1", "room.join", json!({"room_id": 0})))
            .await
            .unwrap();
        let _ = alice.recv().await.unwrap().unwrap();

        alice
            .send(&Envelope::request_with_id("ba", "room.bot_add", json!({"target": "1"})))
            .await
            .unwrap();
        if let Envelope::Response { ok, data, .. } = alice.recv().await.unwrap().unwrap() {
            assert!(ok);
            assert_eq!(data["model"], json!("qwen3:8b"));
        } else {
            panic!("Expected room.bot_add response");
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
        if !models_dir.join("splendor_ppo.onnx").is_file() {
            return;
        }

        let pool = ComputePool::new(2).unwrap();
        let catalog = crate::bot::BotCatalog::new(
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

        // 1. bot.list discovers local ONNX model `splendor_ppo` alongside heuristic
        alice
            .send(&Envelope::request_with_id("bl", "bot.list", json!({})))
            .await
            .unwrap();
        if let Envelope::Response { ok, data, .. } = alice.recv().await.unwrap().unwrap() {
            assert!(ok);
            let bots = data["bots"].as_array().unwrap();
            assert!(bots.iter().any(|b| b["name"] == json!("splendor_ppo")));
        } else {
            panic!("Expected bot.list response");
        }

        // Admin `report b` shows ONNX model count
        let rep_b = server.execute_admin_command("report b").await;
        assert!(rep_b.contains("ONNX Models:"));
        assert!(rep_b.contains("splendor_ppo"));

        // 2. Join Room #0, add `splendor_ppo` by name, ready up, and verify bot plays legally
        alice
            .send(&Envelope::request_with_id("j1", "room.join", json!({"room_id": 0})))
            .await
            .unwrap();
        let _ = alice.recv().await.unwrap().unwrap();

        alice
            .send(&Envelope::request_with_id(
                "ba",
                "room.bot_add",
                json!({"target": "splendor_ppo"}),
            ))
            .await
            .unwrap();
        if let Envelope::Response { ok, data, .. } = alice.recv().await.unwrap().unwrap() {
            assert!(ok);
            assert_eq!(data["model"], json!("splendor_ppo"));
        } else {
            panic!("Expected room.bot_add response");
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
}
