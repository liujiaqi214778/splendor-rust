//! End-to-end stdio JSON-RPC integration tests for `boardgame-client --mcp` (powered by `rmcp`).
//!
//! Spawns a real in-process `boardgame-server` (including TLS mode with an ephemeral self-signed
//! certificate) and drives the compiled `boardgame-client --mcp` binary over stdin/stdout pipes
//! across both Splendor and Texas Hold'em using game-agnostic `submit_move(choice=0)`.

use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use boardgame_server::bot::BotCatalog;
use boardgame_server::lobby::LobbyManager;
use boardgame_server::tls::acceptor_from_pem;
use boardgame_server::{ComputePool, GameServer, builtin_game_registry};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::Command;

struct McpTestClient {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: BufReader<tokio::process::ChildStdout>,
    next_id: u64,
}

impl McpTestClient {
    fn spawn(extra_args: &[&str]) -> Self {
        let bin = env!("CARGO_BIN_EXE_boardgame-client");
        let mut cmd = Command::new(bin);
        cmd.arg("--mcp")
            .args(extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("failed to spawn boardgame-client --mcp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    async fn send_json(&mut self, msg: &Value) {
        let line = serde_json::to_string(msg).unwrap();
        self.stdin.write_all(line.as_bytes()).await.unwrap();
        self.stdin.write_all(b"\n").await.unwrap();
        self.stdin.flush().await.unwrap();
    }

    async fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .await;

        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        loop {
            let mut line = String::new();
            let n = tokio::time::timeout_at(deadline, self.stdout.read_line(&mut line))
                .await
                .expect("timed out waiting for MCP response")
                .expect("failed to read MCP stdout");
            assert!(n > 0, "MCP server closed stdout unexpectedly");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: Value = serde_json::from_str(trimmed)
                .unwrap_or_else(|e| panic!("MCP stdout emitted non-JSON line ({e}): {trimmed:?}"));
            if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                assert!(
                    val.get("error").is_none(),
                    "MCP JSON-RPC error for {method}: {val}"
                );
                return val["result"].clone();
            }
        }
    }

    async fn initialize(&mut self) -> Value {
        let res = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "mcp-e2e-test", "version": "0.1.0" },
                }),
            )
            .await;
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        }))
        .await;
        res
    }

    async fn call_tool(&mut self, name: &str, arguments: Value) -> String {
        let res = self
            .request("tools/call", json!({ "name": name, "arguments": arguments }))
            .await;
        assert_ne!(
            res.get("isError").and_then(|v| v.as_bool()),
            Some(true),
            "tool '{name}' returned error: {res}"
        );
        res["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("expected text content from tool '{name}', got {res}"))
            .to_string()
    }

    async fn close(mut self) {
        drop(self.stdin);
        let _ = tokio::time::timeout(Duration::from_secs(3), self.child.wait()).await;
        let _ = self.child.kill().await;
    }
}

#[tokio::test]
async fn test_rust_mcp_stdio_tls_and_game_agnostic_play() {
    // Generate ephemeral self-signed TLS cert & write PEM CA to a temp file for --tls-ca.
    let ck = rcgen::generate_simple_self_signed(vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
    ])
    .unwrap();
    let cert_pem = ck.cert.pem();
    let key_pem = ck.signing_key.serialize_pem();
    let acceptor = acceptor_from_pem(cert_pem.as_bytes(), key_pem.as_bytes()).unwrap();

    let ca_path = std::env::temp_dir().join(format!(
        "boardgame-mcp-e2e-ca-{}.pem",
        std::process::id()
    ));
    std::fs::write(&ca_path, &cert_pem).unwrap();

    let pool = ComputePool::new(2).unwrap();
    let catalog = BotCatalog::new("http://127.0.0.1:1", Duration::from_millis(50))
        .with_models_dir("__nonexistent_mcp_test_models__", 0);
    let lobby = LobbyManager::new_with_initial_rooms(
        builtin_game_registry(),
        10,
        10,
        &[("Splendor", 1), ("TexasHoldem", 1)],
        "Splendor",
        None,
        pool,
        catalog,
    );
    let server = Arc::new(GameServer::new(lobby).with_tls(acceptor));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = server.clone();
    let srv_task = tokio::spawn(async move {
        srv.serve_listener(listener).await.unwrap();
    });

    let ca_str = ca_path.to_str().unwrap().to_string();
    let port_str = port.to_string();
    let mut mcp = McpTestClient::spawn(&[
        "--host",
        "127.0.0.1",
        "--port",
        &port_str,
        "--tls",
        "--tls-ca",
        &ca_str,
    ]);

    let init = mcp.initialize().await;
    assert_eq!(init["serverInfo"]["name"], json!("boardgame-mcp"));

    // 1. Verify all 11 tools are registered.
    let tools = mcp.request("tools/list", json!({})).await;
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected in [
        "connect_and_login",
        "list_lobby",
        "join_or_create_room",
        "select_seat",
        "list_bots",
        "add_bot",
        "remove_bot",
        "wait_for_turn",
        "submit_move",
        "send_chat",
        "leave_and_disconnect",
    ] {
        assert!(names.contains(&expected), "missing MCP tool '{expected}': {names:?}");
    }

    // 2. Connect over TLS using CLI-provided --tls / --tls-ca defaults.
    let conn_out = mcp
        .call_tool("connect_and_login", json!({ "name": "McpAgent" }))
        .await;
    assert!(conn_out.contains("Connected to 127.0.0.1"), "{conn_out}");
    assert!(conn_out.contains("[TLS]"), "{conn_out}");
    assert!(conn_out.contains("Session token"), "{conn_out}");
    assert!(!conn_out.contains('\x1b'), "MCP output must strip ANSI escapes");

    // 3. Play a game-agnostic turn in Splendor (Room #0) using submit_move(choice=0).
    let join_out = mcp
        .call_tool("join_or_create_room", json!({ "room_id": 0, "ready": true }))
        .await;
    assert!(join_out.contains("Room #0 [Splendor]"), "{join_out}");

    let bots_out = mcp.call_tool("list_bots", json!({})).await;
    assert!(bots_out.contains("heuristic"), "{bots_out}");

    let add_out = mcp.call_tool("add_bot", json!({ "target": "0" })).await;
    assert!(add_out.contains("Added bot"), "{add_out}");

    let turn_out = mcp
        .call_tool("wait_for_turn", json!({ "timeout_sec": 10 }))
        .await;
    assert!(turn_out.contains("YOUR TURN"), "{turn_out}");
    assert!(turn_out.contains("Legal Moves"), "{turn_out}");
    assert!(turn_out.contains("[0] "), "{turn_out}");

    let move_out = mcp.call_tool("submit_move", json!({ "choice": 0 })).await;
    assert!(!move_out.contains("Illegal Move Rejected"), "{move_out}");
    assert!(!move_out.contains("Error:"), "{move_out}");

    let leave_out = mcp.call_tool("leave_and_disconnect", json!({})).await;
    assert!(leave_out.contains("disconnected cleanly"), "{leave_out}");

    // 4. Reconnect and play Texas Hold'em (Room #1) using the EXACT same game-agnostic choice API!
    let conn2 = mcp
        .call_tool("connect_and_login", json!({ "name": "McpPoker" }))
        .await;
    assert!(conn2.contains("McpPoker"), "{conn2}");

    let join_hd = mcp
        .call_tool("join_or_create_room", json!({ "room_id": 1, "ready": true }))
        .await;
    assert!(join_hd.contains("Room #1 [TexasHoldem]"), "{join_hd}");

    let _ = mcp.call_tool("add_bot", json!({ "target": "0" })).await;
    let hd_turn = mcp
        .call_tool("wait_for_turn", json!({ "timeout_sec": 10 }))
        .await;
    assert!(
        hd_turn.contains("YOUR TURN") || hd_turn.contains("Match"),
        "{hd_turn}"
    );
    if hd_turn.contains("YOUR TURN") {
        assert!(hd_turn.contains("[0] "), "{hd_turn}");
        let hd_move = mcp.call_tool("submit_move", json!({ "choice": 0 })).await;
        assert!(!hd_move.contains("Illegal Move Rejected"), "{hd_move}");
    }

    let _ = mcp.call_tool("leave_and_disconnect", json!({})).await;
    mcp.close().await;

    let _ = std::fs::remove_file(&ca_path);
    server.shutdown_handle().notify_waiters();
    srv_task.await.unwrap();
}
