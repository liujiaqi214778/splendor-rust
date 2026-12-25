//! Tokio multi-threaded async TCP server library.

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
                "Admin commands: report | lock | unlock | kick <user...> | kickall | quit"
                    .to_string()
            }
            "report" => self.lobby.format_report().await,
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
        let lobby = LobbyManager::new(10, 10, 2, "Splendor", None, pool);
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
}
