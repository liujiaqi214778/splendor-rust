//! Tokio multi-threaded async TCP server library.

pub mod bot;
pub mod compute;
pub mod lobby;
pub mod room;
pub mod session;

pub use compute::{ComputeError, ComputePool, default_thread_partition};

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use boardgame_protocol::transport::{read_envelope, write_envelope};
use boardgame_protocol::{Envelope, PROTOCOL_VERSION, ProtocolError};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc};
use tracing::{info, warn};

use crate::lobby::LobbyManager;
use crate::session::{ClientHandle, OUTBOUND_QUEUE_CAPACITY};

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
                "Admin commands: report [-h|p|b|r|a] | refresh [force] | ollama <args...> | lock | unlock | kick <user...> | kickall | quit"
                    .to_string()
            }
            "report" => self.lobby.format_report(args.first().copied()).await,
            "refresh" | "reload" => {
                let force = args
                    .first()
                    .is_some_and(|a| matches!(a.to_lowercase().as_str(), "force" | "--force" | "-f"));
                let snap = self.lobby.bot_catalog().refresh(force).await;
                format!(
                    "Refreshed bot catalog{} | ONNX Models: {} | Ollama: {}",
                    if force { " (forced ONNX reload)" } else { "" },
                    snap.format_onnx_admin_status(),
                    snap.format_admin_status()
                )
            }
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

        if matches!(sub.as_str(), "pull" | "rm" | "cp" | "create")
            && output.as_ref().is_ok_and(|o| o.status.success())
        {
            let _ = self.lobby.bot_catalog().refresh(false).await;
        }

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
    let (tx, mut rx) = mpsc::channel::<Envelope>(OUTBOUND_QUEUE_CAPACITY);
    let closed = Arc::new(AtomicBool::new(false));
    let evicted = Arc::new(AtomicBool::new(false));
    let close_notify = Arc::new(Notify::new());
    let handle = ClientHandle::new(
        conn_id,
        peer,
        tx,
        closed.clone(),
        evicted.clone(),
        close_notify.clone(),
    );

    let writer_closed = closed.clone();
    let writer_evicted = evicted.clone();
    let writer_notify = close_notify.clone();
    let mut writer_task = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            if writer_evicted.load(Ordering::Acquire) {
                break;
            }
            let is_close_evt =
                matches!(&env, Envelope::Event { event, .. } if event == "server.closed");
            if write_envelope(&mut writer, &env).await.is_err() {
                if !writer_closed.swap(true, Ordering::AcqRel) {
                    writer_notify.notify_waiters();
                }
                break;
            }
            if is_close_evt {
                break;
            }
        }
    });

    loop {
        if closed.load(Ordering::Acquire) {
            break;
        }
        let read_res = tokio::select! {
            biased;
            _ = close_notify.notified() => break,
            res = read_envelope(&mut reader) => res,
        };
        match read_res {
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

    let was_evicted = handle.is_evicted();
    handle.close();
    lobby.disconnect(conn_id).await;
    drop(handle);
    if was_evicted {
        writer_task.abort();
    } else if tokio::time::timeout(Duration::from_secs(2), &mut writer_task)
        .await
        .is_err()
    {
        writer_task.abort();
    }
}
