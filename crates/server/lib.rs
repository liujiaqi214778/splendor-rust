//! Tokio multi-threaded async TCP/TLS server library with connection hardening.

pub mod bot;
pub mod compute;
pub mod lobby;
pub mod room;
pub mod session;
pub mod tls;

pub use compute::{ComputeError, ComputePool, default_thread_partition};

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use boardgame_protocol::transport::{read_envelope, write_envelope};
use boardgame_protocol::{ERR_RATE_LIMIT, Envelope, PROTOCOL_VERSION, ProtocolError};
use serde_json::json;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc};
use tokio_rustls::TlsAcceptor;
use tracing::{info, warn};

use crate::lobby::LobbyManager;
use crate::session::{ClientHandle, OUTBOUND_QUEUE_CAPACITY};

/// Connection-level hardening limits for `GameServer`.
#[derive(Debug, Clone)]
pub struct ServerSecurityConfig {
    /// Maximum simultaneous raw TCP connections (authenticated + unauthenticated).
    pub max_connections: usize,
    /// Maximum simultaneous unauthenticated connections awaiting TLS + `auth.login`.
    pub max_unauth_connections: usize,
    /// Maximum time allowed from TCP accept to completing TLS handshake and `auth.login`.
    pub login_timeout: Duration,
    /// Idle read timeout after login; clients must send periodic `ping` heartbeats to stay connected.
    pub idle_timeout: Duration,
    /// Per-connection sustained request rate limit (requests per second).
    pub rate_limit_per_sec: f64,
    /// Per-connection request burst size.
    pub rate_limit_burst: f64,
    /// Consecutive rate-limit violations before forcefully closing an abusive connection.
    pub rate_limit_max_strikes: u32,
}

impl Default for ServerSecurityConfig {
    fn default() -> Self {
        Self {
            max_connections: 256,
            max_unauth_connections: 32,
            login_timeout: Duration::from_secs(10),
            idle_timeout: Duration::from_secs(90),
            rate_limit_per_sec: 20.0,
            rate_limit_burst: 40.0,
            rate_limit_max_strikes: 20,
        }
    }
}

struct TokenBucket {
    tokens: f64,
    capacity: f64,
    refill_per_sec: f64,
    last: Instant,
    strikes: u32,
    max_strikes: u32,
}

enum RateCheck {
    Allowed,
    Rejected,
    KickAbuser,
}

impl TokenBucket {
    fn new(rate_per_sec: f64, burst: f64, max_strikes: u32) -> Self {
        let cap = burst.max(1.0);
        Self {
            tokens: cap,
            capacity: cap,
            refill_per_sec: rate_per_sec.max(0.1),
            last: Instant::now(),
            strikes: 0,
            max_strikes: max_strikes.max(1),
        }
    }

    fn check(&mut self) -> RateCheck {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(self.last).as_secs_f64();
        self.last = now;
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            self.strikes = 0;
            RateCheck::Allowed
        } else {
            self.strikes = self.strikes.saturating_add(1);
            if self.strikes >= self.max_strikes {
                RateCheck::KickAbuser
            } else {
                RateCheck::Rejected
            }
        }
    }
}

pub struct GameServer {
    pub lobby: Arc<LobbyManager>,
    next_conn_id: Arc<AtomicU64>,
    shutdown_notify: Arc<Notify>,
    security: ServerSecurityConfig,
    tls_acceptor: Option<TlsAcceptor>,
}

impl GameServer {
    pub fn new(lobby: Arc<LobbyManager>) -> Self {
        let default_max_conn = lobby.max_players().saturating_mul(4).max(64);
        let security = ServerSecurityConfig {
            max_connections: default_max_conn,
            ..ServerSecurityConfig::default()
        };
        Self {
            lobby,
            next_conn_id: Arc::new(AtomicU64::new(1)),
            shutdown_notify: Arc::new(Notify::new()),
            security,
            tls_acceptor: None,
        }
    }

    pub fn with_security_config(mut self, security: ServerSecurityConfig) -> Self {
        self.security = security;
        self
    }

    pub fn with_tls(mut self, acceptor: TlsAcceptor) -> Self {
        self.tls_acceptor = Some(acceptor);
        self
    }

    pub fn shutdown_handle(&self) -> Arc<Notify> {
        self.shutdown_notify.clone()
    }

    /// Bind and accept connections until notified to shut down.
    pub async fn serve_listener(&self, listener: TcpListener) -> std::io::Result<()> {
        let local_addr = listener.local_addr()?;
        let transport_mode = if self.tls_acceptor.is_some() { "TLS" } else { "plaintext TCP" };
        info!(
            "Rust Board Game Server (protocol v{PROTOCOL_VERSION}, {transport_mode}) listening on {local_addr} \
             (CPU pool: {} threads | limits: max_conn={}, max_unauth={}, login={}s, idle={}s, grace={}s)",
            self.lobby.compute_pool().num_threads(),
            self.security.max_connections,
            self.security.max_unauth_connections,
            self.security.login_timeout.as_secs(),
            self.security.idle_timeout.as_secs(),
            self.lobby.reconnect_grace_sec(),
        );

        let conn_sem = Arc::new(Semaphore::new(self.security.max_connections.max(1)));
        let unauth_sem = Arc::new(Semaphore::new(self.security.max_unauth_connections.max(1)));

        loop {
            tokio::select! {
                _ = self.shutdown_notify.notified() => {
                    info!("Shutdown signal received.");
                    break;
                }
                accept_res = listener.accept() => {
                    match accept_res {
                        Ok((stream, peer)) => {
                            let Ok(conn_permit) = conn_sem.clone().try_acquire_owned() else {
                                warn!("Rejecting connection from {peer}: global max_connections ({}) reached", self.security.max_connections);
                                drop(stream);
                                continue;
                            };
                            let Ok(unauth_permit) = unauth_sem.clone().try_acquire_owned() else {
                                warn!("Rejecting connection from {peer}: max_unauth_connections ({}) reached", self.security.max_unauth_connections);
                                drop(stream);
                                continue;
                            };

                            let conn_id = self.next_conn_id.fetch_add(1, Ordering::Relaxed);
                            let lobby = self.lobby.clone();
                            let security = self.security.clone();
                            let tls = self.tls_acceptor.clone();
                            tokio::spawn(async move {
                                let _conn_guard = conn_permit;
                                let _ = stream.set_nodelay(true);
                                let login_deadline = tokio::time::Instant::now() + security.login_timeout;
                                if let Some(acceptor) = tls {
                                    match tokio::time::timeout_at(login_deadline, acceptor.accept(stream)).await {
                                        Ok(Ok(tls_stream)) => {
                                            handle_connection_stream(
                                                conn_id,
                                                peer,
                                                tls_stream,
                                                lobby,
                                                security,
                                                login_deadline,
                                                unauth_permit,
                                            )
                                            .await;
                                        }
                                        Ok(Err(e)) => {
                                            warn!("TLS handshake failed from {peer}: {e}");
                                        }
                                        Err(_) => {
                                            warn!("TLS handshake timed out from {peer}");
                                        }
                                    }
                                } else {
                                    handle_connection_stream(
                                        conn_id,
                                        peer,
                                        stream,
                                        lobby,
                                        security,
                                        login_deadline,
                                        unauth_permit,
                                    )
                                    .await;
                                }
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

async fn handle_connection_stream<S>(
    conn_id: u64,
    peer: SocketAddr,
    stream: S,
    lobby: Arc<LobbyManager>,
    security: ServerSecurityConfig,
    login_deadline: tokio::time::Instant,
    unauth_permit: OwnedSemaphorePermit,
) where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut reader, mut writer) = tokio::io::split(stream);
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

    let mut authenticated = false;
    let mut unauth_guard = Some(unauth_permit);
    let mut clean_logout = false;
    let mut rate_limiter = TokenBucket::new(
        security.rate_limit_per_sec,
        security.rate_limit_burst,
        security.rate_limit_max_strikes,
    );

    loop {
        if closed.load(Ordering::Acquire) {
            break;
        }
        let read_outcome = if !authenticated {
            tokio::select! {
                biased;
                _ = close_notify.notified() => break,
                timed = tokio::time::timeout_at(login_deadline, read_envelope(&mut reader)) => {
                    match timed {
                        Ok(res) => res,
                        Err(_) => {
                            warn!("Login timeout exceeded for {peer}");
                            handle.kick("Login timeout exceeded");
                            break;
                        }
                    }
                }
            }
        } else {
            tokio::select! {
                biased;
                _ = close_notify.notified() => break,
                timed = tokio::time::timeout(security.idle_timeout, read_envelope(&mut reader)) => {
                    match timed {
                        Ok(res) => res,
                        Err(_) => {
                            warn!("Idle timeout exceeded for {peer} (conn_id={conn_id})");
                            handle.kick("Idle timeout exceeded");
                            break;
                        }
                    }
                }
            }
        };

        match read_outcome {
            Ok(Some(Envelope::Request { id, action, data })) => {
                match rate_limiter.check() {
                    RateCheck::Allowed => {}
                    RateCheck::Rejected => {
                        handle.reply_error(
                            &id,
                            ERR_RATE_LIMIT,
                            "Too many requests; slow down",
                        );
                        continue;
                    }
                    RateCheck::KickAbuser => {
                        warn!("Disconnecting abusive peer {peer} (conn_id={conn_id}): sustained rate limit breach");
                        handle.reply_error(
                            &id,
                            ERR_RATE_LIMIT,
                            "Sustained rate limit violation; closing connection",
                        );
                        handle.kick("Rate limit exceeded");
                        break;
                    }
                }

                if action == "auth.logout" {
                    clean_logout = true;
                    let _ = handle.reply(&id, json!({ "logged_out": true }));
                    break;
                }
                lobby.handle_request(&handle, &id, &action, data).await;
                if !authenticated && lobby.is_conn_authenticated(conn_id) {
                    authenticated = true;
                    unauth_guard.take();
                }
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

    drop(unauth_guard);
    let was_evicted = handle.is_evicted();
    handle.close();
    lobby.disconnect_with_mode(conn_id, clean_logout || was_evicted).await;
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
