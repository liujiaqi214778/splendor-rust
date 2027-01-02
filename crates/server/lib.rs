//! Tokio multi-threaded async TCP/TLS server library with connection hardening.

pub mod bot;
pub mod compute;
#[cfg(feature = "builtin-games")]
pub mod games;
pub mod lobby;
pub mod model_zoo;
pub mod room;
pub mod session;
pub mod tls;

// `ort` is an optional dependency used solely by `bot::ort_bench` unit tests
// when `--features ort-coreml` is enabled.
#[cfg(all(not(test), feature = "ort-coreml"))]
use ort as _;

pub use compute::{ComputeError, ComputePool, default_thread_partition};
#[cfg(feature = "builtin-games")]
pub use games::{builtin_game_registry, default_builtin_game, distribute_initial_rooms};

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use boardgame_protocol::transport::{read_envelope, write_envelope_buffered};
use boardgame_protocol::{ERR_RATE_LIMIT, Envelope, PROTOCOL_VERSION, ProtocolError};
use serde_json::json;
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, BufWriter};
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
        let owned = split_admin_args(raw_line);
        if owned.is_empty() {
            return String::new();
        }
        let cmd = owned[0].to_lowercase();
        let args: Vec<&str> = owned[1..].iter().map(String::as_str).collect();

        match cmd.as_str() {
            "help" => {
                "Admin commands: report [-h|p|b|r|a] | model <status|pull|add|rm> | refresh [force] | ollama <args...> | lock | unlock | kick <user...> | kickall | quit"
                    .to_string()
            }
            "report" => self.lobby.format_report(args.first().copied()).await,
            "model" | "models" => self.run_admin_model(&args).await,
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
            "ollama" => self.run_admin_ollama(&args).await,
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

    async fn run_admin_model(&self, args: &[&str]) -> String {
        const MODEL_HELP: &str = "Usage: model <subcommand>\n  \
            model status | list                                      Show built-in & custom ONNX model status, checksums, and warnings\n  \
            model pull [all|<name>] [--force]                        Download/verify built-in ONNX model(s) into cache\n  \
            model add --meta <path/to/foo.meta.json>                 Add ONNX model from a .meta.json manifest\n  \
            model add <game> <onnx_path_or_url> [--name <n>] [--mode mcts|policy_sample] [--temp <t>] [description...]\n                                                                     Add ONNX model directly (auto-detects size, params & dims)\n  \
            model rm <name>                                          Remove an ONNX model from active server bots";

        let Some(sub) = args.first().map(|s| s.to_lowercase()) else {
            return MODEL_HELP.to_string();
        };
        let rest = &args[1..];
        let catalog = self.lobby.bot_catalog();

        match sub.as_str() {
            "-h" | "--help" | "help" => MODEL_HELP.to_string(),
            "status" | "list" | "ls" => catalog.format_model_status(),
            "pull" | "download" => {
                let mut target: Option<&str> = None;
                let mut force = false;
                for &tok in rest {
                    if matches!(tok, "--force" | "-f") {
                        force = true;
                    } else if target.is_none() {
                        target = Some(tok);
                    }
                }
                match catalog.pull_builtin_models(target, force).await {
                    Ok(out) => out,
                    Err(err) => format!("Error: {err}"),
                }
            }
            "add" => {
                if rest.is_empty() || matches!(rest[0], "-h" | "--help") {
                    return MODEL_HELP.to_string();
                }
                if matches!(rest[0], "--meta" | "-m") {
                    let Some(&meta_path) = rest.get(1) else {
                        return "Usage: model add --meta <path/to/foo.meta.json>".to_string();
                    };
                    return match catalog.add_onnx_from_meta(std::path::Path::new(meta_path)).await {
                        Ok(out) => out,
                        Err(err) => format!("Error: {err}"),
                    };
                }
                if rest.len() == 1 && rest[0].ends_with(".meta.json") {
                    return match catalog.add_onnx_from_meta(std::path::Path::new(rest[0])).await {
                        Ok(out) => out,
                        Err(err) => format!("Error: {err}"),
                    };
                }
                if rest.len() < 2 {
                    return "Usage: model add <game> <onnx_path_or_url> [--name <n>] [--mode mcts|policy_sample] [--temp <t>] [description...]".to_string();
                }
                let game = rest[0];
                let source = rest[1];
                let mut custom_name: Option<&str> = None;
                let mut mode: Option<&str> = None;
                let mut temp: Option<f32> = None;
                let mut desc_parts: Vec<&str> = Vec::new();
                let mut i = 2usize;
                while i < rest.len() {
                    match rest[i] {
                        "--name" | "-n" => {
                            let Some(&val) = rest.get(i + 1) else {
                                return "Error: --name requires a value".to_string();
                            };
                            custom_name = Some(val);
                            i += 2;
                        }
                        "--mode" => {
                            let Some(&val) = rest.get(i + 1) else {
                                return "Error: --mode requires a value (mcts | policy_sample)".to_string();
                            };
                            mode = Some(val);
                            i += 2;
                        }
                        "--temp" | "--temperature" => {
                            let Some(&val) = rest.get(i + 1) else {
                                return "Error: --temp requires a float value".to_string();
                            };
                            match val.parse::<f32>() {
                                Ok(t) => temp = Some(t),
                                Err(_) => return format!("Error: invalid --temp '{val}'"),
                            }
                            i += 2;
                        }
                        other => {
                            desc_parts.push(other);
                            i += 1;
                        }
                    }
                }
                let desc = (!desc_parts.is_empty()).then(|| desc_parts.join(" "));
                match catalog
                    .add_onnx_direct(game, source, custom_name, mode, temp, desc.as_deref())
                    .await
                {
                    Ok(out) => out,
                    Err(err) => format!("Error: {err}"),
                }
            }
            "rm" | "remove" | "del" => {
                let Some(&target) = rest.first() else {
                    return "Usage: model rm <model_name>".to_string();
                };
                match catalog.remove_onnx(target) {
                    Ok(out) => out,
                    Err(err) => format!("Error: {err}"),
                }
            }
            _ => format!("Unknown model subcommand '{sub}'.\n{MODEL_HELP}"),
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
            let _ = self.lobby.bot_catalog().refresh_ollama().await;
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
    let (raw_reader, raw_writer) = tokio::io::split(stream);
    let mut reader = BufReader::with_capacity(8 * 1024, raw_reader);
    let mut writer = BufWriter::with_capacity(8 * 1024, raw_writer);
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
        while let Some(first) = rx.recv().await {
            if writer_evicted.load(Ordering::Acquire) {
                break;
            }
            let mut should_break =
                matches!(&first, Envelope::Event { event, .. } if event == "server.closed");
            if write_envelope_buffered(&mut writer, &first).await.is_err() {
                if !writer_closed.swap(true, Ordering::AcqRel) {
                    writer_notify.notify_waiters();
                }
                break;
            }
            // Coalesce any already-queued frames into the same BufWriter / TLS record before flushing.
            while !should_break && !writer_evicted.load(Ordering::Acquire) {
                match rx.try_recv() {
                    Ok(next) => {
                        if matches!(&next, Envelope::Event { event, .. } if event == "server.closed")
                        {
                            should_break = true;
                        }
                        if write_envelope_buffered(&mut writer, &next).await.is_err() {
                            if !writer_closed.swap(true, Ordering::AcqRel) {
                                writer_notify.notify_waiters();
                            }
                            return;
                        }
                    }
                    Err(_) => break,
                }
            }
            if writer.flush().await.is_err() {
                if !writer_closed.swap(true, Ordering::AcqRel) {
                    writer_notify.notify_waiters();
                }
                break;
            }
            if should_break {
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
    if was_evicted
        || tokio::time::timeout(Duration::from_secs(2), &mut writer_task)
            .await
            .is_err()
    {
        writer_task.abort();
    }
}

/// Split an admin console line respecting single and double quotes (e.g. `model add Splendor /a.onnx "My bot"`).
fn split_admin_args(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in line.chars() {
        match quote {
            Some(q) if ch == q => {
                quote = None;
            }
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
            }
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
