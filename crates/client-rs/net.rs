//! Async client network transport (plaintext TCP or optional TLS) with active heartbeat
//! and RPC request/event multiplexing.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use boardgame_protocol::transport::{read_envelope, write_envelope};
use boardgame_protocol::{Envelope, PROTOCOL_VERSION};
use rustls::pki_types::ServerName;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, Notify, mpsc, oneshot};
use tokio_rustls::TlsConnector;

/// Periodic client heartbeat interval (must stay well below server's default 90s idle timeout).
pub const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(25);

#[derive(Debug, Clone, Default)]
pub struct TlsOptions {
    /// Enable TLS encryption over TCP (`tokio-rustls`).
    pub enabled: bool,
    /// Optional path to a custom PEM CA certificate (implies TLS enabled).
    pub ca_cert_path: Option<PathBuf>,
}

impl TlsOptions {
    pub fn is_tls(&self) -> bool {
        self.enabled || self.ca_cert_path.is_some()
    }
}

#[derive(Debug)]
pub enum ClientError {
    Io(String),
    Server { code: String, message: String },
    Timeout,
}

impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(s) => write!(f, "{s}"),
            Self::Server { code, message } => write!(f, "[{code}] {message}"),
            Self::Timeout => write!(f, "Request timed out"),
        }
    }
}

impl std::error::Error for ClientError {}

#[derive(Debug, Clone)]
pub struct NetworkClient {
    out_tx: mpsc::UnboundedSender<Envelope>,
    pending: Arc<Mutex<HashMap<String, oneshot::Sender<Envelope>>>>,
    logged_in: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    stop_notify: Arc<Notify>,
}

impl NetworkClient {
    pub async fn connect_with_tls(
        host: &str,
        port: u16,
        tls: &TlsOptions,
    ) -> Result<(Self, mpsc::UnboundedReceiver<(String, Value)>), ClientError> {
        let addr = format!("{host}:{port}");
        let stream = TcpStream::connect(&addr)
            .await
            .map_err(|e| ClientError::Io(format!("Failed to connect to {addr}: {e}")))?;
        let _ = stream.set_nodelay(true);

        if tls.is_tls() {
            let connector = build_tls_connector(tls.ca_cert_path.as_deref())?;
            let server_name = ServerName::try_from(host.to_string()).map_err(|_| {
                ClientError::Io(format!("Invalid TLS server name / IP '{host}'"))
            })?;
            let tls_stream = connector
                .connect(server_name, stream)
                .await
                .map_err(|e| ClientError::Io(format!("TLS handshake with {addr} failed: {e}")))?;
            Ok(Self::spawn_transport(tls_stream))
        } else {
            Ok(Self::spawn_transport(stream))
        }
    }

    fn spawn_transport<S>(stream: S) -> (Self, mpsc::UnboundedReceiver<(String, Value)>)
    where
        S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let (mut reader, mut writer) = tokio::io::split(stream);

        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (evt_tx, evt_rx) = mpsc::unbounded_channel();
        let pending: Arc<Mutex<HashMap<String, oneshot::Sender<Envelope>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let logged_in = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(true));
        let stop_notify = Arc::new(Notify::new());

        let writer_connected = connected.clone();
        let writer_stop = stop_notify.clone();
        tokio::spawn(async move {
            while let Some(env) = out_rx.recv().await {
                if write_envelope(&mut writer, &env).await.is_err() {
                    break;
                }
            }
            writer_connected.store(false, Ordering::Release);
            writer_stop.notify_waiters();
        });

        let pending_reader = pending.clone();
        let reader_connected = connected.clone();
        let reader_stop = stop_notify.clone();
        tokio::spawn(async move {
            let mut reason = "Disconnected from server".to_string();
            loop {
                match read_envelope(&mut reader).await {
                    Ok(Some(Envelope::Response { id, ok, data, error })) => {
                        if let Some(tx) = pending_reader.lock().await.remove(&id) {
                            let _ = tx.send(Envelope::Response { id, ok, data, error });
                        }
                    }
                    Ok(Some(Envelope::Event { event, data })) => {
                        if event == "server.closed"
                            && let Some(r) = data["reason"].as_str()
                        {
                            reason = r.to_string();
                        }
                        let _ = evt_tx.send((event, data));
                    }
                    Ok(Some(Envelope::Request { .. })) => {}
                    Ok(None) => break,
                    Err(err) => {
                        reason = format!("Connection error: {err}");
                        break;
                    }
                }
            }
            reader_connected.store(false, Ordering::Release);
            reader_stop.notify_waiters();
            pending_reader.lock().await.clear();
            let _ = evt_tx.send(("connection.lost".to_string(), json!({ "reason": reason })));
        });

        // Active heartbeat keeps authenticated connections alive across the server's idle timeout.
        let hb_tx = out_tx.clone();
        let hb_logged_in = logged_in.clone();
        let hb_connected = connected.clone();
        let hb_stop = stop_notify.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(HEARTBEAT_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval.tick().await; // skip immediate tick at t=0
            loop {
                tokio::select! {
                    _ = hb_stop.notified() => break,
                    _ = interval.tick() => {
                        if !hb_connected.load(Ordering::Acquire) || hb_tx.is_closed() {
                            break;
                        }
                        if hb_logged_in.load(Ordering::Acquire)
                            && hb_tx.send(Envelope::request("ping", json!({}))).is_err()
                        {
                            break;
                        }
                    }
                }
            }
        });

        (
            Self {
                out_tx,
                pending,
                logged_in,
                connected,
                stop_notify,
            },
            evt_rx,
        )
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire) && !self.out_tx.is_closed()
    }

    pub async fn login_with_token(
        &self,
        username: &str,
        session_token: Option<&str>,
    ) -> Result<Value, ClientError> {
        let mut payload = json!({
            "version": PROTOCOL_VERSION,
            "name": username,
        });
        if let Some(tok) = session_token.map(str::trim).filter(|s| !s.is_empty())
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert("session_token".to_string(), json!(tok));
        }
        let data = self.request("auth.login", payload).await?;
        self.logged_in.store(true, Ordering::Release);
        Ok(data)
    }

    pub async fn request(&self, action: &str, data: Value) -> Result<Value, ClientError> {
        let req = Envelope::request(action, data);
        let Envelope::Request { ref id, .. } = req else {
            unreachable!();
        };
        let req_id = id.clone();

        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(req_id.clone(), tx);

        if self.out_tx.send(req).is_err() {
            self.pending.lock().await.remove(&req_id);
            return Err(ClientError::Io("Connection closed".to_string()));
        }

        let res = tokio::time::timeout(Duration::from_secs(10), rx)
            .await
            .map_err(|_| ClientError::Timeout)?
            .map_err(|_| ClientError::Io("Disconnected while awaiting response".to_string()))?;

        match res {
            Envelope::Response { ok: true, data, .. } => Ok(data),
            Envelope::Response { ok: false, error, .. } => {
                let (code, message) = error
                    .map(|e| (e.code, e.message))
                    .unwrap_or_else(|| ("ERROR".to_string(), "Request failed".to_string()));
                Err(ClientError::Server { code, message })
            }
            _ => Err(ClientError::Io("Unexpected envelope kind".to_string())),
        }
    }

    pub fn logout(&self) {
        self.logged_in.store(false, Ordering::Release);
        let _ = self.out_tx.send(Envelope::request("auth.logout", json!({})));
        self.connected.store(false, Ordering::Release);
        self.stop_notify.notify_waiters();
    }
}

fn build_tls_connector(ca_cert_path: Option<&std::path::Path>) -> Result<TlsConnector, ClientError> {
    let mut roots = rustls::RootCertStore::empty();
    if let Some(path) = ca_cert_path {
        let file = File::open(path).map_err(|e| {
            ClientError::Io(format!("Failed to open TLS CA file '{}': {e}", path.display()))
        })?;
        let mut reader = BufReader::new(file);
        let certs = rustls_pemfile::certs(&mut reader)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                ClientError::Io(format!("Failed to parse TLS CA PEM '{}': {e}", path.display()))
            })?;
        if certs.is_empty() {
            return Err(ClientError::Io(format!(
                "TLS CA PEM '{}' contains no certificates",
                path.display()
            )));
        }
        for cert in certs {
            roots.add(cert).map_err(|e| {
                ClientError::Io(format!("Invalid CA certificate in '{}': {e}", path.display()))
            })?;
        }
    } else {
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    }

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| ClientError::Io(format!("TLS config error: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(TlsConnector::from(Arc::new(config)))
}
