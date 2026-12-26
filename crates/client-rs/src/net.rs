//! Async client network transport correlating RPC responses and push events.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use boardgame_protocol::transport::{read_envelope, write_envelope};
use boardgame_protocol::{Envelope, PROTOCOL_VERSION};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, mpsc, oneshot};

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

#[derive(Debug, Clone)]
pub struct NetworkClient {
    out_tx: mpsc::UnboundedSender<Envelope>,
    pending: Arc<Mutex<HashMap<String, oneshot::Sender<Envelope>>>>,
}

impl NetworkClient {
    pub async fn connect(
        host: &str,
        port: u16,
    ) -> Result<(Self, mpsc::UnboundedReceiver<(String, Value)>), ClientError> {
        let addr = format!("{host}:{port}");
        let stream = TcpStream::connect(&addr)
            .await
            .map_err(|e| ClientError::Io(format!("Failed to connect to {addr}: {e}")))?;
        let _ = stream.set_nodelay(true);
        let (mut reader, mut writer) = stream.into_split();

        let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Envelope>();
        let (evt_tx, evt_rx) = mpsc::unbounded_channel::<(String, Value)>();
        let pending: Arc<Mutex<HashMap<String, oneshot::Sender<Envelope>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        tokio::spawn(async move {
            while let Some(env) = out_rx.recv().await {
                if write_envelope(&mut writer, &env).await.is_err() {
                    break;
                }
            }
        });

        let pending_reader = pending.clone();
        tokio::spawn(async move {
            let mut reason = "Disconnected from server".to_string();
            loop {
                match read_envelope(&mut reader).await {
                    Ok(Some(env)) => match env {
                        Envelope::Response { ref id, .. } => {
                            if let Some(tx) = pending_reader.lock().await.remove(id) {
                                let _ = tx.send(env);
                            }
                        }
                        Envelope::Event { event, data } => {
                            if event == "server.closed" {
                                if let Some(r) = data.get("reason").and_then(|v| v.as_str()) {
                                    reason = r.to_string();
                                }
                            }
                            let _ = evt_tx.send((event, data));
                        }
                        Envelope::Request { .. } => {}
                    },
                    Ok(None) => break,
                    Err(err) => {
                        reason = format!("Connection error: {err}");
                        break;
                    }
                }
            }
            pending_reader.lock().await.clear();
            let _ = evt_tx.send(("connection.lost".to_string(), json!({ "reason": reason })));
        });

        Ok((Self { out_tx, pending }, evt_rx))
    }

    pub async fn login(&self, username: &str) -> Result<Value, ClientError> {
        self.request(
            "auth.login",
            json!({ "version": PROTOCOL_VERSION, "name": username }),
        )
        .await
    }

    pub async fn request(&self, action: &str, data: Value) -> Result<Value, ClientError> {
        let req = Envelope::request(action, data);
        let req_id = match &req {
            Envelope::Request { id, .. } => id.clone(),
            _ => unreachable!(),
        };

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
            Envelope::Response {
                ok: true, data, ..
            } => Ok(data),
            Envelope::Response {
                ok: false, error, ..
            } => {
                let (code, message) = match error {
                    Some(e) => (e.code, e.message),
                    None => ("ERROR".to_string(), "Request failed".to_string()),
                };
                Err(ClientError::Server { code, message })
            }
            _ => Err(ClientError::Io("Unexpected envelope kind".to_string())),
        }
    }

    pub fn logout(&self) {
        let _ = self.out_tx.send(Envelope::request("auth.logout", json!({})));
    }
}
