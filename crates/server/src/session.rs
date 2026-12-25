//! Non-blocking per-client session handle backed by an mpsc outbound queue.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use boardgame_protocol::Envelope;
use serde_json::{Value, json};
use tokio::sync::mpsc;

#[derive(Clone)]
pub struct ClientHandle {
    pub conn_id: u64,
    pub peer: SocketAddr,
    tx: mpsc::UnboundedSender<Envelope>,
    closed: Arc<AtomicBool>,
}

impl ClientHandle {
    pub fn new(
        conn_id: u64,
        peer: SocketAddr,
        tx: mpsc::UnboundedSender<Envelope>,
        closed: Arc<AtomicBool>,
    ) -> Self {
        Self {
            conn_id,
            peer,
            tx,
            closed,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed) || self.tx.is_closed()
    }

    pub fn send(&self, env: Envelope) -> bool {
        if self.is_closed() {
            return false;
        }
        self.tx.send(env).is_ok()
    }

    pub fn reply(&self, req_id: &str, data: Value) -> bool {
        self.send(Envelope::response(req_id, data))
    }

    pub fn reply_error(&self, req_id: &str, code: &str, message: impl Into<String>) -> bool {
        self.send(Envelope::error(req_id, code, message))
    }

    pub fn push(&self, event: &str, data: Value) -> bool {
        self.send(Envelope::event(event, data))
    }

    pub fn kick(&self, reason: &str) {
        let _ = self.push("server.closed", json!({ "reason": reason }));
        self.closed.store(true, Ordering::Relaxed);
    }
}
