//! Non-blocking per-client session handle backed by a bounded mpsc outbound queue.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use boardgame_protocol::Envelope;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};
use tracing::warn;

/// Maximum queued outbound envelopes per TCP connection before evicting a slow consumer.
pub const OUTBOUND_QUEUE_CAPACITY: usize = 256;

#[derive(Clone)]
pub struct ClientHandle {
    pub conn_id: u64,
    pub peer: SocketAddr,
    tx: mpsc::Sender<Envelope>,
    closed: Arc<AtomicBool>,
    evicted: Arc<AtomicBool>,
    close_notify: Arc<Notify>,
}

impl ClientHandle {
    pub fn new(
        conn_id: u64,
        peer: SocketAddr,
        tx: mpsc::Sender<Envelope>,
        closed: Arc<AtomicBool>,
        evicted: Arc<AtomicBool>,
        close_notify: Arc<Notify>,
    ) -> Self {
        Self {
            conn_id,
            peer,
            tx,
            closed,
            evicted,
            close_notify,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire) || self.tx.is_closed()
    }

    pub fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    /// Mark this session closed and immediately wake up its connection loop.
    pub fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            self.close_notify.notify_waiters();
        }
    }

    /// Non-blocking enqueue onto the bounded outbound queue.
    /// Evicts slow/stalled consumers immediately instead of growing RAM unboundedly.
    pub fn send(&self, env: Envelope) -> bool {
        if self.is_closed() {
            return false;
        }
        match self.tx.try_send(env) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(_)) => {
                warn!(
                    conn_id = self.conn_id,
                    peer = %self.peer,
                    capacity = OUTBOUND_QUEUE_CAPACITY,
                    "Outbound queue full; disconnecting slow consumer"
                );
                self.evicted.store(true, Ordering::Release);
                self.close();
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.close();
                false
            }
        }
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
        self.close();
    }
}
