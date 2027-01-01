//! Structured JSON envelope types (`req`, `res`, `evt`) and error codes.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

pub const PROTOCOL_VERSION: &str = "2.0";
pub const DEFAULT_PORT: u16 = 26104;

// Standard error codes
pub const ERR_VERSION: &str = "VERSION_MISMATCH";
pub const ERR_AUTH: &str = "AUTH_FAILED";
pub const ERR_LOCKED: &str = "SERVER_LOCKED";
pub const ERR_FULL: &str = "CAPACITY_FULL";
pub const ERR_INVALID_REQ: &str = "INVALID_REQUEST";
pub const ERR_NOT_FOUND: &str = "NOT_FOUND";
pub const ERR_ROOM_STATE: &str = "INVALID_ROOM_STATE";
pub const ERR_RULE: &str = "RULE_VIOLATION";
pub const ERR_RATE_LIMIT: &str = "RATE_LIMITED";
pub const ERR_INTERNAL: &str = "INTERNAL_ERROR";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Envelope {
    #[serde(rename = "req")]
    Request {
        id: String,
        action: String,
        #[serde(default = "default_empty_obj")]
        data: Value,
    },
    #[serde(rename = "res")]
    Response {
        id: String,
        ok: bool,
        #[serde(default = "default_empty_obj")]
        data: Value,
        error: Option<ErrorBody>,
    },
    #[serde(rename = "evt")]
    Event {
        event: String,
        #[serde(default = "default_empty_obj")]
        data: Value,
    },
}

fn default_empty_obj() -> Value {
    json!({})
}

impl Envelope {
    pub fn request(action: impl Into<String>, data: Value) -> Self {
        let short_id = Uuid::new_v4().simple().to_string()[..8].to_string();
        Self::Request {
            id: short_id,
            action: action.into(),
            data,
        }
    }

    pub fn request_with_id(
        id: impl Into<String>,
        action: impl Into<String>,
        data: Value,
    ) -> Self {
        Self::Request {
            id: id.into(),
            action: action.into(),
            data,
        }
    }

    pub fn response(id: impl Into<String>, data: Value) -> Self {
        Self::Response {
            id: id.into(),
            ok: true,
            data,
            error: None,
        }
    }

    pub fn error(
        id: impl Into<String>,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::Response {
            id: id.into(),
            ok: false,
            data: json!({}),
            error: Some(ErrorBody {
                code: code.into(),
                message: message.into(),
            }),
        }
    }

    pub fn event(event: impl Into<String>, data: Value) -> Self {
        Self::Event {
            event: event.into(),
            data,
        }
    }
}
