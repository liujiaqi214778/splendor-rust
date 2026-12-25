//! Shared length-prefixed UTF-8 JSON wire protocol (v2.0).
//!
//! Wire-compatible with the Python client (`client-py/`):
//! `[4-byte big-endian unsigned byte length] + [UTF-8 JSON payload]`.

pub mod messages;
pub mod transport;

pub use messages::{
    DEFAULT_PORT, ERR_AUTH, ERR_FULL, ERR_INTERNAL, ERR_INVALID_REQ, ERR_LOCKED, ERR_NOT_FOUND,
    ERR_ROOM_STATE, ERR_RULE, ERR_VERSION, Envelope, ErrorBody, PROTOCOL_VERSION,
};
pub use transport::{JsonStream, MAX_FRAME_BYTES, ProtocolError, decode_frame, encode_frame};
