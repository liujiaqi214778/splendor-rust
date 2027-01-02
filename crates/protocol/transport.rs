//! 4-byte big-endian length-prefixed UTF-8 JSON framing over Tokio AsyncRead/AsyncWrite.

use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::messages::Envelope;

pub const MAX_FRAME_BYTES: usize = 1024 * 1024; // 1 MiB safety limit

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid frame length: {0}")]
    InvalidLength(usize),
    #[error("Truncated frame on wire")]
    Truncated,
}

/// Encode an Envelope into `[4-byte BE length] + [UTF-8 JSON bytes]` in a single allocation.
pub fn encode_frame(envelope: &Envelope) -> Result<Vec<u8>, ProtocolError> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&[0u8; 4]);
    serde_json::to_writer(&mut out, envelope)?;
    let body_len = out.len() - 4;
    if body_len == 0 || body_len > MAX_FRAME_BYTES {
        return Err(ProtocolError::InvalidLength(body_len));
    }
    out[..4].copy_from_slice(&(body_len as u32).to_be_bytes());
    Ok(out)
}

/// Decode a UTF-8 JSON body slice (without the 4-byte header) into an Envelope.
pub fn decode_frame(body: &[u8]) -> Result<Envelope, ProtocolError> {
    Ok(serde_json::from_slice(body)?)
}

/// Read one framed JSON Envelope from an AsyncRead stream.
/// Returns `Ok(None)` on clean EOF before the next frame header.
pub async fn read_envelope<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<Envelope>, ProtocolError> {
    let mut header = [0u8; 4];
    let mut read_so_far = 0usize;
    while read_so_far < 4 {
        let n = reader.read(&mut header[read_so_far..]).await?;
        if n == 0 {
            if read_so_far == 0 {
                return Ok(None);
            }
            return Err(ProtocolError::Truncated);
        }
        read_so_far += n;
    }

    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME_BYTES {
        return Err(ProtocolError::InvalidLength(length));
    }

    let mut body = vec![0u8; length];
    if let Err(err) = reader.read_exact(&mut body).await {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            return Err(ProtocolError::Truncated);
        }
        return Err(ProtocolError::Io(err));
    }
    Ok(Some(decode_frame(&body)?))
}

/// Write one framed JSON Envelope to an AsyncWrite stream without flushing
/// (pairs with `BufWriter` to coalesce bursts of queued frames into a single flush/TLS record).
pub async fn write_envelope_buffered<W: AsyncWrite + Unpin>(
    writer: &mut W,
    envelope: &Envelope,
) -> Result<(), ProtocolError> {
    let frame = encode_frame(envelope)?;
    writer.write_all(&frame).await?;
    Ok(())
}

/// Write one framed JSON Envelope to an AsyncWrite stream and flush immediately.
pub async fn write_envelope<W: AsyncWrite + Unpin>(
    writer: &mut W,
    envelope: &Envelope,
) -> Result<(), ProtocolError> {
    write_envelope_buffered(writer, envelope).await?;
    writer.flush().await?;
    Ok(())
}

/// Bidirectional framed JSON stream wrapper (convenient for clients and tests).
pub struct JsonStream<S> {
    stream: S,
}

impl<S> JsonStream<S> {
    pub fn new(stream: S) -> Self {
        Self { stream }
    }

    pub fn into_inner(self) -> S {
        self.stream
    }
}

impl<S: AsyncRead + Unpin> JsonStream<S> {
    pub async fn recv(&mut self) -> Result<Option<Envelope>, ProtocolError> {
        read_envelope(&mut self.stream).await
    }
}

impl<S: AsyncWrite + Unpin> JsonStream<S> {
    pub async fn send(&mut self, envelope: &Envelope) -> Result<(), ProtocolError> {
        write_envelope(&mut self.stream, envelope).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn test_utf8_and_fragmented_frames() {
        let msgs = vec![
            Envelope::request_with_id(
                "r1",
                "chat.send",
                json!({"message": "你好，璀璨宝石！\x1b[32mREADY\x1b[0m"}),
            ),
            Envelope::response("r1", json!({"delivered": true})),
            Envelope::error("r2", crate::ERR_RULE, "筹码不足"),
            Envelope::event("room.updated", json!({"notice": "玩家一 加入"})),
        ];

        let (mut writer, mut reader) = tokio::io::duplex(64);
        let raw: Vec<u8> = msgs
            .iter()
            .flat_map(|m| encode_frame(m).unwrap())
            .collect();

        // Write 3 bytes at a time to simulate extreme TCP fragmentation & sticky packets
        let producer = tokio::spawn(async move {
            for chunk in raw.chunks(3) {
                writer.write_all(chunk).await.unwrap();
                writer.flush().await.unwrap();
            }
            writer.shutdown().await.unwrap();
        });

        let mut received = Vec::new();
        while let Some(env) = read_envelope(&mut reader).await.unwrap() {
            received.push(env);
        }
        producer.await.unwrap();
        assert_eq!(received, msgs);
    }

    #[tokio::test]
    async fn test_truncated_frame_returns_error() {
        let frame = encode_frame(&Envelope::request("ping", json!({}))).unwrap();
        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer.write_all(&frame[..6]).await.unwrap();
        writer.shutdown().await.unwrap();

        let res = read_envelope(&mut reader).await;
        assert!(matches!(res, Err(ProtocolError::Truncated)));
    }
}
