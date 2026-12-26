# `protocol/` — Wire Framing & Envelopes

Zero-dependency Python implementation of Wire Protocol v2.0 matching `crates/protocol`.

- **`transport.py`**: `JsonStream` and `encode_frame` — 4-byte big-endian UTF-8 byte-length framing (`MAX_FRAME_BYTES = 1 MiB`) with `asyncio.Lock` write serialization.
- **`messages.py`**: `make_request`, `make_response`, `make_error`, `make_event`, and standard error codes.

![Wire Protocol v2.0 Frame](../../docs/assets/protocol_frame.svg)

See **[PROTOCOL.md](../../PROTOCOL.md)** for full action and event schemas.
