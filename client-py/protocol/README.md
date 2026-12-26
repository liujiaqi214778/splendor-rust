# `protocol/` — Shared Wire Protocol & Frame Transport Layer

This directory defines the **length-prefixed binary framing** and **structured JSON envelope** shared between the server and clients, with zero business-logic or third-party dependencies.

---

## 1. Files & Responsibilities

| File | Core Symbols | Description |
| :--- | :--- | :--- |
| `transport.py` | `JsonStream`, `encode_frame` | 4-byte big-endian length-prefixed framing over `asyncio` TCP streams, write-lock protection, and disconnect detection |
| `messages.py` | `make_request`, `make_response`, `make_error`, `make_event` | Constructors for `req` / `res` / `evt` envelopes, protocol version constant, and standard error codes |

---

## 2. Frame Format & Stream Design

TCP is a byte stream with no built-in message boundaries. This layer frames every message as **`4-byte unsigned big-endian byte length (!I) + UTF-8 JSON payload`** to handle partial reads, coalesced packets, and multi-byte UTF-8 characters safely:

```text
+-------------------------------+-----------------------------------------------+
|  Length Header (4 Bytes, !I)  |          UTF-8 JSON Payload (N Bytes)         |
|       0x00 0x00 0x00 0x3A     |   {"kind":"req","id":"a1b2","action":"..."}   |
+-------------------------------+-----------------------------------------------+
|<--------- readexactly(4) ---->|<-------------- readexactly(N) --------------->|
```

### Implementation Highlights
1. **Byte length, not character count**: `encode_frame()` encodes JSON to UTF-8 `bytes` first and packs `len(body)` (capped at `MAX_FRAME_BYTES = 1 MiB`).
2. **Exact frame assembly**: `JsonStream.recv()` calls `readexactly(4)` then `readexactly(length)`, cleanly handling arbitrary TCP fragmentation; clean EOF returns `None`, truncated frames raise `ProtocolError`.
3. **Concurrent write safety**: `JsonStream.send()` guards writes with an `asyncio.Lock` so concurrent RPC replies and room broadcasts never interleave bytes.

---

## 3. Envelope Model & Sequence

A single TCP connection carries both **RPC request/response pairs (matched by `id`)** and **full-duplex server pushes (`evt`)**:

```mermaid
sequenceDiagram
    participant C as Client (NetworkClient)
    participant S as Server (ClientSession)

    C->>S: {"kind": "req", "id": "f91c", "action": "room.ready", "data": {}}
    S-->>C: {"kind": "evt", "event": "room.updated", "data": {"room": {...}}}
    S-->>C: {"kind": "evt", "event": "game.started", "data": {"game": "Splendor"}}
    S-->>C: {"kind": "evt", "event": "game.state", "data": {"view": {...}}}
    S->>C: {"kind": "res", "id": "f91c", "ok": true, "data": {"ready": true}}
```

### Envelope Types

- **Request (`req`, Client -> Server)**:
  ```json
  {"kind": "req", "id": "a1b2c3d4", "action": "game.action", "data": {"action": {"type": "take_gems", "colors": ["r", "u", "g"]}}}
  ```
- **Response (`res`, Server -> Client)**:
  ```json
  {"kind": "res", "id": "a1b2c3d4", "ok": false, "data": {}, "error": {"code": "RULE_VIOLATION", "message": "Coins exceed limit"}}
  ```
- **Push Event (`evt`, Server -> Client)**:
  ```json
  {"kind": "evt", "event": "game.state", "data": {"room_id": 0, "game": "Splendor", "view": {...}, "events": [...]}}
  ```
