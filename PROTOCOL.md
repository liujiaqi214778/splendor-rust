# Cross-Language Wire Protocol Specification (v2.0)

This contract is shared between the **Rust Server** (`crates/server`), **Rust CLI Client** (`crates/client-rs`), and **Python Client** (`client-py/` — CLI & Textual TUI).

## 1. Framing
- Transport: TCP stream (default port `26104`).
- Frame format: `[4-byte big-endian unsigned integer length (!I)] + [UTF-8 JSON payload bytes]`.
- Max frame size: `1,048,576` bytes (1 MiB).

## 2. Envelope Types (`kind`)
- Request (`Client -> Server`):
  `{"kind": "req", "id": "<req_id>", "action": "<action>", "data": {...}}`
- Response (`Server -> Client`):
  `{"kind": "res", "id": "<req_id>", "ok": true|false, "data": {...}, "error": {"code": "...", "message": "..."} | null}`
- Push Event (`Server -> Client`):
  `{"kind": "evt", "event": "<event_name>", "data": {...}}`

## 3. Actions & Events
- Actions: `auth.login`, `auth.logout`, `ping`, `lobby.state`, `room.create`, `room.join`, `room.seat`, `room.leave`, `room.info`, `room.config`, `room.ready`, `bot.list`, `room.bot_add`, `room.bot_remove`, `game.action`, `game.delegate`, `chat.send`
- Events: `room.updated`, `game.started`, `game.state`, `game.timer_warning`, `game.ended`, `chat.message`, `server.closed`
- Protocol Version: `"2.0"`

### Spectator & Fixed Seat Payloads
- `room.join` (`{"room_id": 0}`) / `room.create` (`{"game": "Splendor"}`) -> places the user in the room's **spectator area** by default (works for both `WAITING` and `PLAYING` rooms; joining a `PLAYING` room immediately pushes a live `game.state` with blind-reserved cards hidden). Optional `"seat": 1..4 | "auto"` allows automated clients to sit immediately.
- `room.seat` (`{"seat": 1..4}` or `{"seat": null}`) -> sits in (or switches to) fixed Seat `#1..#4`, or stands up back to the spectator area (`null`).
- Room summary (`room` object) includes fixed `"seats": [{"seat": 1, "occupant": {...}|null}, ...]`, `"players": [{..., "seat": 1}, ...]`, `"spectators": [{"name": "...", "status": "SPECTATING", "room_id": 0}, ...]`, and `"spectator_count"`.

### Bot Management Payloads
- `bot.list` (`{}`) -> `{"bots": [{"id": 0, "name": "heuristic", "description": "..."}, ...]}` *(server-side backend/Ollama status is intentionally hidden from clients)*
- `room.bot_add` (`{"target": "<id_or_name>"}`) -> `{"bot_name": "...", "model": "...", "room": {...}}`
- `room.bot_remove` (`{"name": "<optional_bot_name>"}`) -> `{"removed": "...", "room": {...}}`
- `game.delegate` (`{"target": "<id_or_name>"}` or `{"off": true}`) -> `{"delegated": true|false, "model": "...|null", "room": {...}}` *(live in-match auto-play delegation for a human seat)*
