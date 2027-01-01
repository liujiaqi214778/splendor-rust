# Wire Protocol Specification (v2.0)

Shared contract between `crates/server`, `crates/client-rs`, and `client-py/`.

![Wire Protocol v2.0 Frame](assets/protocol_frame.svg)

## 1. Framing
- **Transport**: TCP (default port `26104`).
- **Frame**: `[4-byte big-endian u32 length (!I)] + [UTF-8 JSON payload]`, max `1 MiB`.

## 2. Envelopes (`kind`)
- `req`: `{"kind": "req", "id": "<req_id>", "action": "<action>", "data": {...}}`
- `res`: `{"kind": "res", "id": "<req_id>", "ok": true|false, "data": {...}, "error": {"code": "...", "message": "..."} | null}`
- `evt`: `{"kind": "evt", "event": "<event_name>", "data": {...}}`

## 3. Actions & Events (`PROTOCOL_VERSION = "2.0"`)
- **Actions**: `auth.login`, `auth.logout`, `ping`, `lobby.state`, `room.create`, `room.join`, `room.seat`, `room.leave`, `room.info`, `room.config`, `room.ready`, `bot.list`, `room.bot_add`, `room.bot_remove`, `game.action`, `game.delegate`, `chat.send`
- **Events**: `room.updated`, `game.started`, `game.state`, `game.timer_warning`, `game.ended`, `chat.message`, `server.closed`

### Key Payloads
- **Spectators & Seats**: `room.join` / `room.create` enter the spectator area by default (optional `"seat": 1..4 | "auto"`); `room.seat` (`{"seat": 1..4 | null}`) sits, switches seats, or returns to spectators.
- **Game State**: `game.state` -> `{"room_id", "game", "view", "current_actors": ["<name>", ...], "events": [...], "turn_timeout_sec"}` *(supports both sequential and simultaneous-action games; `view.current_player` remains populated for single-actor compatibility)*.
- **Bots & Delegation**:
  - `bot.list` -> `{"bots": [{"id": 0, "name": "heuristic", "description": "..."}, ...]}` *(backend infrastructure stays hidden)*
  - `room.bot_add` (`{"target": "<id|name>"}`) · `room.bot_remove` (`{"name": "<optional>"}`)
  - `game.delegate` (`{"target": "<id|name>"}` or `{"off": true}`) -> live in-match auto-play for a seated human.
