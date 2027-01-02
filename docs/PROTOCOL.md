# Wire Protocol Specification (v2.0)

Shared contract between `crates/server` and `crates/client-rs` (CLI, `iced` GUI, and `rmcp` MCP), defined in `crates/protocol`.

![Wire Protocol v2.0 Frame](assets/protocol_frame.svg)

## 1. Transport & Framing
- **Transport**: Plaintext TCP (default port `26104`) or optional **TLS 1.2/1.3** (`tokio-rustls`, enabled via `--tls-cert` / `--tls-key` on server and `--tls` / `--tls-ca` on client; see **[TLS.md](TLS.md)**).
- **Frame**: `[4-byte big-endian u32 length (!I)] + [UTF-8 JSON payload]`, max `1 MiB`.
- **Connection Guard**:
  - Global connection cap & unauthenticated connection cap (`Semaphore`).
  - `login_timeout` (default `10s`) to complete TLS handshake + `auth.login`.
  - `idle_timeout` (default `90s`) for authenticated connections; clients send periodic `ping` heartbeats (`25s`).
  - Per-connection token-bucket rate limiter (default `20 req/s`, burst `40`) returning `RATE_LIMITED` and closing sustained abusers.

## 2. Envelopes (`kind`)
- `req`: `{"kind": "req", "id": "<req_id>", "action": "<action>", "data": {...}}`
- `res`: `{"kind": "res", "id": "<req_id>", "ok": true|false, "data": {...}, "error": {"code": "...", "message": "..."} | null}`
- `evt`: `{"kind": "evt", "event": "<event_name>", "data": {...}}`

Error codes: `VERSION_MISMATCH`, `AUTH_FAILED`, `SERVER_LOCKED`, `CAPACITY_FULL`, `INVALID_REQUEST`, `NOT_FOUND`, `INVALID_ROOM_STATE`, `RULE_VIOLATION`, `RATE_LIMITED`, `INTERNAL_ERROR`.

## 3. Actions & Events (`PROTOCOL_VERSION = "2.0"`)
- **Actions**: `auth.login`, `auth.logout`, `ping`, `lobby.state`, `room.create`, `room.join`, `room.seat`, `room.leave`, `room.info`, `room.config`, `room.ready`, `bot.list`, `room.bot_add`, `room.bot_remove`, `game.action`, `game.delegate`, `chat.send`
- **Events**: `room.updated`, `game.started`, `game.state`, `game.timer_warning`, `game.ended`, `chat.message`, `server.closed`

### Key Payloads
- **Auth, Session Token & Reconnect**:
  - `auth.login` request: `{"version": "2.0", "name": "<1-15 chars>", "session_token": "<optional 64-hex>"}`
  - `auth.login` response: `{"name", "session_token", "resumed": bool, "lobby", "room"?: {...}}`
  - Unexpected TCP drop of a seated player during a `PLAYING` match enters a reconnect grace period (default `60s`, marking the seat `disconnected: true` in `room.updated`) instead of immediately forfeiting.
  - Reconnecting with the matching `session_token` cancels the grace timer, reattaches the socket (or takes over an active half-open socket), returns `resumed: true` + `room`, and replays a personal `game.state` event with `rules_prompt` and `legal_actions`. Missing/mismatched tokens are rejected with `AUTH_FAILED`.
  - Explicit `auth.logout` or `room.leave` cleans up immediately without entering grace.
- **Spectators & Seats**: `room.join` / `room.create` enter the spectator area by default (optional `"seat": 1..N | "auto"`); `room.seat` (`{"seat": 1..N | null}`) sits, switches seats, or returns to spectators.
- **Game Started**: `game.started` -> `{"room_id", "game", "players", "turn_timeout_sec", "config", "rules_prompt"}`
- **Game State**: `game.state` -> `{"room_id", "game", "view", "current_actors": ["<name>", ...], "legal_actions": [{"action": {...}, "label": "..."}, ...], "events": [...], "turn_timeout_sec", "rules_prompt"?: "..."}` *(supports both sequential and simultaneous-action games; `legal_actions` is populated for active actors so clients/MCP agents can act game-agnostically without per-game syntax parsers)*.
- **Bots & Delegation**:
  - `bot.list` -> `{"bots": [{"id": 0, "name": "heuristic", "description": "..."}, ...]}` *(backend infrastructure stays hidden)*
  - `room.bot_add` (`{"target": "<id|name>"}`) · `room.bot_remove` (`{"name": "<optional>"}`)
  - `game.delegate` (`{"target": "<id|name>"}` or `{"off": true}`) -> live in-match auto-play for a seated human.
