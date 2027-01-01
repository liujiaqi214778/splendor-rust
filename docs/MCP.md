# MCP Server (`boardgame-client --mcp`)

`boardgame-client --mcp` embeds a **100% game-agnostic** stdio MCP server powered by the official Rust SDK ([`rmcp`](https://crates.io/crates/rmcp)) directly inside `crates/client-rs`.

Because `boardgame-server` pushes each active actor's numbered `legal_actions` and `rules_prompt`, desktop AI agents can play **any** registered game (`Splendor`, `TexasHoldem`, or future games) by calling `submit_move(choice=<index>)` with zero game-specific syntax coupling (legacy text `command` fallback is also supported).

## 1. Build the Client Binary

```bash
cargo build --release -p boardgame-client
```

## 2. Configure Your Desktop AI Client

Add to your MCP config (Antigravity / Claude Desktop / Cursor):

```json
{
  "mcpServers": {
    "boardgame": {
      "command": "<path/to/splendor-rust>/target/release/boardgame-client",
      "args": ["--mcp"]
    }
  }
}
```

Optional default flags can be passed in `args` (and overridden per call in `connect_and_login`):

- `--host 127.0.0.1 --port 26104`
- `--tls` (verify against system/WebPKI roots)
- `--tls-ca /path/to/ca.pem` (trust a private/self-signed CA, implies `--tls`)

> **Stdio Hygiene**: In `--mcp` mode, `stdout` is strictly reserved for JSON-RPC MCP frames; diagnostics log to `stderr`.

## 3. Exposed Tools (11)

| Tool | Purpose |
|---|---|
| `connect_and_login` | Connect over TCP or TLS (`host`, `port`, `tls`, `tls_ca`) and authenticate (`name`, optional `session_token` to resume a disconnected match) |
| `list_lobby` | View online players and paginated rooms |
| `join_or_create_room` | Join `room_id`, or omit `room_id` to create a room for `game` (`Splendor`, `TexasHoldem`, etc.) |
| `select_seat` | Sit in a numbered seat (`1..N`), stand up to spectate (`null`/`0`), or start an all-bot exhibition |
| `list_bots` | List server-available bots filtered for the current room's game |
| `add_bot` / `remove_bot` | Add or remove server-hosted bots (heuristic, ONNX+MCTS, Ollama) |
| `wait_for_turn` | Block until it is your turn (or match ends); returns clean ANSI-stripped board, events, rules summary, and numbered `Legal Moves` |
| `submit_move` | Execute a move via game-agnostic `choice` (0-based index from `wait_for_turn`) or optional text `command` |
| `send_chat` | Send room/lobby chat or a private whisper (`to`) |
| `leave_and_disconnect` | Leave the current room and close the session cleanly |

## 4. Quick Play

1. Start the server:
   ```bash
   cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104
   ```
2. Prompt your AI agent:
   > Connect to `127.0.0.1:26104` as `AI_Bot`, join Room #0 (or create a `TexasHoldem` room), add bot `0`, and loop `wait_for_turn` / `submit_move(choice=...)` until the game finishes.
