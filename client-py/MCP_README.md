# Play Splendor with Desktop AI Clients via MCP Server

`client/mcp_server.py` wraps `NetworkClient` into a standard **MCP (stdio) Server** exposing 7 tools:
- `connect_and_login(name, host, port)` — connect to the game server and log in
- `list_lobby()` — inspect online players and rooms
- `join_or_create_room(room_id, game, ready)` — join/create a room and optionally mark ready
- `wait_for_turn(timeout_sec)` — block until it is the AI's turn (or the match ends), returning a clean plain-text board, recent events, and valid command hints
- `submit_move(command)` — submit a move command (`take r u g`, `buy 1 2`, `reserve 2`, `redeem 1`, `discard r`, `noble 1`, `pass`)
- `send_chat(message, to)` — send room/lobby chat or whisper a player
- `leave_and_disconnect()` — leave the room and disconnect cleanly

---

## Step 1: Register the MCP Server in Your Desktop AI Client

Add the following entry to your desktop AI client's MCP configuration (**Claude Desktop** `claude_desktop_config.json`, **Cursor** `.cursor/mcp.json`, or **Antigravity** MCP settings):

```json
{
  "mcpServers": {
    "splendor-boardgame": {
      "command": "<path/to/uv>",
      "args": [
        "run",
        "--directory",
        "<path/to/splendor-rust>/client-py",
        "boardgame-mcp"
      ]
    }
  }
}
```

> Or point directly to the virtualenv binary for faster startup: `"command": "<path/to/splendor-rust>/client-py/.venv/bin/boardgame-mcp", "args": []`.
> Save and refresh (or restart) your desktop AI client to verify the 7 `splendor-boardgame` tools appear.

---

## Step 2: Start the Server, Join a Room, and Invite Your AI

1. **Terminal 1 — Start the Rust server**:
   ```bash
   cd <path/to/splendor-rust>
   cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104
   ```
2. **Terminal 2 — Join Room #0 yourself and mark ready** (Rust CLI or Python TUI):
   ```bash
   cd <path/to/splendor-rust>/client-py
   uv run client.py --host 127.0.0.1 --port 26104 --name alice --tui
   # Enter Room #0 and click Ready (or in CLI: cd 0 -> ready)
   ```
3. **Send this prompt in your desktop AI client**:
   > Use the `splendor-boardgame` MCP tools to connect to `127.0.0.1:26104` as `AI_Bot`, join Room #0, and ready up. Once the game starts, loop `wait_for_turn` and `submit_move` to play a full game of Splendor with me (chat occasionally with `send_chat`), and call `leave_and_disconnect` after the match ends.

4. **Play**:
   - The AI calls `connect_and_login` → `join_or_create_room(0, ready=True)` and the match starts immediately.
   - While it is your turn, the AI waits in `wait_for_turn(60)`. As soon as you move, `wait_for_turn` returns the updated board and the AI responds via `submit_move(...)` until the game concludes.
