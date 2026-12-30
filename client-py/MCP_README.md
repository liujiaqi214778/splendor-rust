# MCP Server (`boardgame-mcp`)

`client/mcp_server.py` wraps `NetworkClient` into a stdio MCP server exposing 11 tools:
`connect_and_login`, `list_lobby`, `join_or_create_room`, `select_seat`, `list_bots`, `add_bot`, `remove_bot`, `wait_for_turn`, `submit_move`, `send_chat`, and `leave_and_disconnect`.

## 1. Configure Your Desktop AI Client

Add to your MCP config (Claude Desktop / Cursor / Antigravity):

```json
{
  "mcpServers": {
    "splendor-boardgame": {
      "command": "<path/to/uv>",
      "args": ["run", "--directory", "<path/to/splendor-rust>/client-py", "boardgame-mcp"]
    }
  }
}
```

## 2. Play

1. Start the server: `cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104`
2. Join Room `#0`, take a seat, and ready up in any client.
3. Prompt your AI client:
   > Connect to `127.0.0.1:26104` as `AI_Bot` using `splendor-boardgame`, join Room #0, ready up, and loop `wait_for_turn` / `submit_move` until the game ends.
