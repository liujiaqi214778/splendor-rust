# `client/` — Async CLI Client

Event-driven (zero-polling) minimal CLI client translating user input into v2.0 RPCs and rendering server-pushed views.

| Module | Responsibility |
|---|---|
| `net.py` | Single-connection multiplexer (`req_id -> asyncio.Future` + async `evt` callback) |
| `cli.py` | Non-blocking stdin CLI with tear-free `\r\033[K` output and tri-state context prompt |
| `renderers/` | ANSI table renderers and shorthand command parsers ([`renderers/README.md`](renderers/README.md)) |
| `mcp_server.py` | Stdio MCP server exposing lobby, seat, bot, and turn tools for AI agents |

![Client Event Flow](../../docs/assets/client_event_flow.svg)
