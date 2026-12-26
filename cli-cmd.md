# CLI Command Reference (`splendor-rust`)

> Tip: Every player CLI command supports `<cmd> -h` (e.g. `bot -h`, `auto -h`, `set -h`, `take -h`) for inline usage and examples.

---

## 1. Server Startup Flags (`boardgame-server`)

```bash
cargo run --release -p boardgame-server -- [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--host <ADDR>` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN play) |
| `--port <PORT>` | `26104` | TCP listening port |
| `--max-players <N>` | `30` | Maximum concurrent online human players |
| `--rooms <N>` | `4` | Pre-created Splendor rooms on startup |
| `--turn-timeout <SEC>` | `0` | Global default turn timeout in seconds (`0` = unlimited) |
| `--cpu-threads <N>` | auto | Dedicated Rayon worker threads in `ComputePool` |
| `--models-dir <DIR>` | `models` | Directory scanned for local dedicated `.onnx` neural bots |
| `--mcts-sims <N>` | `64` | Determinized PUCT MCTS simulations per move (`0` = pure neural policy) |
| `--ollama-url <URL>` | `http://127.0.0.1:11434` | Ollama HTTP server URL for local LLM bot discovery & inference |
| `--ollama-timeout <SEC>` | `30` | Per-move Ollama timeout before automatic fallback to `HeuristicBot` |

---

## 2. Server Admin Console Commands

Run directly in the interactive `boardgame-server` terminal:

| Command | Description |
|---|---|
| `help` | List all admin commands |
| `report` / `report -h` | Show `report` subcommand help |
| `report p` / `report player` | Online players & connection statistics |
| `report b` / `report bot` | Local ONNX models, Ollama backend status, and discovered bot catalog |
| `report r` / `report room` | All rooms, seat statuses (`[BOT:<model>]`), and active matches |
| `report a` / `report all` | Full combined server report (uptime, players, bots, rooms) |
| `ollama <args...>` | Forward non-interactive commands (`list`, `ps`, `pull`, `rm`, `show`, `--version`) to `ollama` bound to `--ollama-url` |
| `lock` / `unlock` | Reject or allow new client logins |
| `kick <user...>` | Disconnect one or more online players |
| `kickall` | Disconnect all online players |
| `quit` / `exit` | Gracefully shut down the server |

---

## 3. Player Client Commands (Rust CLI & Python CLI)

### Lobby & Waiting Room

| Command | Alias(es) | Description |
|---|---|---|
| `refresh` | `ls` | Refresh online players and room list |
| `create [game]` | — | Create and enter a new room as a spectator (default `Splendor`) |
| `join <room_id>` | `cd <room_id>` | (In Lobby) Enter a room as a spectator (works for both `WAITING` and `PLAYING` rooms) |
| `cd <1..4>` | `join <1..4>` | (In Room) Sit in Seat `#1..#4` or switch to another empty seat |
| `cd <other num>` | `cd 0`, `cd 5`, ... | (In Room) Stand up from your seat and return to the spectator area |
| `cd ..` | `cd -`, `cd /` | Leave the current room and return to the lobby |
| `info [room_id]` | — | Show fixed seats, spectators, bots, settings, and ready states |
| `set [key val ...]` | — | Inspect or update pre-game settings (e.g. `set timeout 60`, `set timeout off`, `set target_score 15`) |
| `bot list` | — | List available server bots (`<id, name, description>`) |
| `bot add <id\|name>` | — | Add a bot to the current waiting room (auto-ready) |
| `bot rm [bot_name]` | — | Remove a bot from the room (omitting name removes the last bot) |
| `ready` | `start` | Seated: toggle ready state; Spectator in an all-bot room (≥ 2 bots): launch a Bot-vs-Bot match to watch |
| `leave` | `quit`, `cd ..` | Leave the current room (spectators leave without affecting an active match; seated players forfeit) |
| `chat <msg>` | — | Send chat message to current room or lobby |
| `send <user> <msg>` | — | Send private whisper to an online player |
| `help` | — | Show command summary |
| `exit` | — | Disconnect and quit the client |

### Splendor In-Game Commands

See [Splendor Rules & Board Guide](crates/engine/src/splendor/README.md) for full gameplay rules.

| Command | Alias(es) | Description |
|---|---|---|
| `take <colors...>` | `t` | Take 3 distinct gems (`t w u g`) or 2 identical (`t r r`, requires ≥ 4 in bank) |
| `buy <tier> <slot>` | `b` | Buy a face-up board card (e.g. `b 2 1`) |
| `reserve <tier> [slot]` | `u` | Reserve a face-up card (`u 3 2`) or blind-draw from deck (`u 2`) + 1 Gold |
| `redeem [1-3]` | `r` | Buy one of your reserved cards (default slot `1`) |
| `discard <colors...>` | `d` | Discard excess tokens when holding > 10 gems (`DISCARD_GEMS` phase) |
| `noble <idx>` | `n` | Choose a visiting noble when multiple qualify (`CHOOSE_NOBLE` phase) |
| `pass` | `p` | Pass turn (only when no other legal move exists) |
| `auto list` | — | List bots available for live in-match delegation |
| `auto <id\|name>` | — | Delegate your seat to a server bot live while watching its moves |
| `auto off` | — | Cancel auto-play delegation and resume manual control |
| `board` | — | Re-render the current board state |
| `leave` | `quit`, `cd ..` | Leave the match (spectators stop watching cleanly; seated players forfeit) |

> In Python Textual TUI (`--tui`), seat selection (`Seat 1..4` / `Spectate`), gameplay, and delegation commands are available via interactive buttons or `/` slash input (e.g. `/auto 1`, `/auto off`); in Rust `iced` GUI (`--features gui -- --gui`), room entry/watching (`Enter` / `Watch`), seat selection (`Sit Here` / `Stand Up`), bot exhibition start, live auto-play delegation, and board moves are all clickable.
