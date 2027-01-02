# CLI Command Reference

> Every player CLI command supports `<cmd> -h` for inline help.

## 1. Server Flags (`boardgame-server`)

```bash
cargo run --release -p boardgame-server -- [OPTIONS]
```

| Flag | Default | Purpose |
|---|---|---|
| `--host <ADDR>` / `--port <PORT>` | `127.0.0.1` / `26104` | Bind address (`0.0.0.0` for LAN) and TCP port |
| `--max-players <N>` / `--rooms <N>` | `30` / `4` | Online player cap and initial rooms (2 Splendor + 2 Texas Hold'em) |
| `--turn-timeout <SEC>` | `0` | Default per-turn timeout (`0` = unlimited) |
| `--io-threads <N>` / `--cpu-threads <N>` | auto | Partitioned Tokio IO and Rayon `ComputePool` worker threads |
| `--models-dir <DIR>` / `--mcts-sims <N>` | `$BOARDGAME_MODELS_DIR` or `~/.cache/boardgame-server/models` / `64` | ONNX model cache directory and MCTS simulations (`0` = pure policy) |
| `--no-auto-models` (`--no-auto-load-model`) | off | Skip startup built-in ONNX download/loading and Ollama probing; manage models solely via admin commands |
| `--ollama-url <URL>` / `--ollama-timeout <SEC>` | `http://127.0.0.1:11434` / `30` | Local Ollama endpoint and fallback timeout |
| `--tls-cert <PEM>` / `--tls-key <PEM>` | off | Enable TLS 1.2/1.3 (`tokio-rustls`) with server certificate chain and private key |
| `--reconnect-grace <SEC>` | `60` | Hold a disconnected player's active match seat before forfeiting (`0` = disabled) |
| `--login-timeout <SEC>` / `--idle-timeout <SEC>` | `10` / `90` | Handshake+login deadline and authenticated idle eviction timeout |

## 2. Server Admin Console

| Command | Action |
|---|---|
| `report [-h\|p\|b\|r\|a]` | Inspect players (`p`), active bots + ONNX cache/warnings (`b`), rooms (`r`), or all (`a`) |
| `model status \| list` | List built-in & custom ONNX models, params, size, SHA-256 status, and recent warnings/errors |
| `model pull [all\|<name>] [--force]` | Download/verify built-in ONNX model(s) into cache (respects `HF_ENDPOINT`, quarantines corrupt files) |
| `model add --meta <path>` | Register an ONNX model from a `.meta.json` manifest (downloads if `download_url` is set) |
| `model add <game> <path\|url> [--name <n>] [--mode mcts\|policy_sample] [--temp <t>] [desc...]` | Register an ONNX model directly (auto-detects exact params, file size, and I/O dims) |
| `model rm <name>` | Remove/unregister an ONNX model from active server bots |
| `refresh [force]` | Re-verify cached ONNX models (or force reload cached plans) & re-probe Ollama |
| `ollama <args...>` | Forward non-interactive CLI calls (`list`, `ps`, `pull`, `rm`, `show`; auto-refreshes Ollama after `pull`/`rm`) |
| `lock` / `unlock` | Reject or allow new logins |
| `kick <user...>` / `kickall` / `quit` | Disconnect player(s) or shut down server |

## 3. Client Flags (`boardgame-client`)

```bash
cargo run -p boardgame-client -- [OPTIONS]
```

| Flag | Default | Purpose |
|---|---|---|
| `--host <ADDR>` / `--port <PORT>` | `127.0.0.1` / `26104` | Target server address and port |
| `--name <USER>` / `--token <HEX>` | prompt / none | Username and optional `session_token` to resume a disconnected/active session |
| `--tls` / `--tls-ca <PEM>` | off | Enable TLS (`tokio-rustls`), optionally trusting a custom/self-signed CA PEM |
| `--mcp` | off | Run as a game-agnostic MCP stdio server (`rmcp`, see [MCP.md](MCP.md)) |
| `--gui` | off | Launch native `iced` desktop GUI (requires `--features gui`) |

## 4. Player Client Commands (Rust CLI)

### Lobby & Room

| Command | Alias | Action |
|---|---|---|
| `refresh` | `ls` | Refresh players and room list |
| `create [game]` | — | Create and enter room as spectator (`Splendor`, `TexasHoldem` / `holdem`) |
| `join <room_id>` | `cd <id>` | Enter a `WAITING` or `PLAYING` room as spectator |
| `cd <1..N>` / `cd 0` | `join <1..N>` | Sit in Seat `#1..#N`, or stand up to spectators (`cd 0`) |
| `info [room_id]` / `set [k v]` | — | Inspect room or update game settings (`timeout`, `target_score`, `starting_chips`, `small_blind`, `max_hands`) |
| `bot list` / `bot add <id\|name>` / `bot rm [name]` | — | List (auto-filtered by current room's game), add, or remove bots |
| `ready` | `start` | Toggle ready; spectators in an all-bot room (`>= 2`) start the match |
| `leave` | `quit`, `cd ..` | Leave room (forfeits if seated in active match) |
| `chat <msg>` / `send <user> <msg>` | — | Room/lobby chat or private whisper |

### Splendor Gameplay

| Command | Alias | Action |
|---|---|---|
| `take <colors...>` | `t` | Take 3 distinct (`t w u g`) or 2 identical (`t r r`, bank `>= 4`) |
| `buy <tier> <slot>` | `b` | Buy face-up board card (`b 2 1`) |
| `reserve <tier> [slot]` | `u` | Reserve board card (`u 3 2`) or blind deck card (`u 2`) + 1 Gold |
| `redeem [1-3]` | `r` | Buy reserved card `R1`–`R3` |
| `discard <colors...>` / `noble <idx>` | `d` / `n` | Resolve `DISCARD_GEMS` or `CHOOSE_NOBLE` sub-phase |
| `pass` / `board` | `p` | Pass turn (only when no other move exists) / redraw board |
| `auto list` / `auto <id\|name>` / `auto off` | — | Live in-match bot delegation |

### Texas Hold'em Gameplay (2–10 Players)

| Command | Alias | Action |
|---|---|---|
| `fold` | `f` | Fold hand (checks automatically if no bet to call) |
| `check` / `call` | `c`, `x` | Check for free or call current bet |
| `raise <amt>` | `r`, `b` | Bet or raise **to** total street amount `<amt>` |
| `allin` | `a` | Push all remaining chips into the pot |
