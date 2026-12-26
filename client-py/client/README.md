# `client/` — Event-Driven Async CLI & TUI Client

This package implements a **fully event-driven (zero-polling)** terminal client. It runs zero game rule logic—its sole responsibility is translating user input into protocol requests and rendering server-pushed views.

---

## 1. Module Overview

| Path | Key Classes | Responsibility |
| :--- | :--- | :--- |
| `net.py` | `NetworkClient`, `ServerError` | Single-connection multiplexing: matches RPC responses via `req_id -> asyncio.Future` while asynchronously dispatching server `evt` pushes |
| `cli.py` | `BoardGameCLI` | Default pure CLI frontend (`--mode cli`): non-blocking stdin, tri-state context prompt, and tear-free output |
| `renderers/` | `GameRenderer`, `SplendorRenderer` | Fixed-width ASCII/ANSI table renderers and CLI command parsers |
| `tui/` | `BoardGameTUIApp`, `SplendorTUIView` | Interactive full-screen frontend (`--mode tui` / `--tui`) built with `Textual`, supporting mouse clicks and keyboard navigation (see [`tui/README.md`](tui/README.md)) |

---

## 2. Async Event Flow

```text
  stdin (loop.add_reader)                  TCP Socket (JsonStream)
           │                                         │
           ▼                                         ▼
     _input_queue                           NetworkClient._read_loop
           │                                   ├── kind == "res" ──▶ Future.set_result()
           ▼                                   └── kind == "evt" ──▶ _on_server_event()
  BoardGameCLI._dispatch_line                                              │
           │                                                               ▼
           └────── await net.request(...) ◀─────────────────────── _emit() clear line
                                                                   & redraw prompt
```

```mermaid
flowchart TD
    STDIN["Terminal Input (add_reader)"] --> IQ["asyncio.Queue"]
    IQ --> CLI["BoardGameCLI._dispatch_line"]
    CLI -- "net.request(action, data)" --> NET["NetworkClient"]
    NET <--> SOCK["TCP JsonStream"]
    SOCK -- "kind == res" --> FUT["Resolve matching req_id Future"]
    SOCK -- "kind == evt" --> EVT["BoardGameCLI._on_server_event"]
    EVT --> OUT["\\r\\033[K clear line, print board/notice, restore prompt"]
```

---

## 3. Tear-Free Output & Tri-State Context Prompt

1. **Preventing async push collisions**: When a broadcast arrives mid-typing, `_emit()` prints `\r\033[K` to clear the prompt line cleanly, outputs the new board or message, and immediately restores the dynamic prompt at the bottom.
2. **Tri-state context prompt**:
   - Lobby: `[Lobby | alice] > `
   - Waiting Room: `[Room #0 | alice (READY)] > `
   - Active Match: `[Splendor | YOUR TURN] > ` / `[Splendor | YOUR TURN (DISCARD_GEMS)] > ` / `[Splendor | turn: bob] > `
