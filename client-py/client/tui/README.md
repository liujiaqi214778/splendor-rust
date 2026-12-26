# `client/tui/` — Interactive Textual TUI Frontend

This directory provides a full-screen interactive terminal frontend powered by `Textual`, supporting **keyboard navigation + mouse clicks**. It runs completely decoupled alongside the pure CLI frontend ([`client/cli.py`](../cli.py)) and shares the same [`NetworkClient`](../net.py) layer.

---

## 1. Module Overview

| File | Key Classes | Description |
| :--- | :--- | :--- |
| `base.py` | `GameTUIWidget`, `TUI_GAME_REGISTRY`, `GameActionRequested` | Base plugin widget for interactive game boards, action message event, and registry |
| `app.py` | `BoardGameTUIApp`, `run_tui` | Split-pane main app (left `ContentSwitcher` for Lobby / Room / Game; right live event log & chat/command bar) |
| `splendor.py` | `SplendorTUIView` | Interactive Splendor board (gem toggles & confirm, one-click card buy/reserve, blind deck reserve, reserved redeem, discard & noble sub-phase bars) |

---

## 2. Layout & Data Flow

```text
+---------------------------------------------------+------------------------+
| Header (Username / Server Address)                |                        |
+---------------------------------------------------+  Events & Chat         |
| ContentSwitcher (#stage-switcher)                 |  +------------------+  |
|   ├── pane-lobby : Room table (click/Enter), New  |  | RichLog Live Feed|  |
|   ├── pane-room  : Seats, Settings, Bots, Ready   |  | (Sys/Moves/Chat) |  |
|   └── pane-game  : Dynamic GameTUIWidget          |  +------------------+  |
|        (e.g. SplendorTUIView buttons & cards)     |  [Chat / /w / /cmd  ]  |
+---------------------------------------------------+------------------------+
| Footer (F5 Refresh Lobby | Ctrl+Q Quit)                                    |
+----------------------------------------------------------------------------+
```

- In addition to plain room/lobby chat, the bottom-right input supports `/w <user> <msg>` for private whispers and `/cmd <cli command>` (e.g. `/cmd take r u g`) during matches.
