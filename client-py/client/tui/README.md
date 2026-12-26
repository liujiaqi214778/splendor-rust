# `client/tui/` — Textual TUI Frontend

Full-screen mouse + keyboard frontend powered by `Textual`, sharing `NetworkClient` with `cli.py`.

| File | Role |
|---|---|
| `base.py` | `GameTUIWidget`, `TUI_GAME_REGISTRY`, `GameActionRequested` |
| `app.py` | Split-pane `BoardGameTUIApp` (`Lobby` / `Room` / `Game` + live chat/events) |
| `splendor.py` | Interactive Splendor board widget (gem toggles, card buy/reserve, sub-phase bars) |

![Textual TUI Layout](../../../docs/assets/tui_layout.svg)

Bottom-right input supports room/lobby chat, `/w <user> <msg>` whispers, and `/cmd <cli>` shortcuts.
