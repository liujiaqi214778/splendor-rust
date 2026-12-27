# `client/renderers/` — CLI Renderers & Parsers

Decouples game-specific board rendering and shorthand command parsing from `cli.py`.

- **`base.py`**: `GameRenderer` base class, `RENDERER_REGISTRY`, ANSI-aware width padding (`visible_len`, `pad_right`), and lobby/room/bot tables.
- **`splendor.py`**: 92-column ANSI Splendor board and shorthand parser (`t`, `b`, `u`, `r`, `d`, `n`, `p`).

See **[ADDING_A_GAME.md](../../../docs/ADDING_A_GAME.md)** to register a new renderer.
