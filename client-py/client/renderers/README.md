# `client/renderers/` — Game View Rendering & Command Parsing Layer

This directory decouples game-specific **terminal layout rendering** and **CLI command syntax parsing** from the generic network client. Each board game plugs in by registering a `GameRenderer` subclass.

---

## 1. Files

| File | Core Symbols | Purpose |
| :--- | :--- | :--- |
| `base.py` | `GameRenderer`, `RENDERER_REGISTRY`, `visible_len`, `pad_right`, `box_line` | Renderer interface, ANSI-aware width alignment utilities, and shared lobby/room/bot-list ASCII tables |
| `splendor.py` | `SplendorRenderer` | 92-column fixed-width ANSI color Splendor board renderer and shorthand command parser (`take/t`, `buy/b`, `reserve/u`, `redeem/r`, etc.) |

---

## 2. Exact ANSI Escape-Code Alignment

Python's built-in `str.ljust()` counts invisible ANSI escape sequences such as `\033[1;37;41m`, causing right table borders to misalign. `base.py` strips control codes via regex to compute true visible column width:

```python
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

def visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))

def pad_right(text: str, width: int) -> str:
    return text + " " * max(0, width - visible_len(text))
```

---

## 3. Splendor Renderer

`SplendorRenderer` ([`splendor.py`](splendor.py)) renders the server's viewer-cropped Splendor state into a 92-column colored panel and translates shorthand commands into structured JSON actions. For adding a renderer for a new game, see **[ADDING_A_GAME.md](../../../ADDING_A_GAME.md)**.
