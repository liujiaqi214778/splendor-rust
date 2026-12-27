**English** | [简体中文](README.zh-CN.md)

# Texas Hold'em — Rules, Betting & Commands

---

## 1. Official Rules Summary (2–10 Players)

- **Format**: No-Limit Texas Hold'em SNG / Match (2–10 seats). Every player starts with `starting_chips` (default `1000`, 100 BB at `5/10` blinds). Eliminated when chips reach `0`; match ends when 1 player remains (or after `max_hands` if configured).
- **Blinds & Turn Order**:
  - **2 Players (Heads-Up)**: Button (`BTN`) posts Small Blind (`SB`) and acts **first** preflop, **last** postflop.
  - **3–10 Players**: Left of `BTN` is `SB`, next is `BB`, UTG acts first preflop; first active seat left of `BTN` acts first postflop.
- **Betting Rules**:
  - **Streets**: `PREFLOP` -> `FLOP` (3 cards) -> `TURN` (1 card) -> `RIVER` (1 card) -> `SHOWDOWN`.
  - **Min-Raise & Incomplete All-In**: Minimum raise starts at `1 BB` each street and tracks the largest raise increment. A short all-in smaller than `min_raise` does **not** reopen raising for players who already acted.
  - **Side Pots & Odd Chips**: Multi-way all-ins split into exact main + side pots per commitment tier; odd chips go clockwise starting left of `BTN`.
  - **Hidden Info**: Hole cards are sent only to their owner (hidden from opponents and spectators until Showdown).

---

## 2. In-Game Commands

> Every command supports `<cmd> -h` for inline help.

| Command | Alias | Example | Action |
| :--- | :---: | :--- | :--- |
| `fold` | `f` | `f` | Fold your hand (auto-checks if no bet to call) |
| `check` / `call` | `c` / `x` | `c` | Check for free or match the current bet |
| `raise <amt>` | `r` / `b` | `r 40` | Bet or raise **to** total street amount `<amt>` |
| `allin` | `a` | `a` | Push all remaining chips into the pot |
| `board` / `auto` | — | `auto 1` / `auto off` | Redraw table or toggle live bot delegation |

Pre-game room settings: `set timeout <sec|off>` · `set starting_chips <100-100000>` · `set small_blind <1-5000>` · `set max_hands <0-10000>`.

Lobby room creation: `create TexasHoldem` (or `create holdem` / `create poker`), or click **`+ Hold'em`** in the native GUI.

---

## 3. Engine Source Layout

| File | Responsibility |
| :--- | :--- |
| [`models.rs`](models.rs) | Cards (`0..52`), `Street`, `PlayerSeat`, `HoldemMove`, `SidePot`, `HoldemState` |
| [`eval.rs`](eval.rs) | Pure-Rust `u64` bitboard 5/6/7-card hand evaluator (~20ns) |
| [`rules.rs`](rules.rs) | 2–10P blinds, min-raise, incomplete all-in, side pots, odd chips & SNG progression |
| [`encoding.rs`](encoding.rs) | 279-dim viewer-isolated obs, 8 discrete betting actions & `NeuralState` |
| [`bots.rs`](bots.rs) | Built-in Random, CallStation, and Chen + 48-rollout Monte Carlo Equity Heuristic |
| [`training.rs`](training.rs) | `RnadGame` binding for generic DeepMind R-NaD self-play (`crates/engine/rnad.rs`) |
| [`lib.rs`](lib.rs) | `HoldemFactory` & `HoldemMatch` (`GameMatch` JSON adapter, events, view redaction) |
