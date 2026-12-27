**English** | [简体中文](README.zh-CN.md)

# Splendor — Rules, State Machine & Commands

![Splendor Visual Reference](../../../docs/assets/splendor_gui_concept.jpg)

---

## 1. Official Rules Summary

- **Goal**: First player to reach `winning_score` (default `15` pt, configurable `5–30`) triggers the **Final Round** so every player gets equal turns. Highest score wins; ties break by **fewest purchased cards**.
- **Setup**:

| Players | Base Gems (`W/U/G/R/B`) | Gold (`Y`) | Nobles | Board Cards |
| :---: | :---: | :---: | :---: | :---: |
| **2** | 4 each | 5 | 3 | 4 per Tier (1/2/3) |
| **3** | 5 each | 5 | 4 | 4 per Tier (1/2/3) |
| **4** | 7 each | 5 | 5 | 4 per Tier (1/2/3) |

- **Main Turn Actions (pick 1)**:
  1. **Take 3 distinct base gems** (or all remaining colors if `< 3` piles exist; hard 10-token cap).
  2. **Take 2 identical base gems** (requires `>= 4` in bank and `<= 8` tokens held).
  3. **Reserve 1 card (+1 Gold)** — face-up board card or blind-draw from Tier 1–3 deck (max 3 reserved; blind cards are hidden from opponents).
  4. **Buy 1 card** — from board or your reserved hand; permanent card bonuses discount costs and Gold (`Y`) covers any shortfall 1:1.
- **End-of-Turn Sub-Phases**:
  - `DISCARD_GEMS`: if holding `> 10` tokens, discard down to 10.
  - `CHOOSE_NOBLE`: permanent bonuses (not tokens) checked for Noble visits (max 1/turn; auto-claimed if 1 qualifies, player chooses if `>= 2`).

![Splendor Turn State Machine](../../../docs/assets/splendor_turn_flow.svg)

---

## 2. Color Codes & Commands

| Code | Input | Gem |
| :---: | :---: | :--- |
| `W` / `U` / `G` / `R` / `B` | `w` / `u` / `g` / `r` / `b` | White / Blue / Green / Red / Black |
| `Y` | `y` / `gold` | Gold wildcard (cannot be taken via `take`) |

> Every command supports `<cmd> -h` for inline help.

| Command | Alias | Example | Action |
| :--- | :---: | :--- | :--- |
| `take <colors...>` | `t` | `t w u g` / `t r r` | Take 3 distinct or 2 identical base gems |
| `buy <tier> <slot>` | `b` | `b 2 1` | Buy face-up card (`tier` 1–3, `slot` 1–4) |
| `reserve <tier> [slot]` | `u` | `u 3 2` / `u 2` | Reserve face-up card or blind-draw deck + 1 Gold |
| `redeem [1-3]` | `r` | `r 1` | Buy your reserved card `R1`–`R3` (default `1`) |
| `discard <colors...>` | `d` | `d r y` | Discard excess tokens (`DISCARD_GEMS`) |
| `noble <idx>` | `n` | `n 2` | Claim qualifying Noble (`CHOOSE_NOBLE`) |
| `pass` / `board` / `auto` | `p` | `auto 1` / `auto off` | Pass, redraw board, or toggle live bot delegation |

Pre-game room settings: `set timeout <sec|off>` · `set target_score <5-30>`.

---

## 3. Engine Source Layout

| File | Responsibility |
| :--- | :--- |
| [`cards.json`](../../../docs/assets/splendor/cards.json) | Embedded 90 official cards (40/30/20) & 10 Nobles |
| [`models.rs`](models.rs) | `Card`, `Noble`, `PlayerState`, `SplendorState`, `SplendorMove`, `compute_payment` |
| [`rules.rs`](rules.rs) | Single-source-of-truth pure rules (`apply_move`) & 72-action `legal_mask_with_perm` |
| [`lib.rs`](lib.rs) | `SplendorFactory` & `SplendorMatch` (`GameMatch` JSON adapter, events, view redaction) |
| [`encoding.rs`](encoding.rs) | 541-dim encoder, 72-action table, 5! color symmetry, payoffs, `determinize`, `NeuralState` |
| [`bots.rs`](bots.rs) | Built-in 0-ply, 1-ply, and Heuristic-MCTS baselines |
| [`training.rs`](training.rs) | `SearchState` & `TrainingGame` bindings for generic Gumbel AlphaZero |
