**English** | [简体中文](README.zh-CN.md)

# Splendor — Game Rules, Board UI Guide & Gameplay Commands

This guide covers the complete official rules of **Splendor**, an annotated breakdown of the terminal Board UI, the in-game CLI command reference, and the Rust engine state machine.

![Splendor Rust Desktop GUI Concept](../../../../docs/assets/splendor_gui_concept.jpg)
*Visual board overview & target reference UI for the upcoming native Rust desktop GUI client (`crates/client-gui`).*

---

## 1. Game Rules

### 1.1 Objective & Victory
- Players act as Renaissance gem merchants collecting **gem tokens** to purchase **development cards**, accumulating **prestige points (pt)** and **permanent gem discounts**, and attracting **Nobles**.
- **Endgame Trigger**: When any player reaches the **target score** at the end of their turn (default `15` pts; configurable before starting via `set target_score <5-30>`), the game enters the **`FINAL ROUND`**.
- **Equal Turns**: The final round continues until every player has taken the **exact same number of turns** (finishing right before the starting player).
- **Winner & Tie-Breaker**: Highest total prestige wins. On a tie, the player who purchased **fewer development cards** wins (shared victory if still tied).

### 1.2 Setup by Player Count (2–4 Players)

| Players | Each Base Gem (`W / U / G / R / B`) | Gold Wildcards (`Y`) | Face-Up Nobles | Face-Up Development Cards |
| :---: | :---: | :---: | :---: | :---: |
| **2** | **4** each | **5** | **3** | **4** per Tier (1 / 2 / 3) |
| **3** | **5** each | **5** | **4** | **4** per Tier (1 / 2 / 3) |
| **4** | **7** each | **5** | **5** | **4** per Tier (1 / 2 / 3) |

### 1.3 Turn Actions (Choose 1 per Turn)
During your main phase (`Phase: MAIN`), perform one of four actions:
1. **Take 3 different base gems**: Take 1 gem of 3 distinct colors from the bank (never Gold; if only 1–2 colors remain in the bank, take 1 of each available color).
2. **Take 2 identical base gems**: Take 2 gems of the same color — **only if the bank has at least 4** of that color before taking.
3. **Reserve 1 development card (+1 Gold)**:
   - Maximum **3 reserved cards** in hand;
   - Reserve either a **face-up board card** (immediately replenished from its deck; visible to everyone) or **blind-draw from the top of a Tier 1/2/3 deck** (only you see the card; opponents see `[Blind Tier-N]`);
   - Gain **1 Gold (`Y`)** if available in the bank (you may still reserve when Gold is empty).
4. **Buy 1 development card**:
   - Purchase either a **face-up board card** or one of your **reserved cards**;
   - **Permanent discounts & Gold**: Purchased cards grant permanent color discounts (e.g., 2 Blue cards reduce every card's Blue cost by 2). Any remaining shortfall can be covered 1-for-1 with **Gold (`Y`)**. Spent tokens return to the bank.

### 1.4 Token Limit & Noble Visits (End-of-Turn Sub-Phases)
- **10-Token Cap (`DISCARD_GEMS`)**: You may hold at most **10 tokens total** (base gems + Gold). Exceeding 10 enters `DISCARD_GEMS` until you discard back down to 10.
- **Noble Visits (`CHOOSE_NOBLE`)**: At the end of your turn, the engine checks your **permanent card bonuses only** (tokens do not count). At most **1 Noble** may visit per turn:
  - 1 qualifying Noble: automatically claimed (`+3 pt`, costs nothing);
  - 2+ qualifying Nobles: enters `CHOOSE_NOBLE` so you pick 1.

---

## 2. Terminal Board UI Guide

```text
+==========================================================================================+
| SPLENDOR | Round 4 [FINAL ROUND] | Goal: 15pt | Phase: MAIN | YOUR TURN                  |
+------------------------------------------------------------------------------------------+
| Nobles:  #1 [3pt: 3W 3U 3G]       #2 [3pt: 4R 4B]          #3 [3pt: 4W 4U]               |
+------------------------------------------------------------------------------------------+
| Bank:     W  x3    U  x2    G  x4    R  x1    B  x4    Y  x3                             |
+------------------------------------------------------------------------------------------+
| Tier 3 (***)   #1  G  5pt        #2  B  3pt        #3  G  4pt        #4  W  3pt          |
| Deck: 16 left    7U 3G             3W 3U 5G 3R       3U 6G 3R          3U 3G 5R 3B       |
+------------------------------------------------------------------------------------------+
| Tier 2 ( **)   #1  U  2pt        #2  R  1pt        #3  W  2pt        #4  B  3pt          |
| Deck: 26 left    5U                2W 2R 3B          5R                6B                |
+------------------------------------------------------------------------------------------+
| Tier 1 (  *)   #1  R  0pt        #2  G  1pt        #3  U  0pt        #4  W  0pt          |
| Deck: 34 left    2W 1G 2B          4B                1W 2G 2R          1U 2G 1R 1B       |
+------------------------------------------------------------------------------------------+
| Player (gem+card)  W       U       G       R       B       Y      Tokens  Score          |
| >alice*           1+2     0+3     2+1     0+0     1+1     1+0      5/10   15pt (7c)      |
|    Reserved R1: [T2 U 3pt | cost: 6U (blind)]                                            |
|  bob              0+1     2+1     0+2     3+1     0+0     1+0      6/10    8pt (5c)      |
|    Reserved R1: [Blind Tier-3]                                                           |
|    Reserved R2: [T1 W 1pt | cost: 4G]                                                    |
+==========================================================================================+
```

### 2.1 Gem Color Codes

| Board Tag | CLI Input | Meaning |
| :---: | :---: | :--- |
| `W` | `w` / `white` | White (Diamond) |
| `U` | `u` / `blue` | Blue (Sapphire — `U` distinguishes Blue from Black `B`) |
| `G` | `g` / `green` | Green (Emerald) |
| `R` | `r` / `red` | Red (Ruby) |
| `B` | `b` / `black` | Black (Onyx) |
| `Y` | `y` / `gold` | Yellow / Gold wildcard (cannot be taken directly with `take`) |

### 2.2 Reading the Board
- **Header**: Current round, `[FINAL ROUND]` banner once triggered, target score, current phase (`MAIN` / `DISCARD_GEMS` / `CHOOSE_NOBLE`), and active player.
- **Nobles**: `#1 [3pt: 3W 3U 3G]` requires 3 White, 3 Blue, and 3 Green **permanent card bonuses** (the right side of `a+b`).
- **Tiers 3 / 2 / 1**: Slots `#1`–`#4` show `#slot  <bonus color>  <points>` on line 1 and `<gem cost>` on line 2.
- **Players (`a+b`)**:
  - `>` marks the current turn player; `*` marks you.
  - **`a+b`**: `a` = held tokens (spent on purchase, counts toward 10-token cap); `b` = permanent card bonuses (never spent, counts toward Nobles).
  - **`Score`**: `15pt (7c)` = 15 prestige points from 7 purchased cards.
  - **`Reserved`**: `R1`–`R3` slots; blind-reserved opponent cards show `[Blind Tier-N]`.

---

## 3. Command Reference

> Tip: Every command supports `<cmd> -h` (e.g. `take -h`, `buy -h`, `reserve -h`).

### 3.1 Pre-Game Room Settings (Waiting Room)

| Command | Description |
| :--- | :--- |
| `set` | Show current room settings and valid ranges |
| `set timeout 60` | Set per-turn timer to 60 seconds (auto-acts on timeout) |
| `set timeout off` (or `0`) | Disable turn timer (default: `Unlimited`) |
| `set target_score 20` | Set winning score target (`5–30`, default `15`) |

### 3.2 In-Game Actions

| Command | Alias | Example | Description |
| :--- | :--- | :--- | :--- |
| `take <c1> <c2> <c3>` | `t` | `take r u g` / `t w g b` | Take 3 distinct base gems |
| `take <c> <c>` | `t` | `take w w` / `t r r` | Take 2 identical base gems (bank must have `>= 4`) |
| `buy <tier> <slot>` | `b` | `buy 1 3` / `b 2 1` | Buy face-up card at `tier` (1–3), `slot` (1–4) |
| `reserve <tier> <slot>` | `u` / `res` | `reserve 2 1` / `u 1 4` | Reserve face-up card and gain 1 Gold (if available) |
| `reserve <tier>` | `u` / `res` | `reserve 3` / `u 2` | Blind-reserve top card from Tier `1–3` deck + 1 Gold |
| `redeem [1-3]` | `r` | `redeem 1` / `r 2` | Buy your reserved card `R1`–`R3` (defaults to `1`) |
| `discard <c...>` | `d` | `discard r b` / `d y` | Discard excess tokens during `DISCARD_GEMS` (including `y`) |
| `noble <index>` | `n` | `noble 2` / `n 1` | Claim a qualifying Noble during `CHOOSE_NOBLE` |
| `pass` | `p` | `pass` | Pass your turn |
| `board` / `show` | — | `board` | Re-render the board |
| `chat <msg>` | `say` | `chat nice move!` | Send a room chat message |
| `leave` / `quit` | — | `leave` | Forfeit and return to the lobby |

---

## 4. Implementation & Turn State Machine

### 4.1 Key Source Files

| File | Responsibility |
| :--- | :--- |
| [`cards.json`](cards.json) | Embedded 90 official development cards (40 T1 / 30 T2 / 20 T3) & 10 Nobles |
| [`models.rs`](models.rs) | `Card`, `ReservedCard`, `Noble`, `PlayerState`, `TurnPhase`, `SplendorState` |
| [`mod.rs`](mod.rs) | `SplendorMatch` rules, `legal_actions`, `bot_prompt_summary`, `heuristic_pick`, blind-view cropping |
| [`crates/client-rs/src/render.rs`](../../../client-rs/src/render.rs) | Rust CLI 92-column ANSI board renderer |
| [`client-py/client/renderers/splendor.py`](../../../../client-py/client/renderers/splendor.py) | Python CLI renderer & command parser |
| [`client-py/client/tui/splendor.py`](../../../../client-py/client/tui/splendor.py) | Interactive Textual TUI Splendor board widget |

### 4.2 Turn & Sub-Phase State Machine

```mermaid
stateDiagram-v2
    [*] --> MAIN
    MAIN --> DISCARD_GEMS: total_tokens > 10
    DISCARD_GEMS --> DISCARD_GEMS: still > 10 after discard
    DISCARD_GEMS --> CheckNoble: total_tokens <= 10
    MAIN --> CheckNoble: total_tokens <= 10
    state CheckNoble <<choice>>
    CheckNoble --> CHOOSE_NOBLE: >= 2 qualifying Nobles
    CheckNoble --> NextTurn: 0 or 1 Noble (auto-claimed)
    CHOOSE_NOBLE --> NextTurn: choose_noble selects 1
    NextTurn --> MAIN: Advance to next player
    NextTurn --> [*]: final_round and back to starting player
```
