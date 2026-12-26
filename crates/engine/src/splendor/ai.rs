//! Single-source-of-truth AI representation, fast zero-JSON transition kernel,
//! 5! color-permutation symmetry augmentation, and Determinized PUCT MCTS for Splendor.
//!
//! Both offline RL training (via PyO3 `splendor-engine-py`) and online server inference
//! (`OnnxMctsBot` in `boardgame-server`) share this exact encoder and action table,
//! eliminating train/serve feature drift.

use rand::Rng;
use rand::seq::SliceRandom;
use serde_json::{Value, json};

use crate::base::RuleError;
use crate::splendor::models::{
    COLOR_CODES, Card, MAX_RESERVED, MAX_TOKENS, NUM_COLORS, PlayerState, ReservedCard,
    SplendorState, TurnPhase, parse_gem_color,
};
use crate::splendor::{SplendorMatch, compute_payment};

/// Canonical observation dimension (2-4 players, viewer-isolated).
/// Breakdown:
/// - Global & bank:              22
/// - Board (3 tiers x 4 x 18):  216
/// - Nobles (5 x 8):             40
/// - Self (20 + 3 x 18):         74
/// - Opponents (3 x (18+3x15)): 189
///
/// Total: 541
pub const OBS_DIM: usize = 541;

/// Fixed discrete action space covering all 2-4 player Splendor moves and sub-phases.
///
/// Layout:
/// - `0..12`:  `buy_board`     (tier_idx * 4 + slot_idx, tier 1..=3, slot 1..=4)
/// - `12..15`: `buy_reserved`  (res_idx 0..3)
/// - `15..27`: `reserve` board (tier_idx * 4 + slot_idx)
/// - `27..30`: `reserve` blind (tier_idx 0..3)
/// - `30..35`: `take_gems` 2 identical (color 0..5)
/// - `35..45`: `take_gems` 3 distinct  (10 lexicographic triples)
/// - `45..55`: `take_gems` 2 distinct  (10 lexicographic pairs, legal only if 2 bank piles left)
/// - `55..60`: `take_gems` 1 color     (color 0..5, legal only if 1 bank pile left)
/// - `60`:     `pass`                  (legal only if no other main action exists)
/// - `61..66`: `discard_gems` 1 color  (color 0..5, DiscardGems sub-phase)
/// - `66`:     `discard_gems` 1 gold   (DiscardGems sub-phase)
/// - `67..72`: `choose_noble`          (noble slot 0..5, ChooseNoble sub-phase)
pub const ACTION_DIM: usize = 72;

/// Maximum supported players in a Splendor match (used for per-seat value vectors).
pub const MAX_PLAYERS: usize = 4;

/// Number of auxiliary scalar targets predicted alongside policy & value:
/// `[final_score_margin_norm, remaining_turns_norm]`.
pub const AUX_DIM: usize = 2;

pub const IDENTITY_PERM: [usize; NUM_COLORS] = [0, 1, 2, 3, 4];

pub const ACTION_BUY_BOARD_START: usize = 0;
pub const ACTION_BUY_RESERVED_START: usize = 12;
pub const ACTION_RESERVE_BOARD_START: usize = 15;
pub const ACTION_RESERVE_BLIND_START: usize = 27;
pub const ACTION_TAKE_2_SAME_START: usize = 30;
pub const ACTION_TAKE_3_DIFF_START: usize = 35;
pub const ACTION_TAKE_2_DIFF_START: usize = 45;
pub const ACTION_TAKE_1_START: usize = 55;
pub const ACTION_PASS: usize = 60;
pub const ACTION_DISCARD_COLOR_START: usize = 61;
pub const ACTION_DISCARD_GOLD: usize = 66;
pub const ACTION_CHOOSE_NOBLE_START: usize = 67;

pub const TRIPLES: [(usize, usize, usize); 10] = [
    (0, 1, 2),
    (0, 1, 3),
    (0, 1, 4),
    (0, 2, 3),
    (0, 2, 4),
    (0, 3, 4),
    (1, 2, 3),
    (1, 2, 4),
    (1, 3, 4),
    (2, 3, 4),
];

pub const PAIRS: [(usize, usize); 10] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 4),
];

/// Map any 3 distinct colors (in arbitrary order) to `0..10`.
#[inline]
pub fn triple_to_offset(mut a: usize, mut b: usize, mut c: usize) -> usize {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    for (idx, &(x, y, z)) in TRIPLES.iter().enumerate() {
        if x == a && y == b && z == c {
            return idx;
        }
    }
    unreachable!("invalid triple ({a}, {b}, {c})")
}

/// Map any 2 distinct colors (in arbitrary order) to `0..10`.
#[inline]
pub fn pair_to_offset(mut a: usize, mut b: usize) -> usize {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    for (idx, &(x, y)) in PAIRS.iter().enumerate() {
        if x == a && y == b {
            return idx;
        }
    }
    unreachable!("invalid pair ({a}, {b})")
}

/// Generate a uniform random permutation `old_color -> new_color` in S_5 (120 symmetries).
pub fn random_color_perm<R: Rng + ?Sized>(rng: &mut R) -> [usize; NUM_COLORS] {
    let mut perm = IDENTITY_PERM;
    perm.shuffle(rng);
    perm
}

/// Compute `inv_perm` where `inv_perm[new_color] = old_color`.
#[inline]
pub fn invert_perm(perm: &[usize; NUM_COLORS]) -> [usize; NUM_COLORS] {
    let mut inv = [0usize; NUM_COLORS];
    for (old_c, &new_c) in perm.iter().enumerate() {
        inv[new_c] = old_c;
    }
    inv
}

/// Map an action ID from the original color space into the permuted color space (`old -> new`).
#[inline]
pub fn permute_action_id(action_id: usize, perm: &[usize; NUM_COLORS]) -> usize {
    if action_id < ACTION_TAKE_2_SAME_START {
        action_id
    } else if action_id < ACTION_TAKE_3_DIFF_START {
        ACTION_TAKE_2_SAME_START + perm[action_id - ACTION_TAKE_2_SAME_START]
    } else if action_id < ACTION_TAKE_2_DIFF_START {
        let (a, b, c) = TRIPLES[action_id - ACTION_TAKE_3_DIFF_START];
        ACTION_TAKE_3_DIFF_START + triple_to_offset(perm[a], perm[b], perm[c])
    } else if action_id < ACTION_TAKE_1_START {
        let (a, b) = PAIRS[action_id - ACTION_TAKE_2_DIFF_START];
        ACTION_TAKE_2_DIFF_START + pair_to_offset(perm[a], perm[b])
    } else if action_id < ACTION_PASS {
        ACTION_TAKE_1_START + perm[action_id - ACTION_TAKE_1_START]
    } else if action_id == ACTION_PASS {
        ACTION_PASS
    } else if action_id < ACTION_DISCARD_GOLD {
        ACTION_DISCARD_COLOR_START + perm[action_id - ACTION_DISCARD_COLOR_START]
    } else {
        action_id
    }
}

// ======================================================================
// Canonical State Observation Encoder (541 floats, viewer-isolated)
// ======================================================================

/// Encode state from `player_id`'s canonical perspective without color permutation.
#[inline]
pub fn encode_observation(state: &SplendorState, player_id: &str) -> [f32; OBS_DIM] {
    encode_observation_with_perm(state, player_id, &IDENTITY_PERM)
}

/// Encode state from `player_id`'s canonical perspective under color bijection `perm` (`old -> new`).
///
/// Strictly respects hidden information: opponent `blind` reserved cards expose only `tier`,
/// never their cost, bonus, or points.
pub fn encode_observation_with_perm(
    state: &SplendorState,
    player_id: &str,
    perm: &[usize; NUM_COLORS],
) -> [f32; OBS_DIM] {
    let inv = invert_perm(perm);
    let mut out = [0.0f32; OBS_DIM];
    let mut idx = 0usize;

    let Some(me) = state.players.get(player_id) else {
        return out;
    };
    let my_order_idx = state
        .player_order
        .iter()
        .position(|p| p == player_id)
        .unwrap_or(0);
    let num_players = state.player_order.len().max(2);
    let win_f = (state.winning_score.max(1)) as f32;

    // ------------------------------------------------------------------
    // Block 1: Global & Bank (22 floats)
    // ------------------------------------------------------------------
    for &old_c in &inv {
        out[idx] = state.bank_gems[old_c] as f32 / 7.0;
        idx += 1;
    }
    for &old_c in &inv {
        out[idx] = if state.bank_gems[old_c] >= 4 {
            1.0
        } else {
            0.0
        };
        idx += 1;
    }
    out[idx] = state.bank_gold as f32 / 5.0;
    idx += 1;

    let deck_denoms = [40.0f32, 30.0f32, 20.0f32];
    for t in 0..3 {
        out[idx] = state.decks[t].len() as f32 / deck_denoms[t];
        idx += 1;
    }
    out[idx] = (state.round_num as f32 / 40.0).min(1.5);
    idx += 1;
    out[idx] = if state.final_round { 1.0 } else { 0.0 };
    idx += 1;

    // Phase one-hot (3)
    match state.phase {
        TurnPhase::Main => out[idx] = 1.0,
        TurnPhase::DiscardGems => out[idx + 1] = 1.0,
        TurnPhase::ChooseNoble => out[idx + 2] = 1.0,
    }
    idx += 3;

    out[idx] = (num_players.saturating_sub(2) as f32) / 2.0;
    idx += 1;
    out[idx] = state.winning_score as f32 / 15.0;
    idx += 1;
    let excess = if state.phase == TurnPhase::DiscardGems {
        me.total_tokens().saturating_sub(MAX_TOKENS) as f32 / 3.0
    } else {
        0.0
    };
    out[idx] = excess;
    idx += 1;

    debug_assert_eq!(idx, 22);

    // ------------------------------------------------------------------
    // Block 2: Board Cards (3 tiers x 4 slots x 18 = 216 floats)
    // ------------------------------------------------------------------
    let mut can_buy_any_board = false;
    for row in &state.board {
        for slot_idx in 0..4 {
            if let Some(card) = row.get(slot_idx) {
                let affordable = write_card_features(&mut out, &mut idx, card, me, perm, &inv);
                if affordable {
                    can_buy_any_board = true;
                }
            } else {
                idx += 18;
            }
        }
    }
    debug_assert_eq!(idx, 22 + 216);

    // ------------------------------------------------------------------
    // Block 3: Nobles (5 slots x 8 = 40 floats)
    // ------------------------------------------------------------------
    for slot_idx in 0..5 {
        if let Some(noble) = state.nobles.get(slot_idx) {
            out[idx] = 1.0;
            idx += 1;
            out[idx] = noble.points as f32 / 3.0;
            idx += 1;
            let mut shortfall_sum = 0u32;
            for &old_c in &inv {
                let req = noble.cost[old_c];
                out[idx] = req as f32 / 4.0;
                idx += 1;
                shortfall_sum += req.saturating_sub(me.bonuses[old_c]);
            }
            out[idx] = if state.phase == TurnPhase::ChooseNoble {
                if state.eligible_nobles.contains(&slot_idx) {
                    1.0
                } else {
                    0.0
                }
            } else {
                1.0 - (shortfall_sum as f32 / 12.0).min(1.0)
            };
            idx += 1;
        } else {
            idx += 8;
        }
    }
    debug_assert_eq!(idx, 22 + 216 + 40);

    // ------------------------------------------------------------------
    // Block 4: Self (Seat 0) (20 + 3 x 18 = 74 floats)
    // ------------------------------------------------------------------
    let best_opp_score = state
        .player_order
        .iter()
        .filter(|pid| pid.as_str() != player_id)
        .filter_map(|pid| state.players.get(pid).map(|p| p.score))
        .max()
        .unwrap_or(0);

    let mut can_buy_any_reserved = false;
    for res in &me.reserved {
        if compute_payment(me, &res.card).is_ok() {
            can_buy_any_reserved = true;
            break;
        }
    }

    out[idx] = me.score as f32 / win_f;
    idx += 1;
    out[idx] = (me.purchased_count as f32 / 20.0).min(1.5);
    idx += 1;
    for &old_c in &inv {
        out[idx] = me.gems[old_c] as f32 / 7.0;
        idx += 1;
    }
    out[idx] = me.gold as f32 / 5.0;
    idx += 1;
    out[idx] = me.total_tokens() as f32 / MAX_TOKENS as f32;
    idx += 1;
    for &old_c in &inv {
        out[idx] = (me.bonuses[old_c] as f32 / 7.0).min(1.5);
        idx += 1;
    }
    out[idx] = me.reserved.len() as f32 / MAX_RESERVED as f32;
    idx += 1;
    out[idx] = me.nobles.len() as f32 / 3.0;
    idx += 1;
    out[idx] = ((me.score as f32 - best_opp_score as f32) / 15.0).clamp(-1.0, 1.0);
    idx += 1;
    out[idx] = (state.winning_score.saturating_sub(me.score) as f32 / 15.0).min(1.0);
    idx += 1;
    out[idx] = if can_buy_any_board { 1.0 } else { 0.0 };
    idx += 1;
    out[idx] = if can_buy_any_reserved { 1.0 } else { 0.0 };
    idx += 1;

    // Self reserved cards (own blind cards ARE visible to self)
    for slot in 0..MAX_RESERVED {
        if let Some(res) = me.reserved.get(slot) {
            write_card_features(&mut out, &mut idx, &res.card, me, perm, &inv);
        } else {
            idx += 18;
        }
    }
    debug_assert_eq!(idx, 22 + 216 + 40 + 74);

    // ------------------------------------------------------------------
    // Block 5: Opponents in clockwise order (3 x 63 = 189 floats)
    // ------------------------------------------------------------------
    for offset in 1..=3 {
        if offset < num_players {
            let opp_pid = &state.player_order[(my_order_idx + offset) % num_players];
            if let Some(opp) = state.players.get(opp_pid) {
                out[idx] = 1.0; // present
                idx += 1;
                out[idx] = opp.score as f32 / win_f;
                idx += 1;
                out[idx] = (opp.purchased_count as f32 / 20.0).min(1.5);
                idx += 1;
                for &old_c in &inv {
                    out[idx] = opp.gems[old_c] as f32 / 7.0;
                    idx += 1;
                }
                out[idx] = opp.gold as f32 / 5.0;
                idx += 1;
                out[idx] = opp.total_tokens() as f32 / MAX_TOKENS as f32;
                idx += 1;
                for &old_c in &inv {
                    out[idx] = (opp.bonuses[old_c] as f32 / 7.0).min(1.5);
                    idx += 1;
                }
                out[idx] = opp.reserved.len() as f32 / MAX_RESERVED as f32;
                idx += 1;
                out[idx] = opp.nobles.len() as f32 / 3.0;
                idx += 1;
                out[idx] = if opp.score + 3 >= state.winning_score {
                    1.0
                } else {
                    0.0
                };
                idx += 1;

                // Opponent reserved cards (3 x 15 = 45 floats; blind cards stay strictly hidden)
                for slot in 0..MAX_RESERVED {
                    if let Some(res) = opp.reserved.get(slot) {
                        out[idx] = 1.0; // present
                        idx += 1;
                        let visible = !res.blind || state.is_over;
                        out[idx] = if visible { 1.0 } else { 0.0 };
                        idx += 1;
                        out[idx] = res.card.tier as f32 / 3.0;
                        idx += 1;
                        if visible {
                            out[idx] = res.card.points as f32 / 5.0;
                            idx += 1;
                            out[idx + perm[res.card.bonus]] = 1.0;
                            idx += NUM_COLORS;
                            for &old_c in &inv {
                                out[idx] = res.card.cost[old_c] as f32 / 7.0;
                                idx += 1;
                            }
                            out[idx] = if compute_payment(opp, &res.card).is_ok() {
                                1.0
                            } else {
                                0.0
                            };
                            idx += 1;
                        } else {
                            idx += 12;
                        }
                    } else {
                        idx += 15;
                    }
                }
            } else {
                idx += 63;
            }
        } else {
            idx += 63;
        }
    }

    debug_assert_eq!(idx, OBS_DIM);
    out
}

#[inline]
fn write_card_features(
    out: &mut [f32; OBS_DIM],
    idx: &mut usize,
    card: &Card,
    viewer: &PlayerState,
    perm: &[usize; NUM_COLORS],
    inv: &[usize; NUM_COLORS],
) -> bool {
    out[*idx] = 1.0; // present
    *idx += 1;
    out[*idx] = card.points as f32 / 5.0;
    *idx += 1;
    // Bonus one-hot in permuted color space
    out[*idx + perm[card.bonus]] = 1.0;
    *idx += NUM_COLORS;
    // Cost in permuted color space
    for &old_c in inv {
        out[*idx] = card.cost[old_c] as f32 / 7.0;
        *idx += 1;
    }
    // Viewer shortfall per color (after permanent bonuses & held gems) + affordability
    let mut total_shortfall = 0u32;
    for &old_c in inv {
        let need = card.cost[old_c].saturating_sub(viewer.bonuses[old_c]);
        let sf = need.saturating_sub(viewer.gems[old_c]);
        out[*idx] = sf as f32 / 7.0;
        *idx += 1;
        total_shortfall += sf;
    }
    let affordable = total_shortfall <= viewer.gold;
    out[*idx] = if affordable { 1.0 } else { 0.0 };
    *idx += 1;
    affordable
}

// ======================================================================
// Fixed Legal Action Mask & JSON Conversion
// ======================================================================

/// Compute legal action mask in the original color space.
#[inline]
pub fn legal_action_mask(state: &SplendorState, player_id: &str) -> [bool; ACTION_DIM] {
    legal_action_mask_with_perm(state, player_id, &IDENTITY_PERM)
}

/// Compute legal action mask under color bijection `perm` (`old -> new`).
pub fn legal_action_mask_with_perm(
    state: &SplendorState,
    player_id: &str,
    perm: &[usize; NUM_COLORS],
) -> [bool; ACTION_DIM] {
    let mut mask = [false; ACTION_DIM];
    if state.is_over || state.current_player_id() != Some(player_id) {
        return mask;
    }
    let Some(player) = state.players.get(player_id) else {
        return mask;
    };

    match state.phase {
        TurnPhase::DiscardGems => {
            for c in 0..NUM_COLORS {
                if player.gems[c] > 0 {
                    mask[ACTION_DISCARD_COLOR_START + perm[c]] = true;
                }
            }
            if player.gold > 0 {
                mask[ACTION_DISCARD_GOLD] = true;
            }
            return mask;
        }
        TurnPhase::ChooseNoble => {
            for &noble_idx in &state.eligible_nobles {
                if noble_idx < 5 && noble_idx < state.nobles.len() {
                    mask[ACTION_CHOOSE_NOBLE_START + noble_idx] = true;
                }
            }
            return mask;
        }
        TurnPhase::Main => {}
    }

    let mut any_legal = false;

    // 1. Buy board cards (0..12)
    for tier_idx in 0..3 {
        for (slot_idx, card) in state.board[tier_idx].iter().enumerate() {
            if slot_idx < 4 && compute_payment(player, card).is_ok() {
                mask[ACTION_BUY_BOARD_START + tier_idx * 4 + slot_idx] = true;
                any_legal = true;
            }
        }
    }

    // 2. Buy reserved cards (12..15)
    for (res_idx, res) in player.reserved.iter().enumerate() {
        if res_idx < MAX_RESERVED && compute_payment(player, &res.card).is_ok() {
            mask[ACTION_BUY_RESERVED_START + res_idx] = true;
            any_legal = true;
        }
    }

    // 3. Reserve face-up / blind (15..30)
    if player.reserved.len() < MAX_RESERVED {
        for tier_idx in 0..3 {
            for slot_idx in 0..state.board[tier_idx].len().min(4) {
                mask[ACTION_RESERVE_BOARD_START + tier_idx * 4 + slot_idx] = true;
                any_legal = true;
            }
            if !state.decks[tier_idx].is_empty() {
                mask[ACTION_RESERVE_BLIND_START + tier_idx] = true;
                any_legal = true;
            }
        }
    }

    // 4. Take 2 identical gems (30..35) — only when token cap leaves >= 2 slots
    let cap_space = MAX_TOKENS.saturating_sub(player.total_tokens()) as usize;
    if cap_space >= 2 {
        for c in 0..NUM_COLORS {
            if state.bank_gems[c] >= 4 {
                mask[ACTION_TAKE_2_SAME_START + perm[c]] = true;
                any_legal = true;
            }
        }
    }

    // 5. Take distinct gems (35..60) — capped by both bank piles and remaining token space
    let avail: Vec<usize> = (0..NUM_COLORS)
        .filter(|&c| state.bank_gems[c] > 0)
        .collect();
    let req_distinct = avail.len().min(3).min(cap_space);
    match req_distinct {
        3 => {
            for i in 0..avail.len() {
                for j in (i + 1)..avail.len() {
                    for k in (j + 1)..avail.len() {
                        let off = triple_to_offset(perm[avail[i]], perm[avail[j]], perm[avail[k]]);
                        mask[ACTION_TAKE_3_DIFF_START + off] = true;
                        any_legal = true;
                    }
                }
            }
        }
        2 => {
            for i in 0..avail.len() {
                for j in (i + 1)..avail.len() {
                    let off = pair_to_offset(perm[avail[i]], perm[avail[j]]);
                    mask[ACTION_TAKE_2_DIFF_START + off] = true;
                    any_legal = true;
                }
            }
        }
        1 => {
            for &c in &avail {
                mask[ACTION_TAKE_1_START + perm[c]] = true;
                any_legal = true;
            }
        }
        _ => {}
    }

    // 6. Pass (60) only if no other main action is legal
    if !any_legal {
        mask[ACTION_PASS] = true;
    }

    mask
}

/// Convert fixed action ID `0..72` into the exact JSON action payload accepted by `SplendorMatch`.
pub fn action_id_to_json(action_id: usize) -> Value {
    match action_id {
        0..=11 => {
            let tier = action_id / 4 + 1;
            let slot = action_id % 4 + 1;
            json!({"type": "buy_board", "tier": tier, "slot": slot})
        }
        12..=14 => {
            let index = (action_id - ACTION_BUY_RESERVED_START) + 1;
            json!({"type": "buy_reserved", "index": index})
        }
        15..=26 => {
            let rel = action_id - ACTION_RESERVE_BOARD_START;
            let tier = rel / 4 + 1;
            let slot = rel % 4 + 1;
            json!({"type": "reserve", "tier": tier, "slot": slot})
        }
        27..=29 => {
            let tier = (action_id - ACTION_RESERVE_BLIND_START) + 1;
            json!({"type": "reserve", "tier": tier, "slot": null})
        }
        30..=34 => {
            let c = action_id - ACTION_TAKE_2_SAME_START;
            let code = COLOR_CODES[c].to_lowercase();
            json!({"type": "take_gems", "colors": [code, code]})
        }
        35..=44 => {
            let (a, b, c) = TRIPLES[action_id - ACTION_TAKE_3_DIFF_START];
            json!({
                "type": "take_gems",
                "colors": [
                    COLOR_CODES[a].to_lowercase(),
                    COLOR_CODES[b].to_lowercase(),
                    COLOR_CODES[c].to_lowercase(),
                ]
            })
        }
        45..=54 => {
            let (a, b) = PAIRS[action_id - ACTION_TAKE_2_DIFF_START];
            json!({
                "type": "take_gems",
                "colors": [
                    COLOR_CODES[a].to_lowercase(),
                    COLOR_CODES[b].to_lowercase(),
                ]
            })
        }
        55..=59 => {
            let c = action_id - ACTION_TAKE_1_START;
            json!({"type": "take_gems", "colors": [COLOR_CODES[c].to_lowercase()]})
        }
        60 => json!({"type": "pass"}),
        61..=65 => {
            let c = action_id - ACTION_DISCARD_COLOR_START;
            json!({"type": "discard_gems", "colors": [COLOR_CODES[c].to_lowercase()]})
        }
        66 => json!({"type": "discard_gems", "colors": ["y"]}),
        67..=71 => {
            let idx = (action_id - ACTION_CHOOSE_NOBLE_START) + 1;
            json!({"type": "choose_noble", "index": idx})
        }
        _ => json!({"type": "pass"}),
    }
}

/// Convert a JSON action payload (e.g. from `GameMatch::legal_actions`) into fixed action ID `0..72`.
pub fn json_to_action_id(action: &Value) -> Option<usize> {
    let atype = action.get("type")?.as_str()?;
    match atype {
        "buy_board" => {
            let tier = action.get("tier")?.as_u64()? as usize;
            let slot = action.get("slot")?.as_u64()? as usize;
            if (1..=3).contains(&tier) && (1..=4).contains(&slot) {
                Some(ACTION_BUY_BOARD_START + (tier - 1) * 4 + (slot - 1))
            } else {
                None
            }
        }
        "buy_reserved" => {
            let idx = action.get("index").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            if (1..=MAX_RESERVED).contains(&idx) {
                Some(ACTION_BUY_RESERVED_START + (idx - 1))
            } else {
                None
            }
        }
        "reserve" => {
            let tier = action.get("tier")?.as_u64()? as usize;
            if !(1..=3).contains(&tier) {
                return None;
            }
            match action.get("slot") {
                None | Some(Value::Null) => Some(ACTION_RESERVE_BLIND_START + (tier - 1)),
                Some(v) => {
                    let slot = v.as_u64()? as usize;
                    if (1..=4).contains(&slot) {
                        Some(ACTION_RESERVE_BOARD_START + (tier - 1) * 4 + (slot - 1))
                    } else {
                        None
                    }
                }
            }
        }
        "take_gems" => {
            let arr = action.get("colors")?.as_array()?;
            let mut cols = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str()?;
                cols.push(parse_gem_color(s, false).ok()?);
            }
            match cols.len() {
                1 => Some(ACTION_TAKE_1_START + cols[0]),
                2 if cols[0] == cols[1] => Some(ACTION_TAKE_2_SAME_START + cols[0]),
                2 => Some(ACTION_TAKE_2_DIFF_START + pair_to_offset(cols[0], cols[1])),
                3 => Some(ACTION_TAKE_3_DIFF_START + triple_to_offset(cols[0], cols[1], cols[2])),
                _ => None,
            }
        }
        "pass" => Some(ACTION_PASS),
        "discard_gems" => {
            let arr = action.get("colors")?.as_array()?;
            if arr.len() != 1 {
                return None;
            }
            let c = parse_gem_color(arr[0].as_str()?, true).ok()?;
            if c == NUM_COLORS {
                Some(ACTION_DISCARD_GOLD)
            } else {
                Some(ACTION_DISCARD_COLOR_START + c)
            }
        }
        "choose_noble" => {
            let idx = action.get("index")?.as_u64()? as usize;
            if (1..=5).contains(&idx) {
                Some(ACTION_CHOOSE_NOBLE_START + (idx - 1))
            } else {
                None
            }
        }
        _ => None,
    }
}

// ======================================================================
// Zero-JSON Fast Transition Kernel (for Self-Play & Online MCTS)
// ======================================================================

/// Apply a fixed action ID directly onto `SplendorState` without JSON or event string allocations.
/// Semantics are 100% identical to `SplendorMatch::apply_action_sync`.
pub fn apply_action_id(state: &mut SplendorState, action_id: usize) -> Result<(), RuleError> {
    if state.is_over {
        return Err(RuleError::new("Game is already over"));
    }
    let actor = state
        .current_player_id()
        .ok_or_else(|| RuleError::new("No active player"))?
        .to_string();

    match state.phase {
        TurnPhase::DiscardGems => {
            let is_gold = action_id == ACTION_DISCARD_GOLD;
            if !is_gold
                && !(ACTION_DISCARD_COLOR_START..ACTION_DISCARD_GOLD).contains(&action_id)
            {
                return Err(RuleError::new("Expected discard_gems action"));
            }
            let remaining = {
                let p = state.players.get_mut(&actor).unwrap();
                if is_gold {
                    if p.gold == 0 {
                        return Err(RuleError::new("No gold to discard"));
                    }
                    p.gold -= 1;
                    state.bank_gold += 1;
                } else {
                    let c = action_id - ACTION_DISCARD_COLOR_START;
                    if p.gems[c] == 0 {
                        return Err(RuleError::new("No gem of that color to discard"));
                    }
                    p.gems[c] -= 1;
                    state.bank_gems[c] += 1;
                }
                p.total_tokens()
            };
            if remaining <= MAX_TOKENS {
                state.phase = TurnPhase::Main;
                finish_turn_fast(state, &actor);
            }
            return Ok(());
        }
        TurnPhase::ChooseNoble => {
            if !(ACTION_CHOOSE_NOBLE_START..ACTION_DIM).contains(&action_id) {
                return Err(RuleError::new("Expected choose_noble action"));
            }
            let slot = action_id - ACTION_CHOOSE_NOBLE_START;
            if !state.eligible_nobles.contains(&slot) || slot >= state.nobles.len() {
                return Err(RuleError::new("Noble slot not eligible"));
            }
            let noble = state.nobles.remove(slot);
            {
                let p = state.players.get_mut(&actor).unwrap();
                p.score += noble.points;
                p.nobles.push(noble);
            }
            state.phase = TurnPhase::Main;
            state.eligible_nobles.clear();
            advance_turn_fast(state);
            return Ok(());
        }
        TurnPhase::Main => {}
    }

    match action_id {
        0..=11 => {
            let tier_idx = action_id / 4;
            let slot_idx = action_id % 4;
            if slot_idx >= state.board[tier_idx].len() {
                return Err(RuleError::new("Board slot empty"));
            }
            let card = state.board[tier_idx][slot_idx].clone();
            let (paid_gems, paid_gold) = compute_payment(&state.players[&actor], &card)?;
            apply_purchase_fast(state, &actor, &card, paid_gems, paid_gold);
            if let Some(rep) = state.decks[tier_idx].pop() {
                state.board[tier_idx][slot_idx] = rep;
            } else {
                state.board[tier_idx].remove(slot_idx);
            }
            finish_turn_fast(state, &actor);
        }
        12..=14 => {
            let res_idx = action_id - ACTION_BUY_RESERVED_START;
            if res_idx >= state.players[&actor].reserved.len() {
                return Err(RuleError::new("Reserved slot empty"));
            }
            let card = state.players[&actor].reserved[res_idx].card.clone();
            let (paid_gems, paid_gold) = compute_payment(&state.players[&actor], &card)?;
            state.players.get_mut(&actor).unwrap().reserved.remove(res_idx);
            apply_purchase_fast(state, &actor, &card, paid_gems, paid_gold);
            finish_turn_fast(state, &actor);
        }
        15..=26 => {
            if state.players[&actor].reserved.len() >= MAX_RESERVED {
                return Err(RuleError::new("Already at max reserved"));
            }
            let rel = action_id - ACTION_RESERVE_BOARD_START;
            let tier_idx = rel / 4;
            let slot_idx = rel % 4;
            if slot_idx >= state.board[tier_idx].len() {
                return Err(RuleError::new("Board slot empty"));
            }
            let card = state.board[tier_idx][slot_idx].clone();
            if let Some(rep) = state.decks[tier_idx].pop() {
                state.board[tier_idx][slot_idx] = rep;
            } else {
                state.board[tier_idx].remove(slot_idx);
            }
            {
                let p = state.players.get_mut(&actor).unwrap();
                let at_cap = p.total_tokens() >= MAX_TOKENS;
                p.reserved.push(ReservedCard { card, blind: false });
                if state.bank_gold > 0 && !at_cap {
                    state.bank_gold -= 1;
                    p.gold += 1;
                }
            }
            check_tokens_or_finish_fast(state, &actor);
        }
        27..=29 => {
            if state.players[&actor].reserved.len() >= MAX_RESERVED {
                return Err(RuleError::new("Already at max reserved"));
            }
            let tier_idx = action_id - ACTION_RESERVE_BLIND_START;
            let card = state.decks[tier_idx]
                .pop()
                .ok_or_else(|| RuleError::new("Deck is empty"))?;
            {
                let p = state.players.get_mut(&actor).unwrap();
                let at_cap = p.total_tokens() >= MAX_TOKENS;
                p.reserved.push(ReservedCard { card, blind: true });
                if state.bank_gold > 0 && !at_cap {
                    state.bank_gold -= 1;
                    p.gold += 1;
                }
            }
            check_tokens_or_finish_fast(state, &actor);
        }
        30..=34 => {
            let held = state.players[&actor].total_tokens();
            if held + 2 > MAX_TOKENS {
                return Err(RuleError::new("Cannot exceed 10 tokens"));
            }
            let c = action_id - ACTION_TAKE_2_SAME_START;
            if state.bank_gems[c] < 4 {
                return Err(RuleError::new("Need at least 4 gems to take 2 identical"));
            }
            state.bank_gems[c] -= 2;
            state.players.get_mut(&actor).unwrap().gems[c] += 2;
            check_tokens_or_finish_fast(state, &actor);
        }
        35..=44 => {
            let held = state.players[&actor].total_tokens();
            if held + 3 > MAX_TOKENS {
                return Err(RuleError::new("Cannot exceed 10 tokens"));
            }
            let (a, b, c) = TRIPLES[action_id - ACTION_TAKE_3_DIFF_START];
            if state.bank_gems[a] == 0 || state.bank_gems[b] == 0 || state.bank_gems[c] == 0 {
                return Err(RuleError::new("Gem pile empty"));
            }
            state.bank_gems[a] -= 1;
            state.bank_gems[b] -= 1;
            state.bank_gems[c] -= 1;
            let p = state.players.get_mut(&actor).unwrap();
            p.gems[a] += 1;
            p.gems[b] += 1;
            p.gems[c] += 1;
            check_tokens_or_finish_fast(state, &actor);
        }
        45..=54 => {
            let held = state.players[&actor].total_tokens();
            let cap_space = MAX_TOKENS.saturating_sub(held) as usize;
            let avail = state.bank_gems.iter().filter(|&&cnt| cnt > 0).count();
            if avail.min(3).min(cap_space) != 2 {
                return Err(RuleError::new(
                    "Take-2-distinct requires exactly 2 allowed distinct gems",
                ));
            }
            let (a, b) = PAIRS[action_id - ACTION_TAKE_2_DIFF_START];
            if state.bank_gems[a] == 0 || state.bank_gems[b] == 0 {
                return Err(RuleError::new("Gem pile empty"));
            }
            state.bank_gems[a] -= 1;
            state.bank_gems[b] -= 1;
            let p = state.players.get_mut(&actor).unwrap();
            p.gems[a] += 1;
            p.gems[b] += 1;
            check_tokens_or_finish_fast(state, &actor);
        }
        55..=59 => {
            let held = state.players[&actor].total_tokens();
            let cap_space = MAX_TOKENS.saturating_sub(held) as usize;
            let avail = state.bank_gems.iter().filter(|&&cnt| cnt > 0).count();
            if avail.min(3).min(cap_space) != 1 {
                return Err(RuleError::new(
                    "Take-1 requires exactly 1 allowed distinct gem",
                ));
            }
            let c = action_id - ACTION_TAKE_1_START;
            if state.bank_gems[c] == 0 {
                return Err(RuleError::new("Gem pile empty"));
            }
            state.bank_gems[c] -= 1;
            state.players.get_mut(&actor).unwrap().gems[c] += 1;
            check_tokens_or_finish_fast(state, &actor);
        }
        60 => {
            advance_turn_fast(state);
        }
        _ => return Err(RuleError::new("Invalid action ID for Main phase")),
    }

    Ok(())
}

#[inline]
fn apply_purchase_fast(
    state: &mut SplendorState,
    actor: &str,
    card: &Card,
    paid_gems: [u32; NUM_COLORS],
    paid_gold: u32,
) {
    let p = state.players.get_mut(actor).unwrap();
    for c in 0..NUM_COLORS {
        p.gems[c] -= paid_gems[c];
        state.bank_gems[c] += paid_gems[c];
    }
    p.gold -= paid_gold;
    state.bank_gold += paid_gold;
    p.bonuses[card.bonus] += 1;
    p.score += card.points;
    p.purchased_count += 1;
}

#[inline]
fn check_tokens_or_finish_fast(state: &mut SplendorState, actor: &str) {
    if state.players[actor].total_tokens() > MAX_TOKENS {
        state.phase = TurnPhase::DiscardGems;
    } else {
        finish_turn_fast(state, actor);
    }
}

#[inline]
fn finish_turn_fast(state: &mut SplendorState, actor: &str) {
    let bonuses = state.players[actor].bonuses;
    let mut eligible = Vec::new();
    for (idx, n) in state.nobles.iter().enumerate() {
        if (0..NUM_COLORS).all(|c| bonuses[c] >= n.cost[c]) {
            eligible.push(idx);
        }
    }
    if eligible.len() == 1 {
        let noble = state.nobles.remove(eligible[0]);
        let p = state.players.get_mut(actor).unwrap();
        p.score += noble.points;
        p.nobles.push(noble);
    } else if eligible.len() > 1 {
        state.phase = TurnPhase::ChooseNoble;
        state.eligible_nobles = eligible;
        return;
    }
    advance_turn_fast(state);
}

#[inline]
fn advance_turn_fast(state: &mut SplendorState) {
    for pid in &state.player_order {
        if state.players[pid].score >= state.winning_score {
            state.final_round = true;
            break;
        }
    }
    let next_idx = (state.current_idx + 1) % state.player_order.len();
    if next_idx == 0 {
        if state.final_round {
            state.is_over = true;
            return;
        }
        state.round_num += 1;
    }
    state.current_idx = next_idx;
}

/// Compute zero-mean terminal payoff in `[-1.0, 1.0]` for each seat index `0..player_order.len()`.
///
/// Exact zero-sum properties for all player counts `n in 2..=4`:
/// - Sole winner (`k = 1`): winner gets `+1.0`, each loser gets `-1.0 / (n - 1)`
///   (`2P: +1/-1`, `3P: +1/-0.5/-0.5`, `4P: +1/-0.333/-0.333/-0.333`).
/// - Co-winners (`1 < k < n`): each co-winner gets `(n - k) / (k * (n - 1))`,
///   each loser gets `-1.0 / (n - 1)` (strictly zero-sum).
/// - All tied (`k == n`): all seats get `0.0`.
pub fn terminal_values(state: &SplendorState) -> Vec<f32> {
    let n = state.player_order.len();
    if n == 0 {
        return Vec::new();
    }
    let mut best_score = 0u32;
    let mut best_cards = u32::MAX;
    for pid in &state.player_order {
        let p = &state.players[pid];
        if p.score > best_score || (p.score == best_score && p.purchased_count < best_cards) {
            best_score = p.score;
            best_cards = p.purchased_count;
        }
    }

    let winners: Vec<bool> = state
        .player_order
        .iter()
        .map(|pid| {
            let p = &state.players[pid];
            p.score == best_score && p.purchased_count == best_cards
        })
        .collect();
    let num_winners = winners.iter().filter(|&&w| w).count();

    if num_winners == 0 || num_winners == n {
        return vec![0.0; n];
    }
    let denom = (n - 1) as f32;
    let win_payoff = if num_winners == 1 {
        1.0
    } else {
        ((n - num_winners) as f32) / ((num_winners as f32) * denom)
    };
    let loss_payoff = -1.0 / denom;

    winners
        .into_iter()
        .map(|w| if w { win_payoff } else { loss_payoff })
        .collect()
}

/// Compute zero-mean rank-shaped terminal payoffs blended with pure win/loss (`rank_blend in [0, 1]`).
///
/// Ranks players by Splendor rules `(score DESC, purchased_count ASC)`, averages tied rank slots
/// on `[-1.0, +1.0]`, and returns `(1 - rank_blend) * pure + rank_blend * ranked`.
/// For 2 players, rank payoff equals pure win/loss identically.
pub fn ranked_terminal_values(state: &SplendorState, rank_blend: f32) -> Vec<f32> {
    let pure = terminal_values(state);
    let n = pure.len();
    let blend = rank_blend.clamp(0.0, 1.0);
    if n <= 2 || blend <= 1e-6 {
        return pure;
    }

    // Sort seat indices by (score DESC, purchased_count ASC)
    let mut order: Vec<(usize, u32, u32)> = state
        .player_order
        .iter()
        .enumerate()
        .map(|(i, pid)| {
            let p = &state.players[pid];
            (i, p.score, p.purchased_count)
        })
        .collect();
    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    // Linearly spaced rank rewards from +1.0 (rank 0) down to -1.0 (rank n-1), mean = 0.0
    let mut rank_payoffs = vec![0.0f32; n];
    let mut start = 0usize;
    while start < n {
        let mut end = start + 1;
        while end < n && order[end].1 == order[start].1 && order[end].2 == order[start].2 {
            end += 1;
        }
        let avg_slot = ((start + end - 1) as f32) * 0.5;
        let val = 1.0 - 2.0 * avg_slot / ((n - 1) as f32);
        for &(seat_i, _, _) in &order[start..end] {
            rank_payoffs[seat_i] = val;
        }
        start = end;
    }

    pure.into_iter()
        .zip(rank_payoffs)
        .map(|(p, r)| (1.0 - blend) * p + blend * r)
        .collect()
}

/// Extract relative clockwise 4-seat value vector `[v_actor, v_opp1, v_opp2, v_opp3]`
/// from an absolute per-seat value slice, zero-padded for unused seats (`n < 4`).
#[inline]
pub fn relative_seat_values(abs_values: &[f32], actor_idx: usize) -> [f32; MAX_PLAYERS] {
    let n = abs_values.len();
    let mut out = [0.0f32; MAX_PLAYERS];
    for offset in 0..n.min(MAX_PLAYERS) {
        out[offset] = abs_values[(actor_idx + offset) % n];
    }
    out
}

// ======================================================================
// Fast Zero-JSON Heuristic Policy (for BC Warm-Start & Benchmarks)
// ======================================================================

/// Fast zero-JSON heuristic returning a legal action ID `0..72` for the current actor.
/// Matches and slightly refines `SplendorMatch::heuristic_pick` without allocating JSON.
pub fn heuristic_action_id(state: &SplendorState) -> usize {
    let Some(actor) = state.current_player_id() else {
        return ACTION_PASS;
    };
    let mask = legal_action_mask(state, actor);
    let me = &state.players[actor];

    match state.phase {
        TurnPhase::ChooseNoble => {
            for (a, &is_legal) in mask
                .iter()
                .enumerate()
                .take(ACTION_DIM)
                .skip(ACTION_CHOOSE_NOBLE_START)
            {
                if is_legal {
                    return a;
                }
            }
            ACTION_PASS
        }
        TurnPhase::DiscardGems => {
            let mut best_a = ACTION_DISCARD_GOLD;
            let mut best_s = i64::MIN;
            for (c, &gem_cnt) in me.gems.iter().enumerate().take(NUM_COLORS) {
                let a = ACTION_DISCARD_COLOR_START + c;
                if mask[a] {
                    let s = gem_cnt as i64;
                    if s > best_s {
                        best_s = s;
                        best_a = a;
                    }
                }
            }
            if best_s == i64::MIN && mask[ACTION_DISCARD_GOLD] {
                ACTION_DISCARD_GOLD
            } else {
                best_a
            }
        }
        TurnPhase::Main => {
            let mut noble_weights = [0i64; NUM_COLORS];
            for n in &state.nobles {
                for c in 0..NUM_COLORS {
                    if n.cost[c] > me.bonuses[c] {
                        noble_weights[c] += 1;
                    }
                }
            }

            let mut target_shortfall = [0i64; NUM_COLORS];
            let mut best_metric = f64::MAX;
            for tier_cards in &state.board {
                for card in tier_cards {
                    let mut sf = [0i64; NUM_COLORS];
                    let mut dist = 0i64;
                    for c in 0..NUM_COLORS {
                        let need = card.cost[c].saturating_sub(me.bonuses[c]);
                        let short = need.saturating_sub(me.gems[c]) as i64;
                        sf[c] = short;
                        dist += short;
                    }
                    if dist > 0 {
                        let nw = noble_weights[card.bonus] as f64;
                        let metric = (dist as f64) - (card.points as f64) * 0.65 - nw * 0.3;
                        if metric < best_metric {
                            best_metric = metric;
                            target_shortfall = sf;
                        }
                    }
                }
            }

            // Also consider reserved cards as target if nearly affordable
            for res in &me.reserved {
                let mut sf = [0i64; NUM_COLORS];
                let mut dist = 0i64;
                for c in 0..NUM_COLORS {
                    let need = res.card.cost[c].saturating_sub(me.bonuses[c]);
                    let short = need.saturating_sub(me.gems[c]) as i64;
                    sf[c] = short;
                    dist += short;
                }
                if dist > 0 {
                    let nw = noble_weights[res.card.bonus] as f64;
                    let metric = (dist as f64) - (res.card.points as f64) * 0.75 - nw * 0.3 - 0.3;
                    if metric < best_metric {
                        best_metric = metric;
                        target_shortfall = sf;
                    }
                }
            }

            let my_tokens = me.total_tokens() as i64;
            let mut best_a = ACTION_PASS;
            let mut best_v = i64::MIN;

            for (a, &is_legal) in mask.iter().enumerate() {
                if !is_legal {
                    continue;
                }
                let val = match a {
                    0..=11 => {
                        let t = a / 4;
                        let s = a % 4;
                        let c = &state.board[t][s];
                        1000 + (c.points as i64) * 120 + noble_weights[c.bonus] * 35 + ((t + 1) as i64) * 12
                    }
                    12..=14 => {
                        let r = a - ACTION_BUY_RESERVED_START;
                        let c = &me.reserved[r].card;
                        1000 + (c.points as i64) * 120 + noble_weights[c.bonus] * 35 + 15
                    }
                    15..=26 => {
                        let mut s = 110i64;
                        if state.bank_gold > 0 && my_tokens < MAX_TOKENS as i64 {
                            s += 40;
                        }
                        s
                    }
                    27..=29 => {
                        let mut s = 60i64;
                        if state.bank_gold > 0 && my_tokens < MAX_TOKENS as i64 {
                            s += 40;
                        }
                        s
                    }
                    30..=34 => {
                        let c = a - ACTION_TAKE_2_SAME_START;
                        let mut s = 340i64;
                        if target_shortfall[c] > 0 {
                            s += 160;
                        }
                        s += noble_weights[c] * 16;
                        if my_tokens + 2 > MAX_TOKENS as i64 {
                            s -= 90;
                        }
                        s
                    }
                    35..=44 => {
                        let (c0, c1, c2) = TRIPLES[a - ACTION_TAKE_3_DIFF_START];
                        let mut s = 360i64;
                        for c in [c0, c1, c2] {
                            if target_shortfall[c] > 0 {
                                s += 80;
                            }
                            s += noble_weights[c] * 8;
                        }
                        if my_tokens + 3 > MAX_TOKENS as i64 {
                            s -= 90;
                        }
                        s
                    }
                    45..=54 => {
                        let (c0, c1) = PAIRS[a - ACTION_TAKE_2_DIFF_START];
                        let mut s = 340i64;
                        for c in [c0, c1] {
                            if target_shortfall[c] > 0 {
                                s += 80;
                            }
                            s += noble_weights[c] * 8;
                        }
                        if my_tokens + 2 > MAX_TOKENS as i64 {
                            s -= 90;
                        }
                        s
                    }
                    55..=59 => {
                        let c = a - ACTION_TAKE_1_START;
                        let mut s = 320i64;
                        if target_shortfall[c] > 0 {
                            s += 80;
                        }
                        s += noble_weights[c] * 8;
                        if my_tokens + 1 > MAX_TOKENS as i64 {
                            s -= 90;
                        }
                        s
                    }
                    _ => 0,
                };
                if val > best_v {
                    best_v = val;
                    best_a = a;
                }
            }
            best_a
        }
    }
}

/// Fast static evaluation of a Splendor state for `player_id` in `[-1.0, 1.0]`
/// (useful for heuristic MCTS baseline and diagnostics).
pub fn heuristic_state_value(state: &SplendorState, player_id: &str) -> f32 {
    if state.is_over {
        let tv = terminal_values(state);
        if let Some(i) = state.player_order.iter().position(|p| p == player_id) {
            return tv[i];
        }
        return 0.0;
    }
    let Some(me) = state.players.get(player_id) else {
        return 0.0;
    };
    let my_eval = eval_player_potential(state, me);
    let best_opp = state
        .player_order
        .iter()
        .filter(|pid| pid.as_str() != player_id)
        .filter_map(|pid| state.players.get(pid).map(|p| eval_player_potential(state, p)))
        .fold(f32::NEG_INFINITY, f32::max);
    let diff = my_eval - best_opp;
    (diff / 10.0).tanh()
}

fn eval_player_potential(state: &SplendorState, p: &PlayerState) -> f32 {
    let bonus_sum: u32 = p.bonuses.iter().sum();
    let token_sum: u32 = p.gems.iter().sum();
    let mut noble_prog = 0.0f32;
    for n in &state.nobles {
        let mut short = 0u32;
        for c in 0..NUM_COLORS {
            short += n.cost[c].saturating_sub(p.bonuses[c]);
        }
        if short <= 4 {
            noble_prog += (5 - short) as f32 * 0.25;
        }
    }
    (p.score as f32) * 1.4
        + (bonus_sum as f32) * 0.65
        + (token_sum as f32) * 0.14
        + (p.gold as f32) * 0.28
        + noble_prog
}

/// 1-ply lookahead tactical heuristic for stronger BC teacher & benchmark opponent.
/// Evaluates every legal action by applying it on a cloned state and scoring the resulting
/// potential advantage (naturally discovering noble races, blocking reserves, and tempo wins).
pub fn strong_heuristic_action_id(state: &SplendorState) -> usize {
    let Some(actor) = state.current_player_id() else {
        return ACTION_PASS;
    };
    let mask = legal_action_mask(state, actor);
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
    if legal.is_empty() {
        return ACTION_PASS;
    }
    if legal.len() == 1 {
        return legal[0];
    }

    let actor_idx = state.current_idx;
    let mut best_a = legal[0];
    let mut best_score = f32::NEG_INFINITY;

    for &a in &legal {
        let mut next = state.clone();
        if apply_action_id(&mut next, a).is_err() {
            continue;
        }
        let s = if next.is_over {
            let tv = terminal_values(&next);
            tv[actor_idx] * 1000.0
        } else {
            let me = &next.players[actor];
            let my_pot = eval_player_potential_v2(&next, me);
            let best_opp = next
                .player_order
                .iter()
                .filter(|pid| pid.as_str() != actor)
                .filter_map(|pid| next.players.get(pid).map(|p| eval_player_potential_v2(&next, p)))
                .fold(0.0f32, f32::max);
            // Penalize triggering excess discard slightly unless necessary
            let discard_pen = if next.phase == TurnPhase::DiscardGems {
                -0.35 * (me.total_tokens().saturating_sub(MAX_TOKENS) as f32)
            } else {
                0.0
            };
            // Slight bonus for non-blind strategic reserve when blocking or taking gold
            let blind_pen = if (ACTION_RESERVE_BLIND_START..ACTION_TAKE_2_SAME_START).contains(&a) {
                -0.45
            } else {
                0.0
            };
            my_pot - 0.45 * best_opp + discard_pen + blind_pen
        };
        if s > best_score {
            best_score = s;
            best_a = a;
        }
    }
    best_a
}

fn eval_player_potential_v2(state: &SplendorState, p: &PlayerState) -> f32 {
    let bonus_sum: u32 = p.bonuses.iter().sum();
    let token_sum: u32 = p.gems.iter().sum();
    let win_f = state.winning_score as f32;

    // Proximity to affordable high-value board/reserved cards
    let mut best_card_threat = 0.0f32;
    let mut second_card_threat = 0.0f32;
    for row in &state.board {
        for c in row {
            let mut dist = 0u32;
            for col in 0..NUM_COLORS {
                let need = c.cost[col].saturating_sub(p.bonuses[col]);
                dist += need.saturating_sub(p.gems[col]);
            }
            let eff_dist = dist.saturating_sub(p.gold);
            let val = ((c.points as f32) * 1.1 + 0.7) / (1.0 + eff_dist as f32 * 0.75);
            if val > best_card_threat {
                second_card_threat = best_card_threat;
                best_card_threat = val;
            } else if val > second_card_threat {
                second_card_threat = val;
            }
        }
    }
    for r in &p.reserved {
        let c = &r.card;
        let mut dist = 0u32;
        for col in 0..NUM_COLORS {
            let need = c.cost[col].saturating_sub(p.bonuses[col]);
            dist += need.saturating_sub(p.gems[col]);
        }
        let eff_dist = dist.saturating_sub(p.gold);
        let val = ((c.points as f32) * 1.25 + 0.75) / (1.0 + eff_dist as f32 * 0.75);
        if val > best_card_threat {
            second_card_threat = best_card_threat;
            best_card_threat = val;
        }
    }

    let mut noble_prog = 0.0f32;
    for n in &state.nobles {
        let mut short = 0u32;
        for c in 0..NUM_COLORS {
            short += n.cost[c].saturating_sub(p.bonuses[c]);
        }
        if short <= 5 {
            noble_prog += ((6 - short) as f32).powi(2) * 0.08;
        }
    }

    // Score gets exponentially more valuable near winning threshold
    let score_weight = if p.score + 4 >= state.winning_score {
        2.6
    } else {
        1.8
    };
    let win_bonus = if p.score >= state.winning_score {
        6.0 + (p.score as f32 - win_f) * 2.0
    } else {
        0.0
    };

    (p.score as f32) * score_weight
        + win_bonus
        + (bonus_sum as f32) * 1.15
        + (token_sum as f32) * 0.22
        + (p.gold as f32) * 0.42
        + best_card_threat * 0.55
        + second_card_threat * 0.2
        + noble_prog
}

// ======================================================================
// Hidden-Information Determinization & Determinized PUCT MCTS
// ======================================================================

/// Resample all hidden information (remaining decks + opponents' blind reserved cards)
/// uniformly while keeping every observable fact from `viewer_id`'s perspective intact.
pub fn determinize_for_player<R: Rng + ?Sized>(
    state: &SplendorState,
    viewer_id: &str,
    rng: &mut R,
) -> SplendorState {
    let mut det = state.clone();
    for tier_idx in 0..3 {
        let tier_u8 = (tier_idx + 1) as u8;
        let mut pool: Vec<Card> = std::mem::take(&mut det.decks[tier_idx]);
        let mut blind_slots: Vec<(String, usize)> = Vec::new();

        for pid in &det.player_order {
            if pid == viewer_id {
                continue;
            }
            if let Some(p) = det.players.get(pid) {
                for (r_idx, r) in p.reserved.iter().enumerate() {
                    if r.blind && r.card.tier == tier_u8 {
                        pool.push(r.card.clone());
                        blind_slots.push((pid.clone(), r_idx));
                    }
                }
            }
        }

        pool.shuffle(rng);
        for (pid, r_idx) in blind_slots {
            if let Some(card) = pool.pop()
                && let Some(p) = det.players.get_mut(&pid)
            {
                p.reserved[r_idx].card = card;
            }
        }
        det.decks[tier_idx] = pool;
    }
    det
}

#[derive(Debug, Clone)]
pub struct MctsConfig {
    pub num_simulations: usize,
    pub num_determinizations: usize,
    pub c_puct: f32,
    /// Softmax temperature applied to neural policy logits when computing MCTS priors (`> 1.0`
    /// softens overconfident PPO policies so top-2/3 alternatives actually get explored).
    pub prior_temp: f32,
    /// Dynamic First-Play Urgency (KataGo/LeelaZero style): unvisited edges default to
    /// `parent_q - fpu_reduction` instead of `0.0`, preventing negative-value states from
    /// letting unvisited moves beat strong defensive moves.
    pub fpu_reduction: f32,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            num_simulations: 64,
            num_determinizations: 2,
            c_puct: 1.5,
            prior_temp: 1.5,
            fpu_reduction: 0.25,
        }
    }
}

/// Leaf evaluation output returned by a neural network during MCTS expansion.
#[derive(Debug, Clone, Copy)]
pub enum LeafValue {
    /// Legacy 1-dim scalar value in `[-1, 1]` from the acting seat's perspective.
    Scalar(f32),
    /// Per-seat 4-dim value vector `[v_self, v_opp1, v_opp2, v_opp3]` in clockwise seat order.
    PerSeat([f32; MAX_PLAYERS]),
}

impl LeafValue {
    #[inline]
    pub fn to_player_vec(self, actor_idx: usize, num_players: usize) -> Vec<f32> {
        match self {
            Self::Scalar(v) => scalar_value_to_player_vec(v, actor_idx, num_players),
            Self::PerSeat(arr) => {
                // Zero-sum center across the active seats `0..num_players` so relative seat
                // advantage is preserved without leaking probability mass to unused empty slots
                // (crucial when evaluating a 4P model in 2P/3P rooms or under asymmetric pools).
                let k = num_players.min(MAX_PLAYERS);
                let mut vals = [0.0f32; MAX_PLAYERS];
                let mut sum = 0.0f32;
                for offset in 0..k {
                    vals[offset] = arr[offset].clamp(-1.0, 1.0);
                    sum += vals[offset];
                }
                let mean = if k > 0 { sum / (k as f32) } else { 0.0 };
                let mut out = vec![0.0f32; num_players];
                for offset in 0..k {
                    out[(actor_idx + offset) % num_players] = (vals[offset] - mean).clamp(-1.0, 1.0);
                }
                out
            }
        }
    }
}

struct MctsNode {
    state: SplendorState,
    actor_idx: usize,
    legal_actions: Vec<usize>,
    priors: Vec<f32>,
    visits: Vec<u32>,
    value_sum: Vec<f32>,
    children: Vec<Option<Box<MctsNode>>>,
    total_visits: u32,
    /// Initial leaf evaluation from `actor_idx`'s perspective (used for dynamic FPU).
    init_q: f32,
}

impl MctsNode {
    fn new(
        state: SplendorState,
        prior_temp: f32,
        eval_fn: &mut impl FnMut(&[f32; OBS_DIM], &[bool; ACTION_DIM]) -> ([f32; ACTION_DIM], LeafValue),
    ) -> (Self, Vec<f32>) {
        let n_players = state.player_order.len();
        let actor_idx = state.current_idx;
        let actor_id = state.player_order[actor_idx].clone();
        let mask = legal_action_mask(&state, &actor_id);
        let obs = encode_observation(&state, &actor_id);
        let (logits, leaf_val) = eval_fn(&obs, &mask);

        let legal_actions: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
        let priors = masked_softmax(&logits, &legal_actions, prior_temp);
        let k = legal_actions.len();

        let values = leaf_val.to_player_vec(actor_idx, n_players);
        let init_q = values.get(actor_idx).copied().unwrap_or(0.0);
        let node = Self {
            state,
            actor_idx,
            legal_actions,
            priors,
            visits: vec![0; k],
            value_sum: vec![0.0; k],
            children: (0..k).map(|_| None).collect(),
            total_visits: 0,
            init_q,
        };
        (node, values)
    }

    fn select_edge(&self, c_puct: f32, fpu_reduction: f32) -> usize {
        let sqrt_total = ((self.total_visits as f32).max(1.0)).sqrt();
        // Dynamic parent Q estimate for First-Play Urgency (prevents FPU=0.0 from preferring
        // unvisited noise edges whenever the current position has negative Q).
        let parent_q = if self.total_visits > 0 {
            let child_sum: f32 = self.value_sum.iter().sum();
            (self.init_q + child_sum) / ((1 + self.total_visits) as f32)
        } else {
            self.init_q
        };
        let fpu = (parent_q - fpu_reduction).clamp(-1.0, 1.0);

        let mut best_i = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..self.legal_actions.len() {
            let n = self.visits[i];
            let q = if n > 0 {
                self.value_sum[i] / (n as f32)
            } else {
                fpu
            };
            let u = c_puct * self.priors[i] * sqrt_total / (1.0 + n as f32);
            let s = q + u;
            if s > best_score {
                best_score = s;
                best_i = i;
            }
        }
        best_i
    }
}

fn masked_softmax(logits: &[f32; ACTION_DIM], legal: &[usize], temp: f32) -> Vec<f32> {
    if legal.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0 / temp.max(0.1);
    let max_l = legal
        .iter()
        .map(|&a| logits[a] * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(legal.len());
    let mut sum = 0.0f32;
    for &a in legal {
        let e = (logits[a] * inv_t - max_l).exp();
        exps.push(e);
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let u = 1.0 / legal.len() as f32;
        return vec![u; legal.len()];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

#[inline]
fn scalar_value_to_player_vec(val: f32, actor_idx: usize, num_players: usize) -> Vec<f32> {
    let clamped = val.clamp(-1.0, 1.0);
    let opp_val = if num_players > 1 {
        -clamped / ((num_players - 1) as f32)
    } else {
        0.0
    };
    let mut out = vec![opp_val; num_players];
    if actor_idx < num_players {
        out[actor_idx] = clamped;
    }
    out
}

/// Run Determinized PUCT MCTS with a scalar leaf evaluator (backward-compatible wrapper).
pub fn run_determinized_mcts<R, F>(
    state: &SplendorState,
    actor_id: &str,
    config: &MctsConfig,
    rng: &mut R,
    mut eval_fn: F,
) -> usize
where
    R: Rng + ?Sized,
    F: FnMut(&[f32; OBS_DIM], &[bool; ACTION_DIM]) -> ([f32; ACTION_DIM], f32),
{
    run_determinized_mcts_vec(state, actor_id, config, rng, |obs, mask| {
        let (logits, v) = eval_fn(obs, mask);
        (logits, LeafValue::Scalar(v))
    })
}

/// Run Determinized PUCT MCTS supporting both legacy scalar values and 4-seat value vectors.
///
/// Correctly handles multi-phase same-player turns (`Main -> DiscardGems` / `ChooseNoble`)
/// and 2-4 player seating by tracking per-seat value vectors during backpropagation.
pub fn run_determinized_mcts_vec<R, F>(
    state: &SplendorState,
    actor_id: &str,
    config: &MctsConfig,
    rng: &mut R,
    mut eval_fn: F,
) -> usize
where
    R: Rng + ?Sized,
    F: FnMut(&[f32; OBS_DIM], &[bool; ACTION_DIM]) -> ([f32; ACTION_DIM], LeafValue),
{
    let mask = legal_action_mask(state, actor_id);
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
    if legal.is_empty() {
        return ACTION_PASS;
    }
    if legal.len() == 1 {
        return legal[0];
    }

    // Pure policy greedy fast-path (0 simulations)
    if config.num_simulations == 0 {
        let obs = encode_observation(state, actor_id);
        let (logits, _) = eval_fn(&obs, &mask);
        return *legal
            .iter()
            .max_by(|&&a, &&b| {
                logits[a]
                    .partial_cmp(&logits[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
    }

    let num_dets = config.num_determinizations.max(1).min(config.num_simulations);
    let base_sims = config.num_simulations / num_dets;
    let rem_sims = config.num_simulations % num_dets;

    let mut total_root_visits = [0u32; ACTION_DIM];
    let mut total_root_value = [0.0f32; ACTION_DIM];

    for det_i in 0..num_dets {
        let sims_this_det = base_sims + usize::from(det_i < rem_sims);
        let det_state = determinize_for_player(state, actor_id, rng);
        let (mut root, _) = MctsNode::new(det_state, config.prior_temp, &mut eval_fn);

        for _ in 0..sims_this_det {
            simulate_once(&mut root, config, &mut eval_fn);
        }

        for (i, &act) in root.legal_actions.iter().enumerate() {
            total_root_visits[act] += root.visits[i];
            total_root_value[act] += root.value_sum[i];
        }
    }

    // Pick legal action with highest total visit count (tie-break by average Q value)
    *legal
        .iter()
        .max_by(|&&a, &&b| {
            total_root_visits[a].cmp(&total_root_visits[b]).then_with(|| {
                let qa = if total_root_visits[a] > 0 {
                    total_root_value[a] / total_root_visits[a] as f32
                } else {
                    f32::NEG_INFINITY
                };
                let qb = if total_root_visits[b] > 0 {
                    total_root_value[b] / total_root_visits[b] as f32
                } else {
                    f32::NEG_INFINITY
                };
                qa.partial_cmp(&qb).unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .unwrap()
}

fn simulate_once<F>(node: &mut MctsNode, config: &MctsConfig, eval_fn: &mut F) -> Vec<f32>
where
    F: FnMut(&[f32; OBS_DIM], &[bool; ACTION_DIM]) -> ([f32; ACTION_DIM], LeafValue),
{
    if node.state.is_over {
        return terminal_values(&node.state);
    }
    if node.legal_actions.is_empty() {
        return vec![0.0; node.state.player_order.len()];
    }

    let edge_i = node.select_edge(config.c_puct, config.fpu_reduction);
    let values = if let Some(child) = node.children[edge_i].as_mut() {
        simulate_once(child, config, eval_fn)
    } else {
        let mut next_state = node.state.clone();
        let act = node.legal_actions[edge_i];
        if apply_action_id(&mut next_state, act).is_err() {
            vec![-1.0; node.state.player_order.len()]
        } else if next_state.is_over {
            terminal_values(&next_state)
        } else {
            let (child, leaf_vals) = MctsNode::new(next_state, config.prior_temp, eval_fn);
            node.children[edge_i] = Some(Box::new(child));
            leaf_vals
        }
    };

    node.total_visits += 1;
    node.visits[edge_i] += 1;
    if node.actor_idx < values.len() {
        node.value_sum[edge_i] += values[node.actor_idx];
    }
    values
}

/// Convenience helper for converting a `SplendorMatch` directly into `SplendorState` reference.
#[inline]
pub fn match_state(m: &SplendorMatch) -> &SplendorState {
    &m.state
}

// ======================================================================
// Unit Tests: Equivariance, Fast-Kernel Parity, Hidden-Info & MCTS
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::GameMatch;
    use rand::SeedableRng;
    use rand::prelude::IndexedRandom;
    use rand::rngs::StdRng;
    use std::collections::BTreeMap;

    fn make_match(seed: u64, n: usize) -> SplendorMatch {
        let players: Vec<String> = (0..n).map(|i| format!("p{i}")).collect();
        SplendorMatch::setup(&players, Some(seed), &BTreeMap::new()).unwrap()
    }

    fn physically_permute_state(state: &SplendorState, perm: &[usize; NUM_COLORS]) -> SplendorState {
        let inv = invert_perm(perm);
        let perm_arr = |arr: &[u32; NUM_COLORS]| -> [u32; NUM_COLORS] {
            let mut out = [0u32; NUM_COLORS];
            for nc in 0..NUM_COLORS {
                out[nc] = arr[inv[nc]];
            }
            out
        };
        let perm_card = |c: &Card| -> Card {
            Card {
                tier: c.tier,
                cost: perm_arr(&c.cost),
                bonus: perm[c.bonus],
                points: c.points,
            }
        };

        let mut s = state.clone();
        s.bank_gems = perm_arr(&state.bank_gems);
        for t in 0..3 {
            s.decks[t] = state.decks[t].iter().map(perm_card).collect();
            s.board[t] = state.board[t].iter().map(perm_card).collect();
        }
        for n in &mut s.nobles {
            n.cost = perm_arr(&n.cost);
        }
        for p in s.players.values_mut() {
            p.gems = perm_arr(&p.gems);
            p.bonuses = perm_arr(&p.bonuses);
            for r in &mut p.reserved {
                r.card = perm_card(&r.card);
            }
            for n in &mut p.nobles {
                n.cost = perm_arr(&n.cost);
            }
        }
        s
    }

    #[test]
    fn test_color_permutation_equivariance_exact() {
        let mut rng = StdRng::seed_from_u64(12345);
        let mut m = make_match(77, 3);
        // Advance 25 steps so players have gems, bonuses, and reserved cards
        for _ in 0..25 {
            if m.state.is_over {
                break;
            }
            let a = heuristic_action_id(&m.state);
            apply_action_id(&mut m.state, a).unwrap();
        }
        let actor = m.state.current_player_id().unwrap().to_string();

        for _ in 0..10 {
            let perm = random_color_perm(&mut rng);
            let enc_virtual = encode_observation_with_perm(&m.state, &actor, &perm);
            let phys = physically_permute_state(&m.state, &perm);
            let enc_phys = encode_observation(&phys, &actor);
            assert_eq!(enc_virtual, enc_phys);

            let mask_virtual = legal_action_mask_with_perm(&m.state, &actor, &perm);
            let mask_phys = legal_action_mask(&phys, &actor);
            assert_eq!(mask_virtual, mask_phys);

            // Permuting individual legal actions matches mask_phys
            let orig_mask = legal_action_mask(&m.state, &actor);
            for a in 0..ACTION_DIM {
                assert_eq!(orig_mask[a], mask_phys[permute_action_id(a, &perm)]);
            }
        }
    }

    #[test]
    fn test_fast_kernel_100_percent_parity_with_json_engine() {
        let mut rng = StdRng::seed_from_u64(999);
        for num_players in [2, 3, 4] {
            let mut m_json = make_match(100 + num_players as u64, num_players);
            let mut m_fast = m_json.clone();

            for _step in 0..250 {
                if m_json.state.is_over {
                    assert!(m_fast.state.is_over);
                    break;
                }
                let actor = m_json.state.current_player_id().unwrap().to_string();
                assert_eq!(m_fast.state.current_player_id(), Some(actor.as_str()));

                // Legal action sets must match 1-to-1
                let json_legals = m_json.legal_actions(&actor);
                let fast_mask = legal_action_mask(&m_fast.state, &actor);
                let mut from_json_mask = [false; ACTION_DIM];
                for la in &json_legals {
                    let id = json_to_action_id(&la.action)
                        .unwrap_or_else(|| panic!("Unmapped legal action: {}", la.action));
                    from_json_mask[id] = true;
                }
                assert_eq!(fast_mask, from_json_mask, "Mask mismatch at phase {:?}", m_json.state.phase);

                // Pick mix of heuristic and random legal actions to cover all phases (incl. discard & blind reserve)
                let legal_ids: Vec<usize> = (0..ACTION_DIM).filter(|&a| fast_mask[a]).collect();
                let chosen = if rng.random_bool(0.55) {
                    heuristic_action_id(&m_fast.state)
                } else {
                    *legal_ids.choose(&mut rng).unwrap()
                };
                assert!(fast_mask[chosen]);

                let payload = action_id_to_json(chosen);
                m_json.apply_action_sync(&actor, &payload).unwrap();
                apply_action_id(&mut m_fast.state, chosen).unwrap();

                assert_eq!(m_json.state.bank_gems, m_fast.state.bank_gems);
                assert_eq!(m_json.state.bank_gold, m_fast.state.bank_gold);
                assert_eq!(m_json.state.board, m_fast.state.board);
                assert_eq!(m_json.state.nobles, m_fast.state.nobles);
                assert_eq!(m_json.state.phase, m_fast.state.phase);
                assert_eq!(m_json.state.round_num, m_fast.state.round_num);
                assert_eq!(m_json.state.current_idx, m_fast.state.current_idx);
                assert_eq!(m_json.state.is_over, m_fast.state.is_over);
                for pid in &m_json.state.player_order {
                    let pj = &m_json.state.players[pid];
                    let pf = &m_fast.state.players[pid];
                    assert_eq!(pj.score, pf.score);
                    assert_eq!(pj.gems, pf.gems);
                    assert_eq!(pj.gold, pf.gold);
                    assert_eq!(pj.bonuses, pf.bonuses);
                    assert_eq!(pj.reserved, pf.reserved);
                }
            }
        }
    }

    #[test]
    fn test_hidden_information_isolation_and_determinization() {
        let mut m = make_match(42, 2);
        let p0 = m.state.player_order[0].clone();
        let p1 = m.state.player_order[1].clone();

        // p0 blind-reserves a Tier-2 card
        apply_action_id(&mut m.state, ACTION_RESERVE_BLIND_START + 1).unwrap();
        assert_eq!(m.state.players[&p0].reserved.len(), 1);
        assert!(m.state.players[&p0].reserved[0].blind);

        // From p1's perspective, mutating p0's blind card must NOT change p1's observation
        let obs_before = encode_observation(&m.state, &p1);
        let mut tampered = m.state.clone();
        tampered.players.get_mut(&p0).unwrap().reserved[0].card.points = 5;
        tampered.players.get_mut(&p0).unwrap().reserved[0].card.cost = [7, 0, 0, 0, 0];
        let obs_after = encode_observation(&tampered, &p1);
        assert_eq!(obs_before, obs_after);

        // Determinization preserves p1's observation identically
        let mut rng = StdRng::seed_from_u64(7);
        let det = determinize_for_player(&m.state, &p1, &mut rng);
        assert_eq!(obs_before, encode_observation(&det, &p1));
    }

    #[test]
    fn test_determinized_mcts_respects_hard_token_cap() {
        let mut m = make_match(2026, 2);
        let actor = m.state.current_player_id().unwrap().to_string();
        // At 9/10 tokens, take-3 and take-2 are masked out while take-1 / buy / reserve remain legal
        m.state.players.get_mut(&actor).unwrap().gems = [2, 2, 2, 2, 1];

        let mut rng = StdRng::seed_from_u64(11);
        let cfg = MctsConfig {
            num_simulations: 24,
            num_determinizations: 2,
            ..MctsConfig::default()
        };
        let mask = legal_action_mask(&m.state, &actor);
        assert!((ACTION_TAKE_2_SAME_START..ACTION_TAKE_1_START).all(|a| !mask[a]));
        assert!((ACTION_TAKE_1_START..ACTION_PASS).any(|a| mask[a]));
        let chosen = run_determinized_mcts(&m.state, &actor, &cfg, &mut rng, |_obs, _mask| {
            ([0.0f32; ACTION_DIM], 0.0)
        });
        assert!(mask[chosen]);
        apply_action_id(&mut m.state, chosen).unwrap();
        assert!(m.state.players[&actor].total_tokens() <= MAX_TOKENS);
        assert_eq!(m.state.phase, TurnPhase::Main);
    }

    #[test]
    fn test_multiplayer_zero_mean_payoffs_and_per_seat_mcts() {
        let mut m = make_match(99, 4);
        let p0 = m.state.player_order[0].clone();
        let p1 = m.state.player_order[1].clone();
        let p2 = m.state.player_order[2].clone();
        let p3 = m.state.player_order[3].clone();

        // Distinct final scores: p0=16, p1=14, p2=11, p3=7
        m.state.players.get_mut(&p0).unwrap().score = 16;
        m.state.players.get_mut(&p1).unwrap().score = 14;
        m.state.players.get_mut(&p2).unwrap().score = 11;
        m.state.players.get_mut(&p3).unwrap().score = 7;

        let pure = terminal_values(&m.state);
        assert!((pure[0] - 1.0).abs() < 1e-5);
        assert!((pure[1] + 1.0 / 3.0).abs() < 1e-5);
        assert!(pure.iter().sum::<f32>().abs() < 1e-5);

        let ranked = ranked_terminal_values(&m.state, 1.0);
        assert!(ranked[0] > ranked[1] && ranked[1] > ranked[2] && ranked[2] > ranked[3]);
        assert!(ranked.iter().sum::<f32>().abs() < 1e-5);

        // Relative rotation for seat 1 -> [p1, p2, p3, p0]
        let rel1 = relative_seat_values(&pure, 1);
        assert!((rel1[3] - 1.0).abs() < 1e-5);
        assert!((rel1[0] + 1.0 / 3.0).abs() < 1e-5);

        // 4-seat PerSeat LeafValue MCTS produces a valid legal move
        let fresh = make_match(123, 4);
        let actor = fresh.state.current_player_id().unwrap().to_string();
        let mask = legal_action_mask(&fresh.state, &actor);
        let mut rng = StdRng::seed_from_u64(5);
        let cfg = MctsConfig {
            num_simulations: 20,
            num_determinizations: 2,
            ..MctsConfig::default()
        };
        let chosen = run_determinized_mcts_vec(&fresh.state, &actor, &cfg, &mut rng, |_, _| {
            ([0.0f32; ACTION_DIM], LeafValue::PerSeat([0.4, -0.1, -0.15, -0.15]))
        });
        assert!(mask[chosen]);
    }
}
