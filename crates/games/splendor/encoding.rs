//! Splendor neural/AI representation (Single Source of Truth for training & serving):
//! - 72-action discrete space & 5! color-permutation bijection
//! - 541-dim canonical viewer-isolated observation encoder
//! - Zero-mean terminal payoffs & hidden-information determinization
//! - `NeuralState` implementation for generic online MCTS

use rand::seq::SliceRandom;
use rand::{Rng, RngCore};
use serde_json::{Value, json};

use boardgame_engine::{MAX_SEATS, NeuralState, RuleError};
use crate::models::{
    COLOR_CODES, Card, DEFAULT_WINNING_SCORE, INITIAL_BANK_GOLD, InlineVec, MAX_BANK_GEMS,
    MAX_BOARD_SLOTS, MAX_CARD_COST, MAX_CARD_POINTS, MAX_NOBLE_COST, MAX_NOBLE_POINTS,
    MAX_NOBLES_BOARD, MAX_OPPONENTS, MAX_PLAYERS_CAP, MAX_RESERVED, MAX_TOKENS,
    MIN_BANK_FOR_TAKE_TWO, NUM_BOARD_CARDS, NUM_COLORS, NUM_TIERS, PlayerState, SplendorMove,
    SplendorState, TIER_DECK_COUNTS, TurnPhase, can_afford, parse_gem_color,
};

// Observation feature normalization scales (derived from catalog/rule constants above)
const CARD_POINTS_NORM: f32 = MAX_CARD_POINTS as f32;
const CARD_COST_NORM: f32 = MAX_CARD_COST as f32;
const BANK_GEMS_NORM: f32 = MAX_BANK_GEMS as f32;
const BANK_GOLD_NORM: f32 = INITIAL_BANK_GOLD as f32;
const NOBLE_POINTS_NORM: f32 = MAX_NOBLE_POINTS as f32;
const NOBLE_COST_NORM: f32 = MAX_NOBLE_COST as f32;
const NOBLE_SHORTFALL_NORM: f32 = (3 * MAX_NOBLE_COST as u32) as f32;
const SCORE_SCALE_NORM: f32 = DEFAULT_WINNING_SCORE as f32;
const TIER_NORM: f32 = NUM_TIERS as f32;
const ROUND_NORM: f32 = 40.0;
const PURCHASED_COUNT_NORM: f32 = 20.0;
const PLAYER_NOBLES_NORM: f32 = 3.0;
const EXCESS_TOKENS_NORM: f32 = 3.0;

// ======================================================================
// Observation & Action Layout Constants (Single Source of Truth)
// ======================================================================

// Per-entity observation feature widths
pub const OBS_GLOBAL_DIM: usize = 22;
pub const OBS_CARD_DIM: usize = 18;          // present(1) + pts(1) + bonus(5) + cost(5) + shortfall(5) + afford(1)
pub const OBS_NOBLE_DIM: usize = 8;          // present(1) + pts(1) + cost(5) + progress/eligible(1)
pub const OBS_SELF_SUMMARY_DIM: usize = 20;
pub const OBS_OPP_SUMMARY_DIM: usize = 18;
pub const OBS_OPP_RESERVED_DIM: usize = 15;
const OBS_OPP_STRIDE: usize = OBS_OPP_SUMMARY_DIM + MAX_RESERVED * OBS_OPP_RESERVED_DIM; // 63

// Internal sequential section boundaries (verified by debug_assert_eq! in encoder)
const OBS_GLOBAL_END: usize = OBS_GLOBAL_DIM;                                            // 22
const OBS_BOARD_END: usize = OBS_GLOBAL_END + NUM_BOARD_CARDS * OBS_CARD_DIM;            // 238
const OBS_NOBLES_END: usize = OBS_BOARD_END + MAX_NOBLES_BOARD * OBS_NOBLE_DIM;          // 278
const OBS_SELF_SUMMARY_END: usize = OBS_NOBLES_END + OBS_SELF_SUMMARY_DIM;               // 298
const OBS_SELF_RESERVED_END: usize = OBS_SELF_SUMMARY_END + MAX_RESERVED * OBS_CARD_DIM; // 352
const OBS_SELF_GEMS_START: usize = OBS_NOBLES_END + 2;                                   // 280..285
const OBS_SELF_BONUSES_START: usize = OBS_SELF_GEMS_START + NUM_COLORS + 2;              // 287..292

pub const OBS_COLOR_FEATURE_STARTS: [usize; 4] = [
    0,
    NUM_COLORS,
    OBS_SELF_GEMS_START,
    OBS_SELF_BONUSES_START,
];

/// Canonical observation dimension (2-4 players, viewer-isolated):
/// Global/Bank (22) + Board 3x4x18 (216) + Nobles 5x8 (40) + Self (74) + Opponents 3x63 (189) = 541.
pub const OBS_DIM: usize = OBS_SELF_RESERVED_END + MAX_OPPONENTS * OBS_OPP_STRIDE;

// Action space offsets (derived sequentially)
pub const NUM_COLOR_TRIPLES: usize = 10; // C(5, 3)
pub const NUM_COLOR_PAIRS: usize = 10;   // C(5, 2)

pub const ACTION_BUY_BOARD_START: usize = 0;                                              // 0..12
pub const ACTION_BUY_RESERVED_START: usize = ACTION_BUY_BOARD_START + NUM_BOARD_CARDS;    // 12..15
pub const ACTION_RESERVE_BOARD_START: usize = ACTION_BUY_RESERVED_START + MAX_RESERVED;   // 15..27
pub const ACTION_RESERVE_BLIND_START: usize = ACTION_RESERVE_BOARD_START + NUM_BOARD_CARDS; // 27..30
pub const ACTION_TAKE_2_SAME_START: usize = ACTION_RESERVE_BLIND_START + NUM_TIERS;       // 30..35
pub const ACTION_TAKE_3_DIFF_START: usize = ACTION_TAKE_2_SAME_START + NUM_COLORS;        // 35..45
pub const ACTION_TAKE_2_DIFF_START: usize = ACTION_TAKE_3_DIFF_START + NUM_COLOR_TRIPLES; // 45..55
pub const ACTION_TAKE_1_START: usize = ACTION_TAKE_2_DIFF_START + NUM_COLOR_PAIRS;        // 55..60
pub const ACTION_PASS: usize = ACTION_TAKE_1_START + NUM_COLORS;                          // 60
pub const ACTION_DISCARD_COLOR_START: usize = ACTION_PASS + 1;                            // 61..66
pub const ACTION_DISCARD_GOLD: usize = ACTION_DISCARD_COLOR_START + NUM_COLORS;           // 66
pub const ACTION_CHOOSE_NOBLE_START: usize = ACTION_DISCARD_GOLD + 1;                     // 67..72
/// Fixed 72-action discrete space across all phases.
pub const ACTION_DIM: usize = ACTION_CHOOSE_NOBLE_START + MAX_NOBLES_BOARD;               // 72

pub const MAX_PLAYERS: usize = MAX_SEATS;
pub const VALUE_DIM: usize = MAX_SEATS;
pub const AUX_DIM: usize = 2; // [final_score_margin_norm, remaining_turns_norm]

pub const IDENTITY_PERM: [usize; NUM_COLORS] = [0, 1, 2, 3, 4];

pub const TRIPLES: [(usize, usize, usize); NUM_COLOR_TRIPLES] = [
    (0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4),
    (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4),
];

pub const PAIRS: [(usize, usize); NUM_COLOR_PAIRS] = [
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
    (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
];

/// Minimal cross-boundary Splendor schema exported to Python (`boardgame_engine_py.SPLENDOR_SPEC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplendorSpec {
    // 1. Model I/O dimensions
    pub obs_dim: usize,
    pub action_dim: usize,
    pub value_dim: usize,
    pub aux_dim: usize,
    // 2. Board & entity cardinalities
    pub num_colors: usize,
    pub num_tiers: usize,
    pub board_slots_per_tier: usize,
    pub max_reserved: usize,
    pub max_nobles_board: usize,
    pub max_players: usize,
    // 3. Observation segment feature widths & color-feature gather indices
    pub global_dim: usize,
    pub card_dim: usize,
    pub noble_dim: usize,
    pub self_summary_dim: usize,
    pub opp_summary_dim: usize,
    pub opp_reserved_dim: usize,
    pub color_feature_starts: [usize; 4],
    // 4. Color-combination action tables
    pub triples: [(usize, usize, usize); NUM_COLOR_TRIPLES],
    pub pairs: [(usize, usize); NUM_COLOR_PAIRS],
}

pub const SPLENDOR_SPEC: SplendorSpec = SplendorSpec {
    obs_dim: OBS_DIM,
    action_dim: ACTION_DIM,
    value_dim: VALUE_DIM,
    aux_dim: AUX_DIM,
    num_colors: NUM_COLORS,
    num_tiers: NUM_TIERS,
    board_slots_per_tier: MAX_BOARD_SLOTS,
    max_reserved: MAX_RESERVED,
    max_nobles_board: MAX_NOBLES_BOARD,
    max_players: MAX_PLAYERS,
    global_dim: OBS_GLOBAL_DIM,
    card_dim: OBS_CARD_DIM,
    noble_dim: OBS_NOBLE_DIM,
    self_summary_dim: OBS_SELF_SUMMARY_DIM,
    opp_summary_dim: OBS_OPP_SUMMARY_DIM,
    opp_reserved_dim: OBS_OPP_RESERVED_DIM,
    color_feature_starts: OBS_COLOR_FEATURE_STARTS,
    triples: TRIPLES,
    pairs: PAIRS,
};

// ======================================================================
// 5! Color-Permutation Symmetry & Action ID Conversion
// ======================================================================

#[inline]
pub fn triple_to_offset(mut a: usize, mut b: usize, mut c: usize) -> usize {
    if a > b { std::mem::swap(&mut a, &mut b); }
    if b > c { std::mem::swap(&mut b, &mut c); }
    if a > b { std::mem::swap(&mut a, &mut b); }
    TRIPLES
        .iter()
        .position(|&t| t == (a, b, c))
        .expect("invalid color triple")
}

#[inline]
pub fn pair_to_offset(mut a: usize, mut b: usize) -> usize {
    if a > b { std::mem::swap(&mut a, &mut b); }
    PAIRS
        .iter()
        .position(|&p| p == (a, b))
        .expect("invalid color pair")
}

pub fn random_color_perm<R: Rng + ?Sized>(rng: &mut R) -> [usize; NUM_COLORS] {
    let mut perm = IDENTITY_PERM;
    perm.shuffle(rng);
    perm
}

#[inline]
pub fn invert_perm(perm: &[usize; NUM_COLORS]) -> [usize; NUM_COLORS] {
    let mut inv = [0usize; NUM_COLORS];
    for (old_c, &new_c) in perm.iter().enumerate() {
        inv[new_c] = old_c;
    }
    inv
}

#[inline]
pub fn permute_action_id(action_id: usize, perm: &[usize; NUM_COLORS]) -> usize {
    match action_id {
        30..=34 => ACTION_TAKE_2_SAME_START + perm[action_id - ACTION_TAKE_2_SAME_START],
        35..=44 => {
            let (a, b, c) = TRIPLES[action_id - ACTION_TAKE_3_DIFF_START];
            ACTION_TAKE_3_DIFF_START + triple_to_offset(perm[a], perm[b], perm[c])
        }
        45..=54 => {
            let (a, b) = PAIRS[action_id - ACTION_TAKE_2_DIFF_START];
            ACTION_TAKE_2_DIFF_START + pair_to_offset(perm[a], perm[b])
        }
        55..=59 => ACTION_TAKE_1_START + perm[action_id - ACTION_TAKE_1_START],
        61..=65 => ACTION_DISCARD_COLOR_START + perm[action_id - ACTION_DISCARD_COLOR_START],
        _ => action_id,
    }
}

pub fn action_id_to_move(action_id: usize) -> Result<SplendorMove, RuleError> {
    let mv = match action_id {
        0..=11 => SplendorMove::BuyBoard { tier: action_id / 4, slot: action_id % 4 },
        12..=14 => SplendorMove::BuyReserved { index: action_id - ACTION_BUY_RESERVED_START },
        15..=26 => {
            let rel = action_id - ACTION_RESERVE_BOARD_START;
            SplendorMove::ReserveBoard { tier: rel / 4, slot: rel % 4 }
        }
        27..=29 => SplendorMove::ReserveBlind { tier: action_id - ACTION_RESERVE_BLIND_START },
        30..=34 => {
            let mut delta = [0u32; NUM_COLORS];
            delta[action_id - ACTION_TAKE_2_SAME_START] = 2;
            SplendorMove::TakeGems(delta)
        }
        35..=44 => {
            let (a, b, c) = TRIPLES[action_id - ACTION_TAKE_3_DIFF_START];
            let mut delta = [0u32; NUM_COLORS];
            delta[a] = 1;
            delta[b] = 1;
            delta[c] = 1;
            SplendorMove::TakeGems(delta)
        }
        45..=54 => {
            let (a, b) = PAIRS[action_id - ACTION_TAKE_2_DIFF_START];
            let mut delta = [0u32; NUM_COLORS];
            delta[a] = 1;
            delta[b] = 1;
            SplendorMove::TakeGems(delta)
        }
        55..=59 => {
            let mut delta = [0u32; NUM_COLORS];
            delta[action_id - ACTION_TAKE_1_START] = 1;
            SplendorMove::TakeGems(delta)
        }
        60 => SplendorMove::Pass,
        61..=65 => {
            let mut gems = [0u32; NUM_COLORS];
            gems[action_id - ACTION_DISCARD_COLOR_START] = 1;
            SplendorMove::Discard { gems, gold: 0 }
        }
        66 => SplendorMove::Discard { gems: [0; NUM_COLORS], gold: 1 },
        67..=71 => SplendorMove::ChooseNoble { index: action_id - ACTION_CHOOSE_NOBLE_START },
        _ => return Err(RuleError::new("Action ID out of range")),
    };
    Ok(mv)
}

/// Apply a discrete action ID directly onto `SplendorState` (zero JSON, zero String allocs).
#[inline]
pub fn apply_action_id(state: &mut SplendorState, action_id: usize) -> Result<(), RuleError> {
    let mv = action_id_to_move(action_id)?;
    state.apply_move(&mv).map(|_| ())
}

#[inline]
pub fn legal_action_mask(state: &SplendorState, seat_idx: usize) -> [bool; ACTION_DIM] {
    state.legal_mask_with_perm(seat_idx, &IDENTITY_PERM)
}

#[inline]
pub fn legal_action_mask_with_perm(
    state: &SplendorState,
    seat_idx: usize,
    perm: &[usize; NUM_COLORS],
) -> [bool; ACTION_DIM] {
    state.legal_mask_with_perm(seat_idx, perm)
}

/// Convert fixed action ID `0..72` into the JSON payload accepted by `SplendorMatch::apply_action`.
pub fn action_id_to_json(action_id: usize) -> Value {
    let code = |c: usize| COLOR_CODES[c].to_lowercase();
    match action_id {
        0..=11 => json!({"type": "buy_board", "tier": action_id / 4 + 1, "slot": action_id % 4 + 1}),
        12..=14 => json!({"type": "buy_reserved", "index": action_id - ACTION_BUY_RESERVED_START + 1}),
        15..=26 => {
            let rel = action_id - ACTION_RESERVE_BOARD_START;
            json!({"type": "reserve", "tier": rel / 4 + 1, "slot": rel % 4 + 1})
        }
        27..=29 => json!({"type": "reserve", "tier": action_id - ACTION_RESERVE_BLIND_START + 1, "slot": null}),
        30..=34 => {
            let c = code(action_id - ACTION_TAKE_2_SAME_START);
            json!({"type": "take_gems", "colors": [c, c]})
        }
        35..=44 => {
            let (a, b, c) = TRIPLES[action_id - ACTION_TAKE_3_DIFF_START];
            json!({"type": "take_gems", "colors": [code(a), code(b), code(c)]})
        }
        45..=54 => {
            let (a, b) = PAIRS[action_id - ACTION_TAKE_2_DIFF_START];
            json!({"type": "take_gems", "colors": [code(a), code(b)]})
        }
        55..=59 => json!({"type": "take_gems", "colors": [code(action_id - ACTION_TAKE_1_START)]}),
        60 => json!({"type": "pass"}),
        61..=65 => json!({"type": "discard_gems", "colors": [code(action_id - ACTION_DISCARD_COLOR_START)]}),
        66 => json!({"type": "discard_gems", "colors": ["y"]}),
        67..=71 => json!({"type": "choose_noble", "index": action_id - ACTION_CHOOSE_NOBLE_START + 1}),
        _ => json!({"type": "pass"}),
    }
}

pub fn json_to_action_id(action: &Value) -> Option<usize> {
    match action.get("type")?.as_str()? {
        "buy_board" => {
            let (t, s) = (action.get("tier")?.as_u64()? as usize, action.get("slot")?.as_u64()? as usize);
            ((1..=3).contains(&t) && (1..=4).contains(&s))
                .then(|| ACTION_BUY_BOARD_START + (t - 1) * 4 + (s - 1))
        }
        "buy_reserved" => {
            let idx = action.get("index").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            (1..=MAX_RESERVED).contains(&idx).then(|| ACTION_BUY_RESERVED_START + idx - 1)
        }
        "reserve" => {
            let t = action.get("tier")?.as_u64()? as usize;
            if !(1..=3).contains(&t) { return None; }
            match action.get("slot") {
                None | Some(Value::Null) => Some(ACTION_RESERVE_BLIND_START + t - 1),
                Some(v) => {
                    let s = v.as_u64()? as usize;
                    (1..=4).contains(&s).then(|| ACTION_RESERVE_BOARD_START + (t - 1) * 4 + (s - 1))
                }
            }
        }
        "take_gems" => {
            let cols: Option<Vec<usize>> = action
                .get("colors")?
                .as_array()?
                .iter()
                .map(|v| parse_gem_color(v.as_str()?, false).ok())
                .collect();
            let cols = cols?;
            match cols.as_slice() {
                [c] => Some(ACTION_TAKE_1_START + c),
                [a, b] if a == b => Some(ACTION_TAKE_2_SAME_START + a),
                [a, b] => Some(ACTION_TAKE_2_DIFF_START + pair_to_offset(*a, *b)),
                [a, b, c] => Some(ACTION_TAKE_3_DIFF_START + triple_to_offset(*a, *b, *c)),
                _ => None,
            }
        }
        "pass" => Some(ACTION_PASS),
        "discard_gems" => {
            let arr = action.get("colors")?.as_array()?;
            if arr.len() != 1 { return None; }
            let c = parse_gem_color(arr[0].as_str()?, true).ok()?;
            Some(if c == NUM_COLORS { ACTION_DISCARD_GOLD } else { ACTION_DISCARD_COLOR_START + c })
        }
        "choose_noble" => {
            let idx = action.get("index")?.as_u64()? as usize;
            (1..=5).contains(&idx).then(|| ACTION_CHOOSE_NOBLE_START + idx - 1)
        }
        _ => None,
    }
}

// ======================================================================
// Canonical 541-Dim Observation Encoder (Viewer-Isolated)
// ======================================================================

struct ObsWriter<'a> {
    buf: &'a mut [f32],
    idx: usize,
}

impl<'a> ObsWriter<'a> {
    fn new(buf: &'a mut [f32]) -> Self {
        debug_assert!(buf.len() >= OBS_DIM);
        buf[..OBS_DIM].fill(0.0);
        Self { buf, idx: 0 }
    }
    #[inline]
    fn push(&mut self, v: f32) {
        self.buf[self.idx] = v;
        self.idx += 1;
    }
    #[inline]
    fn push_bool(&mut self, b: bool) {
        self.push(if b { 1.0 } else { 0.0 });
    }
    #[inline]
    fn push_one_hot(&mut self, hot: usize, len: usize) {
        self.buf[self.idx + hot] = 1.0;
        self.idx += len;
    }
    #[inline]
    fn skip(&mut self, n: usize) {
        self.idx += n;
    }
    #[inline]
    fn push_card(
        &mut self,
        card: &Card,
        viewer: &PlayerState,
        perm: &[usize; NUM_COLORS],
        inv: &[usize; NUM_COLORS],
    ) -> bool {
        self.push(1.0);
        self.push(card.points as f32 / CARD_POINTS_NORM);
        self.push_one_hot(perm[card.bonus as usize], NUM_COLORS);
        for &old_c in inv {
            self.push(card.cost[old_c] as f32 / CARD_COST_NORM);
        }
        let mut total_sf = 0u32;
        for &old_c in inv {
            let sf = card.cost[old_c]
                .saturating_sub(viewer.bonuses[old_c])
                .saturating_sub(viewer.gems[old_c]) as u32;
            self.push(sf as f32 / CARD_COST_NORM);
            total_sf += sf;
        }
        let affordable = total_sf <= viewer.gold as u32;
        self.push_bool(affordable);
        affordable
    }
}

#[inline]
pub fn encode_observation(state: &SplendorState, seat_idx: usize) -> [f32; OBS_DIM] {
    encode_observation_by_idx(state, seat_idx, &IDENTITY_PERM)
}

/// Encode state from `seat_idx`'s perspective under color bijection `perm` (`old -> new`).
/// Opponents' blind reserved cards expose only `tier`, never cost, bonus, or points.
#[inline]
pub fn encode_observation_by_idx(
    state: &SplendorState,
    my_idx: usize,
    perm: &[usize; NUM_COLORS],
) -> [f32; OBS_DIM] {
    let mut buf = [0.0f32; OBS_DIM];
    encode_observation_by_idx_into(state, my_idx, perm, &mut buf);
    buf
}

/// Zero-allocation encoder writing directly into a caller-supplied `OBS_DIM`-float buffer.
pub fn encode_observation_by_idx_into(
    state: &SplendorState,
    my_idx: usize,
    perm: &[usize; NUM_COLORS],
    out: &mut [f32],
) {
    let inv = invert_perm(perm);
    let mut w = ObsWriter::new(out);
    if my_idx >= state.players.len() {
        return;
    }
    let me = &state.players[my_idx];
    let n_players = state.players.len().max(2);
    let win_f = state.winning_score.max(1) as f32;

    // 1. Global & Bank (22 floats)
    for &c in &inv { w.push(state.bank_gems[c] as f32 / BANK_GEMS_NORM); }
    for &c in &inv { w.push_bool(state.bank_gems[c] >= MIN_BANK_FOR_TAKE_TWO); }
    w.push(state.bank_gold as f32 / BANK_GOLD_NORM);
    for t in 0..NUM_TIERS {
        w.push(state.decks[t].len() as f32 / TIER_DECK_COUNTS[t] as f32);
    }
    w.push((state.round_num as f32 / ROUND_NORM).min(1.5));
    w.push_bool(state.final_round);
    let phase_hot = match state.phase {
        TurnPhase::Main => 0,
        TurnPhase::DiscardGems => 1,
        TurnPhase::ChooseNoble => 2,
    };
    w.push_one_hot(phase_hot, 3);
    w.push((n_players.saturating_sub(2) as f32) / (MAX_PLAYERS_CAP - 2) as f32);
    w.push(state.winning_score as f32 / SCORE_SCALE_NORM);
    let excess = if state.phase == TurnPhase::DiscardGems {
        me.total_tokens().saturating_sub(MAX_TOKENS) as f32 / EXCESS_TOKENS_NORM
    } else {
        0.0
    };
    w.push(excess);
    debug_assert_eq!(w.idx, OBS_GLOBAL_END);

    // 2. Board Cards: NUM_TIERS x MAX_BOARD_SLOTS x OBS_CARD_DIM = 216 floats
    let mut can_buy_board = false;
    for row in &state.board {
        for slot in 0..MAX_BOARD_SLOTS {
            if let Some(card) = row.get(slot) {
                can_buy_board |= w.push_card(card, me, perm, &inv);
            } else {
                w.skip(OBS_CARD_DIM);
            }
        }
    }
    debug_assert_eq!(w.idx, OBS_BOARD_END);

    // 3. Nobles: MAX_NOBLES_BOARD x OBS_NOBLE_DIM = 40 floats
    for slot in 0..MAX_NOBLES_BOARD {
        if let Some(noble) = state.nobles.get(slot) {
            w.push(1.0);
            w.push(noble.points as f32 / NOBLE_POINTS_NORM);
            let mut sf_sum = 0u32;
            for &c in &inv {
                w.push(noble.cost[c] as f32 / NOBLE_COST_NORM);
                sf_sum += noble.cost[c].saturating_sub(me.bonuses[c]) as u32;
            }
            if state.phase == TurnPhase::ChooseNoble {
                w.push_bool(state.eligible_nobles.contains(&(slot as u8)));
            } else {
                w.push(1.0 - (sf_sum as f32 / NOBLE_SHORTFALL_NORM).min(1.0));
            }
        } else {
            w.skip(OBS_NOBLE_DIM);
        }
    }
    debug_assert_eq!(w.idx, OBS_NOBLES_END);

    // 4. Self Summary + Reserved: OBS_SELF_SUMMARY_DIM + MAX_RESERVED * OBS_CARD_DIM = 74 floats
    let best_opp_score = state
        .players
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != my_idx)
        .map(|(_, p)| p.score)
        .max()
        .unwrap_or(0);
    let can_buy_res = me.reserved.iter().any(|r| can_afford(me, &r.card));

    w.push(me.score as f32 / win_f);
    w.push((me.purchased_count as f32 / PURCHASED_COUNT_NORM).min(1.5));
    debug_assert_eq!(w.idx, OBS_SELF_GEMS_START);
    for &c in &inv { w.push(me.gems[c] as f32 / BANK_GEMS_NORM); }
    w.push(me.gold as f32 / BANK_GOLD_NORM);
    w.push(me.total_tokens() as f32 / MAX_TOKENS as f32);
    debug_assert_eq!(w.idx, OBS_SELF_BONUSES_START);
    for &c in &inv { w.push((me.bonuses[c] as f32 / CARD_COST_NORM).min(1.5)); }
    w.push(me.reserved.len() as f32 / MAX_RESERVED as f32);
    w.push(me.nobles_count as f32 / PLAYER_NOBLES_NORM);
    w.push(((me.score as f32 - best_opp_score as f32) / SCORE_SCALE_NORM).clamp(-1.0, 1.0));
    w.push((state.winning_score.saturating_sub(me.score as u32) as f32 / SCORE_SCALE_NORM).min(1.0));
    w.push_bool(can_buy_board);
    w.push_bool(can_buy_res);
    debug_assert_eq!(w.idx, OBS_SELF_SUMMARY_END);

    for slot in 0..MAX_RESERVED {
        if let Some(res) = me.reserved.get(slot) {
            w.push_card(&res.card, me, perm, &inv);
        } else {
            w.skip(OBS_CARD_DIM);
        }
    }
    debug_assert_eq!(w.idx, OBS_SELF_RESERVED_END);

    // 5. Opponents in clockwise order: MAX_OPPONENTS x OBS_OPP_STRIDE = 189 floats
    for offset in 1..MAX_PLAYERS_CAP {
        if offset < n_players {
            let opp = &state.players[(my_idx + offset) % n_players];
            w.push(1.0);
            w.push(opp.score as f32 / win_f);
            w.push((opp.purchased_count as f32 / PURCHASED_COUNT_NORM).min(1.5));
            for &c in &inv { w.push(opp.gems[c] as f32 / BANK_GEMS_NORM); }
            w.push(opp.gold as f32 / BANK_GOLD_NORM);
            w.push(opp.total_tokens() as f32 / MAX_TOKENS as f32);
            for &c in &inv { w.push((opp.bonuses[c] as f32 / CARD_COST_NORM).min(1.5)); }
            w.push(opp.reserved.len() as f32 / MAX_RESERVED as f32);
            w.push(opp.nobles_count as f32 / PLAYER_NOBLES_NORM);
            w.push_bool(opp.score as u32 + MAX_NOBLE_POINTS as u32 >= state.winning_score);

            for slot in 0..MAX_RESERVED {
                if let Some(res) = opp.reserved.get(slot) {
                    let visible = !res.blind || state.is_over;
                    w.push(1.0);
                    w.push_bool(visible);
                    w.push(res.card.tier as f32 / TIER_NORM);
                    if visible {
                        w.push(res.card.points as f32 / CARD_POINTS_NORM);
                        w.push_one_hot(perm[res.card.bonus as usize], NUM_COLORS);
                        for &c in &inv { w.push(res.card.cost[c] as f32 / CARD_COST_NORM); }
                        w.push_bool(can_afford(opp, &res.card));
                    } else {
                        w.skip(OBS_OPP_RESERVED_DIM - 3);
                    }
                } else {
                    w.skip(OBS_OPP_RESERVED_DIM);
                }
            }
        } else {
            w.skip(OBS_OPP_STRIDE);
        }
    }
    debug_assert_eq!(w.idx, OBS_DIM);
}

// ======================================================================
// Zero-Mean Multi-Player Terminal Payoffs & Determinization
// ======================================================================

/// Exact zero-sum terminal payoff in `[-1.0, 1.0]` per seat (`2P: +1/-1`, `4P: +1/-⅓/-⅓/-⅓`).
pub fn terminal_values(state: &SplendorState) -> Vec<f32> {
    let n = state.players.len();
    if n == 0 {
        return Vec::new();
    }
    let best = state
        .players
        .iter()
        .map(|p| (p.score, std::cmp::Reverse(p.purchased_count)))
        .max()
        .unwrap();
    let mut is_winner = [false; MAX_PLAYERS];
    let mut k = 0usize;
    for (i, p) in state.players.iter().enumerate() {
        if (p.score, std::cmp::Reverse(p.purchased_count)) == best {
            is_winner[i] = true;
            k += 1;
        }
    }
    if k == 0 || k == n {
        return vec![0.0; n];
    }
    let denom = (n - 1) as f32;
    let win_v = if k == 1 { 1.0 } else { ((n - k) as f32) / ((k as f32) * denom) };
    let loss_v = -1.0 / denom;
    (0..n).map(|i| if is_winner[i] { win_v } else { loss_v }).collect()
}

/// Uniformly resample hidden decks + opponents' blind reserved cards while keeping
/// every fact observable to `viewer_idx` intact (zero heap allocations).
pub fn determinize_by_idx<R: Rng + ?Sized>(
    state: &SplendorState,
    viewer_idx: usize,
    rng: &mut R,
) -> SplendorState {
    let mut det = *state;
    for tier_idx in 0..NUM_TIERS {
        let tier_u8 = (tier_idx + 1) as u8;
        let mut pool = det.decks[tier_idx];
        let mut blind_slots: InlineVec<(u8, u8), 12> = InlineVec::new();

        for (pidx, p) in det.players.iter().enumerate() {
            if pidx == viewer_idx {
                continue;
            }
            for (r_idx, r) in p.reserved.iter().enumerate() {
                if r.blind && r.card.tier == tier_u8 {
                    pool.push(r.card);
                    blind_slots.push((pidx as u8, r_idx as u8));
                }
            }
        }

        pool.as_mut_slice().shuffle(rng);
        for &(pidx, r_idx) in &blind_slots {
            if let Some(card) = pool.pop() {
                det.players[pidx as usize].reserved[r_idx as usize].card = card;
            }
        }
        det.decks[tier_idx] = pool;
    }
    det
}

impl NeuralState for SplendorState {
    fn game_name(&self) -> &'static str { "Splendor" }
    fn obs_dim(&self) -> usize { OBS_DIM }
    fn action_dim(&self) -> usize { ACTION_DIM }
    fn num_players(&self) -> usize { self.players.len() }
    fn current_player_idx(&self) -> usize { self.current_idx }
    fn is_over(&self) -> bool { self.is_over }
    fn encode_obs(&self) -> Vec<f32> {
        encode_observation_by_idx(self, self.current_idx, &IDENTITY_PERM).to_vec()
    }
    fn legal_mask(&self) -> Vec<bool> {
        self.legal_mask_with_perm(self.current_idx, &IDENTITY_PERM).to_vec()
    }
    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
        apply_action_id(self, action_id)
    }
    fn terminal_values(&self) -> Vec<f32> { terminal_values(self) }
    fn action_to_json(&self, action_id: usize) -> Value { action_id_to_json(action_id) }
    fn determinize(&self, viewer_idx: usize, rng: &mut dyn RngCore) -> Box<dyn NeuralState> {
        Box::new(determinize_by_idx(self, viewer_idx, rng))
    }
    fn clone_state(&self) -> Box<dyn NeuralState> { Box::new(*self) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splendor_spec_matches_canonical_contract() {
        let s = SPLENDOR_SPEC;
        assert_eq!(s.obs_dim, 541);
        assert_eq!(s.action_dim, 72);
        assert_eq!(s.value_dim, 4);
        assert_eq!(s.aux_dim, 2);
        assert_eq!(s.color_feature_starts, [0, 5, 280, 287]);
        assert_eq!(OBS_GLOBAL_END, 22);
        assert_eq!(OBS_BOARD_END, 238);
        assert_eq!(OBS_NOBLES_END, 278);
        assert_eq!(OBS_SELF_SUMMARY_END, 298);
        assert_eq!(OBS_SELF_RESERVED_END, 352);
    }
}
