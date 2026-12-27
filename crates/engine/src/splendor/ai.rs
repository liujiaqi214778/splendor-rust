//! Splendor AI representation (Single Source of Truth for training & serving):
//! - 541-dim canonical viewer-isolated observation encoder
//! - 72-dim fixed discrete action table & 5! color-permutation equivariance
//! - Zero-mean / rank-shaped terminal payoffs
//! - Fast 0-ply & 1-ply heuristics (built-in bot + BC teacher)
//! - Hidden-information determinization & `NeuralState` impl for generic MCTS

use rand::seq::SliceRandom;
use rand::{Rng, RngCore};
use serde_json::{Value, json};

use crate::base::{NeuralState, RuleError};
pub use crate::mcts::{LeafValue, MctsConfig};
use crate::splendor::models::{
    COLOR_CODES, Card, MAX_RESERVED, MAX_TOKENS, NUM_COLORS, PlayerState, SplendorMove,
    SplendorState, TurnPhase, compute_payment, parse_gem_color,
};

/// Canonical observation dimension (2-4 players, viewer-isolated):
/// Global/Bank (22) + Board 3x4x18 (216) + Nobles 5x8 (40) + Self (74) + Opponents 3x63 (189) = 541.
pub const OBS_DIM: usize = 541;

/// Fixed 72-action discrete space across all phases:
/// `0..12` buy_board | `12..15` buy_reserved | `15..27` reserve_board | `27..30` reserve_blind
/// `30..35` take_2_same | `35..45` take_3_diff | `45..55` take_2_diff | `55..60` take_1
/// `60` pass | `61..66` discard_color | `66` discard_gold | `67..72` choose_noble
pub const ACTION_DIM: usize = 72;
pub const MAX_PLAYERS: usize = 4;
pub const AUX_DIM: usize = 2; // [final_score_margin_norm, remaining_turns_norm]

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
    (0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4),
    (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4),
];

pub const PAIRS: [(usize, usize); 10] = [
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
    (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
];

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
pub fn legal_action_mask(state: &SplendorState, player_id: &str) -> [bool; ACTION_DIM] {
    legal_action_mask_with_perm(state, player_id, &IDENTITY_PERM)
}

#[inline]
pub fn legal_action_mask_with_perm(
    state: &SplendorState,
    player_id: &str,
    perm: &[usize; NUM_COLORS],
) -> [bool; ACTION_DIM] {
    match state.player_idx(player_id) {
        Some(idx) => state.legal_mask_with_perm(idx, perm),
        None => [false; ACTION_DIM],
    }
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

struct ObsWriter {
    buf: [f32; OBS_DIM],
    idx: usize,
}

impl ObsWriter {
    fn new() -> Self {
        Self { buf: [0.0; OBS_DIM], idx: 0 }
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
        self.push(card.points as f32 / 5.0);
        self.push_one_hot(perm[card.bonus], NUM_COLORS);
        for &old_c in inv {
            self.push(card.cost[old_c] as f32 / 7.0);
        }
        let mut total_sf = 0u32;
        for &old_c in inv {
            let sf = card.cost[old_c]
                .saturating_sub(viewer.bonuses[old_c])
                .saturating_sub(viewer.gems[old_c]);
            self.push(sf as f32 / 7.0);
            total_sf += sf;
        }
        let affordable = total_sf <= viewer.gold;
        self.push_bool(affordable);
        affordable
    }
}

#[inline]
pub fn encode_observation(state: &SplendorState, player_id: &str) -> [f32; OBS_DIM] {
    encode_observation_with_perm(state, player_id, &IDENTITY_PERM)
}

/// Encode state from `player_id`'s perspective under color bijection `perm` (`old -> new`).
/// Opponents' blind reserved cards expose only `tier`, never cost, bonus, or points.
pub fn encode_observation_with_perm(
    state: &SplendorState,
    player_id: &str,
    perm: &[usize; NUM_COLORS],
) -> [f32; OBS_DIM] {
    let Some(my_idx) = state.player_idx(player_id) else {
        return [0.0; OBS_DIM];
    };
    encode_observation_by_idx(state, my_idx, perm)
}

pub fn encode_observation_by_idx(
    state: &SplendorState,
    my_idx: usize,
    perm: &[usize; NUM_COLORS],
) -> [f32; OBS_DIM] {
    let inv = invert_perm(perm);
    let mut w = ObsWriter::new();
    let me = &state.players[my_idx];
    let n_players = state.players.len().max(2);
    let win_f = state.winning_score.max(1) as f32;

    // 1. Global & Bank (22 floats)
    for &c in &inv { w.push(state.bank_gems[c] as f32 / 7.0); }
    for &c in &inv { w.push_bool(state.bank_gems[c] >= 4); }
    w.push(state.bank_gold as f32 / 5.0);
    for (t, denom) in [40.0f32, 30.0, 20.0].into_iter().enumerate() {
        w.push(state.decks[t].len() as f32 / denom);
    }
    w.push((state.round_num as f32 / 40.0).min(1.5));
    w.push_bool(state.final_round);
    let phase_hot = match state.phase {
        TurnPhase::Main => 0,
        TurnPhase::DiscardGems => 1,
        TurnPhase::ChooseNoble => 2,
    };
    w.push_one_hot(phase_hot, 3);
    w.push((n_players.saturating_sub(2) as f32) / 2.0);
    w.push(state.winning_score as f32 / 15.0);
    let excess = if state.phase == TurnPhase::DiscardGems {
        me.total_tokens().saturating_sub(MAX_TOKENS) as f32 / 3.0
    } else {
        0.0
    };
    w.push(excess);
    debug_assert_eq!(w.idx, 22);

    // 2. Board Cards: 3 tiers x 4 slots x 18 = 216 floats
    let mut can_buy_board = false;
    for row in &state.board {
        for slot in 0..4 {
            if let Some(card) = row.get(slot) {
                can_buy_board |= w.push_card(card, me, perm, &inv);
            } else {
                w.skip(18);
            }
        }
    }
    debug_assert_eq!(w.idx, 238);

    // 3. Nobles: 5 slots x 8 = 40 floats
    for slot in 0..5 {
        if let Some(noble) = state.nobles.get(slot) {
            w.push(1.0);
            w.push(noble.points as f32 / 3.0);
            let mut sf_sum = 0u32;
            for &c in &inv {
                w.push(noble.cost[c] as f32 / 4.0);
                sf_sum += noble.cost[c].saturating_sub(me.bonuses[c]);
            }
            if state.phase == TurnPhase::ChooseNoble {
                w.push_bool(state.eligible_nobles.contains(&slot));
            } else {
                w.push(1.0 - (sf_sum as f32 / 12.0).min(1.0));
            }
        } else {
            w.skip(8);
        }
    }
    debug_assert_eq!(w.idx, 278);

    // 4. Self Summary + Reserved: 20 + 3x18 = 74 floats
    let best_opp_score = state
        .players
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != my_idx)
        .map(|(_, p)| p.score)
        .max()
        .unwrap_or(0);
    let can_buy_res = me.reserved.iter().any(|r| compute_payment(me, &r.card).is_ok());

    w.push(me.score as f32 / win_f);
    w.push((me.purchased_count as f32 / 20.0).min(1.5));
    for &c in &inv { w.push(me.gems[c] as f32 / 7.0); }
    w.push(me.gold as f32 / 5.0);
    w.push(me.total_tokens() as f32 / MAX_TOKENS as f32);
    for &c in &inv { w.push((me.bonuses[c] as f32 / 7.0).min(1.5)); }
    w.push(me.reserved.len() as f32 / MAX_RESERVED as f32);
    w.push(me.nobles.len() as f32 / 3.0);
    w.push(((me.score as f32 - best_opp_score as f32) / 15.0).clamp(-1.0, 1.0));
    w.push((state.winning_score.saturating_sub(me.score) as f32 / 15.0).min(1.0));
    w.push_bool(can_buy_board);
    w.push_bool(can_buy_res);

    for slot in 0..MAX_RESERVED {
        if let Some(res) = me.reserved.get(slot) {
            w.push_card(&res.card, me, perm, &inv);
        } else {
            w.skip(18);
        }
    }
    debug_assert_eq!(w.idx, 352);

    // 5. Opponents in clockwise order: 3 x (18 + 3x15) = 189 floats
    for offset in 1..=3 {
        if offset < n_players {
            let opp = &state.players[(my_idx + offset) % n_players];
            w.push(1.0);
            w.push(opp.score as f32 / win_f);
            w.push((opp.purchased_count as f32 / 20.0).min(1.5));
            for &c in &inv { w.push(opp.gems[c] as f32 / 7.0); }
            w.push(opp.gold as f32 / 5.0);
            w.push(opp.total_tokens() as f32 / MAX_TOKENS as f32);
            for &c in &inv { w.push((opp.bonuses[c] as f32 / 7.0).min(1.5)); }
            w.push(opp.reserved.len() as f32 / MAX_RESERVED as f32);
            w.push(opp.nobles.len() as f32 / 3.0);
            w.push_bool(opp.score + 3 >= state.winning_score);

            for slot in 0..MAX_RESERVED {
                if let Some(res) = opp.reserved.get(slot) {
                    let visible = !res.blind || state.is_over;
                    w.push(1.0);
                    w.push_bool(visible);
                    w.push(res.card.tier as f32 / 3.0);
                    if visible {
                        w.push(res.card.points as f32 / 5.0);
                        w.push_one_hot(perm[res.card.bonus], NUM_COLORS);
                        for &c in &inv { w.push(res.card.cost[c] as f32 / 7.0); }
                        w.push_bool(compute_payment(opp, &res.card).is_ok());
                    } else {
                        w.skip(12);
                    }
                } else {
                    w.skip(15);
                }
            }
        } else {
            w.skip(63);
        }
    }
    debug_assert_eq!(w.idx, OBS_DIM);
    w.buf
}

// ======================================================================
// Zero-Mean Multi-Player Payoffs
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
    let is_winner: Vec<bool> = state
        .players
        .iter()
        .map(|p| (p.score, std::cmp::Reverse(p.purchased_count)) == best)
        .collect();
    let k = is_winner.iter().filter(|&&w| w).count();
    if k == 0 || k == n {
        return vec![0.0; n];
    }
    let denom = (n - 1) as f32;
    let win_v = if k == 1 { 1.0 } else { ((n - k) as f32) / ((k as f32) * denom) };
    let loss_v = -1.0 / denom;
    is_winner.into_iter().map(|w| if w { win_v } else { loss_v }).collect()
}

/// Zero-mean rank-shaped terminal payoff blended with pure win/loss (`rank_blend in [0, 1]`).
pub fn ranked_terminal_values(state: &SplendorState, rank_blend: f32) -> Vec<f32> {
    let pure = terminal_values(state);
    let n = pure.len();
    let blend = rank_blend.clamp(0.0, 1.0);
    if n <= 2 || blend <= 1e-6 {
        return pure;
    }

    let mut order: Vec<(usize, u32, u32)> = state
        .players
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.score, p.purchased_count))
        .collect();
    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut rank_vals = vec![0.0f32; n];
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && order[end].1 == order[start].1 && order[end].2 == order[start].2 {
            end += 1;
        }
        let avg_slot = ((start + end - 1) as f32) * 0.5;
        let val = 1.0 - 2.0 * avg_slot / ((n - 1) as f32);
        for &(seat, _, _) in &order[start..end] {
            rank_vals[seat] = val;
        }
        start = end;
    }

    pure.into_iter()
        .zip(rank_vals)
        .map(|(p, r)| (1.0 - blend) * p + blend * r)
        .collect()
}

/// Rotate absolute seat values into clockwise relative order `[v_actor, v_opp1, v_opp2, v_opp3]`.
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
// Fast Zero-JSON Heuristics (0-ply Built-in Bot & 1-ply BC Teacher)
// ======================================================================

/// Fast 0-ply rule heuristic returning a legal action ID `0..72` for the current actor.
pub fn heuristic_action_id(state: &SplendorState) -> usize {
    let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
    let Some(me) = state.players.get(state.current_idx) else {
        return ACTION_PASS;
    };

    match state.phase {
        TurnPhase::ChooseNoble => (ACTION_CHOOSE_NOBLE_START..ACTION_DIM)
            .find(|&a| mask[a])
            .unwrap_or(ACTION_PASS),
        TurnPhase::DiscardGems => (0..NUM_COLORS)
            .filter(|&c| mask[ACTION_DISCARD_COLOR_START + c])
            .max_by_key(|&c| me.gems[c])
            .map(|c| ACTION_DISCARD_COLOR_START + c)
            .unwrap_or(ACTION_DISCARD_GOLD),
        TurnPhase::Main => {
            let mut noble_w = [0i64; NUM_COLORS];
            for n in &state.nobles {
                for c in 0..NUM_COLORS {
                    if n.cost[c] > me.bonuses[c] {
                        noble_w[c] += 1;
                    }
                }
            }

            // Pick closest high-value target card to steer gem collection
            let mut target_sf = [0i64; NUM_COLORS];
            let mut best_metric = f64::MAX;
            let all_targets = state
                .board
                .iter()
                .flatten()
                .map(|c| (*c, 0.65, 0.0))
                .chain(me.reserved.iter().map(|r| (r.card, 0.75, 0.3)));
            for (card, pt_w, bias) in all_targets {
                let mut sf = [0i64; NUM_COLORS];
                let mut dist = 0i64;
                for c in 0..NUM_COLORS {
                    sf[c] = card.cost[c]
                        .saturating_sub(me.bonuses[c])
                        .saturating_sub(me.gems[c]) as i64;
                    dist += sf[c];
                }
                if dist > 0 {
                    let metric = dist as f64 - card.points as f64 * pt_w - noble_w[card.bonus] as f64 * 0.3 - bias;
                    if metric < best_metric {
                        best_metric = metric;
                        target_sf = sf;
                    }
                }
            }

            let my_tokens = me.total_tokens() as i64;
            let gold_bonus = if state.bank_gold > 0 && my_tokens < MAX_TOKENS as i64 { 40 } else { 0 };
            let score_colors = |cols: &[usize], base: i64| -> i64 {
                let mut s = base;
                for &c in cols {
                    if target_sf[c] > 0 { s += 80; }
                    s += noble_w[c] * 8;
                }
                if my_tokens + cols.len() as i64 > MAX_TOKENS as i64 { s -= 90; }
                s
            };

            (0..ACTION_DIM)
                .filter(|&a| mask[a])
                .max_by_key(|&a| match a {
                    0..=11 => {
                        let c = &state.board[a / 4][a % 4];
                        1000 + c.points as i64 * 120 + noble_w[c.bonus] * 35 + ((a / 4) as i64 + 1) * 12
                    }
                    12..=14 => {
                        let c = &me.reserved[a - ACTION_BUY_RESERVED_START].card;
                        1000 + c.points as i64 * 120 + noble_w[c.bonus] * 35 + 15
                    }
                    15..=26 => 110 + gold_bonus,
                    27..=29 => 60 + gold_bonus,
                    30..=34 => {
                        let c = a - ACTION_TAKE_2_SAME_START;
                        score_colors(&[c, c], 340)
                    }
                    35..=44 => {
                        let (x, y, z) = TRIPLES[a - ACTION_TAKE_3_DIFF_START];
                        score_colors(&[x, y, z], 360)
                    }
                    45..=54 => {
                        let (x, y) = PAIRS[a - ACTION_TAKE_2_DIFF_START];
                        score_colors(&[x, y], 340)
                    }
                    55..=59 => score_colors(&[a - ACTION_TAKE_1_START], 320),
                    _ => 0,
                })
                .unwrap_or(ACTION_PASS)
        }
    }
}

/// 1-ply lookahead tactical heuristic (BC teacher & benchmark opponent).
pub fn strong_heuristic_action_id(state: &SplendorState) -> usize {
    let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
    if legal.len() <= 1 {
        return legal.first().copied().unwrap_or(ACTION_PASS);
    }

    let actor_idx = state.current_idx;
    let mut best_a = legal[0];
    let mut best_score = f32::NEG_INFINITY;

    for &a in &legal {
        let mut next = state.clone();
        if apply_action_id(&mut next, a).is_err() {
            continue;
        }
        let score = if next.is_over {
            terminal_values(&next)[actor_idx] * 1000.0
        } else {
            let my_pot = eval_player_potential(&next, &next.players[actor_idx]);
            let best_opp = next
                .players
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != actor_idx)
                .map(|(_, p)| eval_player_potential(&next, p))
                .fold(0.0f32, f32::max);
            let discard_pen = if next.phase == TurnPhase::DiscardGems {
                -0.35 * (next.players[actor_idx].total_tokens().saturating_sub(MAX_TOKENS) as f32)
            } else {
                0.0
            };
            let blind_pen = if (ACTION_RESERVE_BLIND_START..ACTION_TAKE_2_SAME_START).contains(&a) {
                -0.45
            } else {
                0.0
            };
            my_pot - 0.45 * best_opp + discard_pen + blind_pen
        };
        if score > best_score {
            best_score = score;
            best_a = a;
        }
    }
    best_a
}

/// Fast heuristic leaf evaluation mapped to zero-mean per-seat values in `[-1, 1]`.
pub fn heuristic_leaf_values(state: &SplendorState) -> Vec<f32> {
    if state.is_over {
        return terminal_values(state);
    }
    let n = state.players.len();
    if n == 0 {
        return Vec::new();
    }
    let pots: Vec<f32> = state
        .players
        .iter()
        .map(|p| eval_player_potential(state, p))
        .collect();
    let mean = pots.iter().sum::<f32>() / (n as f32);
    let raw: Vec<f32> = pots.iter().map(|&v| ((v - mean) / 6.0).tanh()).collect();
    let rmean = raw.iter().sum::<f32>() / (n as f32);
    raw.into_iter().map(|v| (v - rmean).clamp(-1.0, 1.0)).collect()
}

/// Strong search-based non-neural baseline: Determinized PUCT MCTS guided by `eval_player_potential`.
pub fn heuristic_mcts_action_id(
    state: &SplendorState,
    num_sims: usize,
    rng: &mut dyn RngCore,
) -> usize {
    use crate::mcts::{LeafValue, MctsConfig, run_determinized_mcts};

    let cfg = MctsConfig {
        num_simulations: num_sims,
        num_determinizations: if num_sims >= 32 { 2 } else { 1 },
        c_puct: 1.4,
        prior_temp: 1.0,
        fpu_reduction: 0.2,
    };

    // Use lightweight state-free heuristic eval inside a custom search for speed
    let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
    if legal.len() <= 1 {
        return legal.first().copied().unwrap_or(ACTION_PASS);
    }

    // Direct 1-ply prior + potential leaf evaluation inside generic determinized MCTS
    struct HeurState(SplendorState);
    impl NeuralState for HeurState {
        fn game_name(&self) -> &'static str { "Splendor" }
        fn obs_dim(&self) -> usize { MAX_PLAYERS + ACTION_DIM }
        fn action_dim(&self) -> usize { ACTION_DIM }
        fn num_players(&self) -> usize { self.0.players.len() }
        fn current_player_idx(&self) -> usize { self.0.current_idx }
        fn is_over(&self) -> bool { self.0.is_over }
        fn encode_obs(&self) -> Vec<f32> {
            // Pack [relative_heuristic_values(4), 1-ply_action_logits(72)] for zero-clone reuse
            let mut out = vec![-10.0f32; MAX_PLAYERS + ACTION_DIM];
            let vals = heuristic_leaf_values(&self.0);
            let rel = relative_seat_values(&vals, self.0.current_idx);
            out[..MAX_PLAYERS].copy_from_slice(&rel);

            let mask = self.0.legal_mask_with_perm(self.0.current_idx, &IDENTITY_PERM);
            let actor = self.0.current_idx;
            for a in 0..ACTION_DIM {
                if !mask[a] {
                    continue;
                }
                let mut next = self.0.clone();
                if apply_action_id(&mut next, a).is_ok() {
                    let score = if next.is_over {
                        terminal_values(&next)[actor] * 10.0
                    } else {
                        let my_p = eval_player_potential(&next, &next.players[actor]);
                        let best_opp = next
                            .players
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != actor)
                            .map(|(_, p)| eval_player_potential(&next, p))
                            .fold(0.0f32, f32::max);
                        (my_p - 0.45 * best_opp) * 0.45
                    };
                    out[MAX_PLAYERS + a] = score;
                }
            }
            out
        }
        fn legal_mask(&self) -> Vec<bool> {
            self.0.legal_mask_with_perm(self.0.current_idx, &IDENTITY_PERM).to_vec()
        }
        fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
            apply_action_id(&mut self.0, action_id)
        }
        fn terminal_values(&self) -> Vec<f32> { terminal_values(&self.0) }
        fn action_to_json(&self, action_id: usize) -> Value { action_id_to_json(action_id) }
        fn determinize(&self, viewer_idx: usize, rng: &mut dyn RngCore) -> Box<dyn NeuralState> {
            Box::new(Self(determinize_by_idx(&self.0, viewer_idx, rng)))
        }
        fn clone_state(&self) -> Box<dyn NeuralState> { Box::new(Self(self.0.clone())) }
    }

    let hs = HeurState(state.clone());
    run_determinized_mcts(&hs, &cfg, rng, |packed, _mask| {
        let vals = packed[..MAX_PLAYERS].to_vec();
        let logits = packed[MAX_PLAYERS..MAX_PLAYERS + ACTION_DIM].to_vec();
        (logits, LeafValue::PerSeat(vals))
    })
}

pub fn eval_player_potential(state: &SplendorState, p: &PlayerState) -> f32 {
    let card_threat = |c: &Card, pt_w: f32, base: f32| -> f32 {
        let dist: u32 = (0..NUM_COLORS)
            .map(|col| c.cost[col].saturating_sub(p.bonuses[col]).saturating_sub(p.gems[col]))
            .sum();
        let eff = dist.saturating_sub(p.gold);
        (c.points as f32 * pt_w + base) / (1.0 + eff as f32 * 0.75)
    };

    let (mut top1, mut top2) = (0.0f32, 0.0f32);
    for val in state
        .board
        .iter()
        .flatten()
        .map(|c| card_threat(c, 1.1, 0.7))
        .chain(p.reserved.iter().map(|r| card_threat(&r.card, 1.25, 0.75)))
    {
        if val > top1 {
            top2 = top1;
            top1 = val;
        } else if val > top2 {
            top2 = val;
        }
    }

    let noble_prog: f32 = state
        .nobles
        .iter()
        .map(|n| {
            let short: u32 = (0..NUM_COLORS)
                .map(|c| n.cost[c].saturating_sub(p.bonuses[c]))
                .sum();
            if short <= 5 { ((6 - short) as f32).powi(2) * 0.08 } else { 0.0 }
        })
        .sum();

    let win_f = state.winning_score as f32;
    let score_w = if p.score + 4 >= state.winning_score { 2.6 } else { 1.8 };
    let win_bonus = if p.score >= state.winning_score {
        6.0 + (p.score as f32 - win_f) * 2.0
    } else {
        0.0
    };

    p.score as f32 * score_w
        + win_bonus
        + p.bonuses.iter().sum::<u32>() as f32 * 1.15
        + p.gems.iter().sum::<u32>() as f32 * 0.22
        + p.gold as f32 * 0.42
        + top1 * 0.55
        + top2 * 0.20
        + noble_prog
}

// ======================================================================
// Hidden-Information Determinization & Generic NeuralState Binding
// ======================================================================

/// Uniformly resample hidden decks + opponents' blind reserved cards while keeping
/// every fact observable to `viewer_idx` intact.
pub fn determinize_by_idx<R: Rng + ?Sized>(
    state: &SplendorState,
    viewer_idx: usize,
    rng: &mut R,
) -> SplendorState {
    let mut det = state.clone();
    for tier_idx in 0..3 {
        let tier_u8 = (tier_idx + 1) as u8;
        let mut pool: Vec<Card> = std::mem::take(&mut det.decks[tier_idx]);
        let mut blind_slots: Vec<(usize, usize)> = Vec::new();

        for (pidx, p) in det.players.iter().enumerate() {
            if pidx == viewer_idx {
                continue;
            }
            for (r_idx, r) in p.reserved.iter().enumerate() {
                if r.blind && r.card.tier == tier_u8 {
                    pool.push(r.card);
                    blind_slots.push((pidx, r_idx));
                }
            }
        }

        pool.shuffle(rng);
        for (pidx, r_idx) in blind_slots {
            if let Some(card) = pool.pop() {
                det.players[pidx].reserved[r_idx].card = card;
            }
        }
        det.decks[tier_idx] = pool;
    }
    det
}

pub fn determinize_for_player<R: Rng + ?Sized>(
    state: &SplendorState,
    viewer_id: &str,
    rng: &mut R,
) -> SplendorState {
    let viewer_idx = state.player_idx(viewer_id).unwrap_or(usize::MAX);
    determinize_by_idx(state, viewer_idx, rng)
}

impl NeuralState for SplendorState {
    fn game_name(&self) -> &'static str {
        "Splendor"
    }
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }
    fn action_dim(&self) -> usize {
        ACTION_DIM
    }
    fn num_players(&self) -> usize {
        self.players.len()
    }
    fn current_player_idx(&self) -> usize {
        self.current_idx
    }
    fn is_over(&self) -> bool {
        self.is_over
    }
    fn encode_obs(&self) -> Vec<f32> {
        encode_observation_by_idx(self, self.current_idx, &IDENTITY_PERM).to_vec()
    }
    fn legal_mask(&self) -> Vec<bool> {
        self.legal_mask_with_perm(self.current_idx, &IDENTITY_PERM).to_vec()
    }
    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
        apply_action_id(self, action_id)
    }
    fn terminal_values(&self) -> Vec<f32> {
        terminal_values(self)
    }
    fn action_to_json(&self, action_id: usize) -> Value {
        action_id_to_json(action_id)
    }
    fn determinize(&self, viewer_idx: usize, rng: &mut dyn RngCore) -> Box<dyn NeuralState> {
        Box::new(determinize_by_idx(self, viewer_idx, rng))
    }
    fn clone_state(&self) -> Box<dyn NeuralState> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::GameMatch;
    use crate::mcts::run_determinized_mcts;
    use crate::splendor::SplendorMatch;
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
            std::array::from_fn(|nc| arr[inv[nc]])
        };
        let perm_card = |c: &Card| Card {
            tier: c.tier,
            cost: perm_arr(&c.cost),
            bonus: perm[c.bonus],
            points: c.points,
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
        for p in &mut s.players {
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
        for _ in 0..25 {
            if m.state.is_over { break; }
            let a = heuristic_action_id(&m.state);
            apply_action_id(&mut m.state, a).unwrap();
        }
        let actor = m.state.current_player_id().unwrap().to_string();

        for _ in 0..10 {
            let perm = random_color_perm(&mut rng);
            let enc_virtual = encode_observation_with_perm(&m.state, &actor, &perm);
            let phys = physically_permute_state(&m.state, &perm);
            assert_eq!(enc_virtual, encode_observation(&phys, &actor));

            let mask_virtual = legal_action_mask_with_perm(&m.state, &actor, &perm);
            let mask_phys = legal_action_mask(&phys, &actor);
            assert_eq!(mask_virtual, mask_phys);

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

            for _ in 0..250 {
                if m_json.state.is_over {
                    assert!(m_fast.state.is_over);
                    break;
                }
                let actor = m_json.state.current_player_id().unwrap().to_string();
                let json_legals = m_json.legal_actions(&actor);
                let fast_mask = legal_action_mask(&m_fast.state, &actor);
                let mut from_json_mask = [false; ACTION_DIM];
                for la in &json_legals {
                    from_json_mask[json_to_action_id(&la.action).unwrap()] = true;
                }
                assert_eq!(fast_mask, from_json_mask);

                let legal_ids: Vec<usize> = (0..ACTION_DIM).filter(|&a| fast_mask[a]).collect();
                let chosen = if rng.random_bool(0.55) {
                    heuristic_action_id(&m_fast.state)
                } else {
                    *legal_ids.choose(&mut rng).unwrap()
                };
                m_json.apply_action_sync(&actor, &action_id_to_json(chosen)).unwrap();
                apply_action_id(&mut m_fast.state, chosen).unwrap();

                assert_eq!(m_json.state.bank_gems, m_fast.state.bank_gems);
                assert_eq!(m_json.state.bank_gold, m_fast.state.bank_gold);
                assert_eq!(m_json.state.board, m_fast.state.board);
                assert_eq!(m_json.state.nobles, m_fast.state.nobles);
                assert_eq!(m_json.state.phase, m_fast.state.phase);
                assert_eq!(m_json.state.round_num, m_fast.state.round_num);
                assert_eq!(m_json.state.current_idx, m_fast.state.current_idx);
                assert_eq!(m_json.state.is_over, m_fast.state.is_over);
                for (pj, pf) in m_json.state.players.iter().zip(&m_fast.state.players) {
                    assert_eq!((pj.score, pj.gems, pj.gold, pj.bonuses), (pf.score, pf.gems, pf.gold, pf.bonuses));
                    assert_eq!(pj.reserved, pf.reserved);
                }
            }
        }
    }

    #[test]
    fn test_hidden_information_isolation_and_determinization() {
        let mut m = make_match(42, 2);
        let p1 = m.state.players[1].name.clone();

        apply_action_id(&mut m.state, ACTION_RESERVE_BLIND_START + 1).unwrap();
        assert_eq!(m.state.players[0].reserved.len(), 1);
        assert!(m.state.players[0].reserved[0].blind);

        let obs_before = encode_observation(&m.state, &p1);
        let mut tampered = m.state.clone();
        tampered.players[0].reserved[0].card.points = 5;
        tampered.players[0].reserved[0].card.cost = [7, 0, 0, 0, 0];
        assert_eq!(obs_before, encode_observation(&tampered, &p1));

        let mut rng = StdRng::seed_from_u64(7);
        let det = determinize_for_player(&m.state, &p1, &mut rng);
        assert_eq!(obs_before, encode_observation(&det, &p1));
    }

    #[test]
    fn test_determinized_mcts_respects_hard_token_cap() {
        let mut m = make_match(2026, 2);
        let actor = m.state.current_player_id().unwrap().to_string();
        m.state.player_mut(&actor).unwrap().gems = [2, 2, 2, 2, 1];

        let mut rng = StdRng::seed_from_u64(11);
        let cfg = MctsConfig { num_simulations: 24, num_determinizations: 2, ..MctsConfig::default() };
        let mask = legal_action_mask(&m.state, &actor);
        assert!((ACTION_TAKE_2_SAME_START..ACTION_TAKE_1_START).all(|a| !mask[a]));
        assert!((ACTION_TAKE_1_START..ACTION_PASS).any(|a| mask[a]));

        let chosen = run_determinized_mcts(&m.state, &cfg, &mut rng, |_obs, _mask| {
            (vec![0.0f32; ACTION_DIM], LeafValue::Scalar(0.0))
        });
        assert!(mask[chosen]);
        apply_action_id(&mut m.state, chosen).unwrap();
        assert!(m.state.player(&actor).unwrap().total_tokens() <= MAX_TOKENS);
        assert_eq!(m.state.phase, TurnPhase::Main);
    }

    #[test]
    fn test_multiplayer_zero_mean_payoffs_and_per_seat_mcts() {
        let mut m = make_match(99, 4);
        m.state.players[0].score = 16;
        m.state.players[1].score = 14;
        m.state.players[2].score = 11;
        m.state.players[3].score = 7;

        let pure = terminal_values(&m.state);
        assert!((pure[0] - 1.0).abs() < 1e-5);
        assert!((pure[1] + 1.0 / 3.0).abs() < 1e-5);
        assert!(pure.iter().sum::<f32>().abs() < 1e-5);

        let ranked = ranked_terminal_values(&m.state, 1.0);
        assert!(ranked[0] > ranked[1] && ranked[1] > ranked[2] && ranked[2] > ranked[3]);
        assert!(ranked.iter().sum::<f32>().abs() < 1e-5);

        let rel1 = relative_seat_values(&pure, 1);
        assert!((rel1[3] - 1.0).abs() < 1e-5);
        assert!((rel1[0] + 1.0 / 3.0).abs() < 1e-5);

        let fresh = make_match(123, 4);
        let actor = fresh.state.current_player_id().unwrap().to_string();
        let mask = legal_action_mask(&fresh.state, &actor);
        let mut rng = StdRng::seed_from_u64(5);
        let cfg = MctsConfig { num_simulations: 20, num_determinizations: 2, ..MctsConfig::default() };
        let chosen = run_determinized_mcts(&fresh.state, &cfg, &mut rng, |_, _| {
            (vec![0.0f32; ACTION_DIM], LeafValue::PerSeat(vec![0.4, -0.1, -0.15, -0.15]))
        });
        assert!(mask[chosen]);
    }
}
