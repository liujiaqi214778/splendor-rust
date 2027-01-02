//! Canonical viewer-isolated 279-dim observation encoder, 8-action discrete abstraction,
//! and `NeuralState` implementation for 2–10 player No-Limit Texas Hold'em.

use rand::RngCore;
use serde_json::{Value, json};

use boardgame_engine::{NeuralState, RuleError};

use crate::models::{HoldemMove, HoldemState, MAX_PLAYERS, card_rank, card_suit};
use crate::rules::apply_move;

/// Fixed 8-action discrete betting abstraction (standard Pluribus/R-NaD style).
pub const ACTION_DIM: usize = 8;

pub const ACT_FOLD: usize = 0;
pub const ACT_CHECK_CALL: usize = 1;
pub const ACT_BET_33: usize = 2;
pub const ACT_BET_66: usize = 3;
pub const ACT_BET_100: usize = 4;
pub const ACT_BET_150: usize = 5;
pub const ACT_BET_250: usize = 6;
pub const ACT_ALL_IN: usize = 7;

const POT_FRACTIONS_NUM: [u32; 5] = [33, 66, 100, 150, 250];
const HISTORY_LEN: usize = 16;

/// Observation layout (works uniformly for 2..=10 players):
/// - Own hole cards: 2 × 17 (13 rank + 4 suit) = 34
/// - Community board: 5 × 17                   = 85
/// - Global & pot/position context             = 16
/// - Relative seat summaries: 10 × 8           = 80
/// - Recent betting history: 16 × 4            = 64
///
/// Total = 279 floats.
pub const OBS_DIM: usize = 34 + 85 + 16 + MAX_PLAYERS * 8 + HISTORY_LEN * 4;

#[inline]
fn encode_card_slot(out: &mut Vec<f32>, card: Option<u8>) {
    let base = out.len();
    out.resize(base + 17, 0.0);
    if let Some(c) = card {
        let r = (card_rank(c) as usize).min(12);
        let s = (card_suit(c) as usize).min(3);
        out[base + r] = 1.0;
        out[base + 13 + s] = 1.0;
    }
}

#[inline]
fn norm_bb(chips: u32, bb: u32) -> f32 {
    let bb_f = bb.max(1) as f32;
    ((chips as f32 / bb_f) + 1.0).ln() / 5.0
}

/// Encode the canonical observation from `seat_idx`'s perspective (strictly hiding opponent hole cards).
pub fn encode_observation(state: &HoldemState, seat_idx: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(OBS_DIM);
    let n = state.players.len();
    let me = &state.players[seat_idx];
    let bb = state.big_blind.max(1);

    // 1. Own hole cards (34)
    if me.has_hole {
        // Canonical ordering: higher rank first
        let (c0, c1) = if me.hole[0] >= me.hole[1] {
            (me.hole[0], me.hole[1])
        } else {
            (me.hole[1], me.hole[0])
        };
        encode_card_slot(&mut out, Some(c0));
        encode_card_slot(&mut out, Some(c1));
    } else {
        encode_card_slot(&mut out, None);
        encode_card_slot(&mut out, None);
    }

    // 2. Community board cards (5 x 17 = 85)
    for i in 0..5 {
        encode_card_slot(&mut out, state.board.get(i).copied());
    }

    // 3. Global context (16)
    for st_i in 0..4usize {
        out.push(if state.street as usize == st_i { 1.0 } else { 0.0 });
    }
    let to_call = state.to_call(seat_idx);
    let pot_after_call = (state.pot + to_call).max(1) as f32;
    let pot_odds = to_call as f32 / pot_after_call;
    let spr = (me.chips as f32 / state.pot.max(bb) as f32).min(20.0) / 20.0;

    out.push(norm_bb(state.pot, bb));
    out.push(norm_bb(to_call, bb));
    out.push(norm_bb(state.min_raise, bb));
    out.push(pot_odds);
    out.push(spr);
    out.push(state.alive_count() as f32 / MAX_PLAYERS as f32);
    out.push(state.in_hand_count() as f32 / MAX_PLAYERS as f32);
    out.push((state.num_raises_this_street as f32 / 5.0).min(1.0));
    out.push(if seat_idx == state.button_idx { 1.0 } else { 0.0 });
    out.push(if seat_idx == state.sb_idx { 1.0 } else { 0.0 });
    out.push(if seat_idx == state.bb_idx { 1.0 } else { 0.0 });
    out.push(if state.can_raise(seat_idx) { 1.0 } else { 0.0 });

    // 4. Relative seats in clockwise order 0..MAX_PLAYERS (10 x 8 = 80)
    for offset in 0..MAX_PLAYERS {
        if offset < n {
            let s = &state.players[(seat_idx + offset) % n];
            out.push(1.0); // seat exists
            out.push(if !s.eliminated { 1.0 } else { 0.0 });
            out.push(if s.in_hand() { 1.0 } else { 0.0 });
            out.push(if s.all_in { 1.0 } else { 0.0 });
            out.push(norm_bb(s.chips, bb));
            out.push(norm_bb(s.street_bet, bb));
            out.push(norm_bb(s.total_committed, bb));
            out.push(if s.acted_this_street { 1.0 } else { 0.0 });
        } else {
            out.extend_from_slice(&[0.0; 8]);
        }
    }

    // 5. Recent action history (16 x 4 = 64)
    let hist = &state.action_history;
    let start = hist.len().saturating_sub(HISTORY_LEN);
    let pad = HISTORY_LEN.saturating_sub(hist.len());
    for _ in 0..pad {
        out.extend_from_slice(&[0.0; 4]);
    }
    for rec in &hist[start..] {
        let rel = ((rec.seat as usize) + n - seat_idx) % n;
        out.push((rel as f32 + 1.0) / MAX_PLAYERS as f32);
        out.push((rec.street as f32 + 1.0) / 4.0);
        out.push((rec.kind as f32 + 1.0) / 4.0);
        out.push((rec.size_ratio_q100 as f32 / 400.0).min(1.0));
    }

    debug_assert_eq!(out.len(), OBS_DIM);
    out
}

/// Compute target `raise_to` amount for discrete pot-fraction action bucket `2..=6`.
fn discrete_raise_target(state: &HoldemState, seat_idx: usize, action_id: usize) -> Option<u32> {
    if !(ACT_BET_33..=ACT_BET_250).contains(&action_id) {
        return None;
    }
    let frac = POT_FRACTIONS_NUM[action_id - ACT_BET_33];
    let to_call = state.to_call(seat_idx);
    let effective_pot = (state.pot + to_call).max(state.big_blind);
    // Pot-sized raise formula: call + (frac / 100) * (pot + call)
    let raise_amt = ((effective_pot as u64 * frac as u64) / 100).max(state.min_raise as u64) as u32;
    let target = state.current_bet.saturating_add(raise_amt);
    let min_to = state.min_raise_to(seat_idx);
    let max_to = state.max_raise_to(seat_idx);
    let clamped = target.max(min_to);
    if clamped >= max_to {
        None // covered by ACT_ALL_IN
    } else {
        Some(clamped)
    }
}

pub fn legal_action_mask(state: &HoldemState, seat_idx: usize) -> Vec<bool> {
    let mut mask = vec![false; ACTION_DIM];
    if state.is_over || !state.players[seat_idx].can_act() {
        return mask;
    }
    let to_call = state.to_call(seat_idx);
    // Disallow folding when check is free
    mask[ACT_FOLD] = to_call > 0;
    mask[ACT_CHECK_CALL] = true;

    if state.can_raise(seat_idx) {
        let mut prev_target = 0u32;
        for (aid, slot) in mask.iter_mut().enumerate().take(ACT_BET_250 + 1).skip(ACT_BET_33) {
            if let Some(t) = discrete_raise_target(state, seat_idx, aid)
                && t > prev_target
            {
                *slot = true;
                prev_target = t;
            }
        }
        mask[ACT_ALL_IN] = true;
    }
    mask
}

pub fn action_id_to_move(state: &HoldemState, seat_idx: usize, action_id: usize) -> HoldemMove {
    match action_id {
        ACT_FOLD if state.to_call(seat_idx) > 0 => HoldemMove::Fold,
        ACT_CHECK_CALL => HoldemMove::CheckCall,
        ACT_BET_33..=ACT_BET_250 if state.can_raise(seat_idx) => {
            let t = discrete_raise_target(state, seat_idx, action_id)
                .unwrap_or_else(|| state.max_raise_to(seat_idx));
            HoldemMove::RaiseTo(t)
        }
        ACT_ALL_IN if state.can_raise(seat_idx) => HoldemMove::RaiseTo(state.max_raise_to(seat_idx)),
        _ => HoldemMove::CheckCall,
    }
}

pub fn move_to_json(mv: HoldemMove) -> Value {
    match mv {
        HoldemMove::Fold => json!({ "type": "fold" }),
        HoldemMove::CheckCall => json!({ "type": "check_call" }),
        HoldemMove::RaiseTo(amt) => json!({ "type": "raise_to", "amount": amt }),
    }
}

pub fn apply_action_id(state: &mut HoldemState, action_id: usize) -> Result<(), RuleError> {
    let idx = state.current_idx;
    let mv = action_id_to_move(state, idx, action_id);
    apply_move(state, mv).map(|_| ())
}

/// Terminal reward in Big Blinds for the current hand (exact zero-sum across all seats).
pub fn hand_rewards_bb(state: &HoldemState) -> Vec<f32> {
    let bb = state.big_blind.max(1) as f32;
    state
        .players
        .iter()
        .map(|p| (p.chips as f32 - p.hand_start_chips as f32) / bb)
        .collect()
}

/// Zero-mean terminal payoff in `[-1, 1]` for `NeuralState` compatibility.
pub fn terminal_values(state: &HoldemState) -> Vec<f32> {
    let n = state.players.len();
    if !state.is_over || n == 0 {
        return vec![0.0; n];
    }
    let scale = (state.starting_chips.max(1)) as f32;
    let raw: Vec<f32> = state
        .players
        .iter()
        .map(|p| ((p.chips as f32 - state.starting_chips as f32) / scale).clamp(-1.0, 1.0))
        .collect();
    let mean = raw.iter().sum::<f32>() / (n as f32);
    raw.into_iter().map(|v| (v - mean).clamp(-1.0, 1.0)).collect()
}

impl NeuralState for HoldemState {
    fn game_name(&self) -> &'static str {
        "TexasHoldem"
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
        encode_observation(self, self.current_idx)
    }

    fn legal_mask(&self) -> Vec<bool> {
        legal_action_mask(self, self.current_idx)
    }

    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
        apply_action_id(self, action_id)
    }

    fn terminal_values(&self) -> Vec<f32> {
        terminal_values(self)
    }

    fn action_to_json(&self, action_id: usize) -> Value {
        let mv = action_id_to_move(self, self.current_idx, action_id);
        move_to_json(mv)
    }

    fn determinize(&self, viewer_idx: usize, rng: &mut dyn RngCore) -> Box<dyn NeuralState> {
        use rand::seq::SliceRandom;
        let mut cloned = self.clone();
        // Collect all cards not known to viewer (opponents' hole cards + remaining deck)
        let mut hidden_pool: Vec<u8> = cloned.deck.clone();
        for (i, p) in cloned.players.iter().enumerate() {
            if i != viewer_idx && p.has_hole && !p.eliminated {
                hidden_pool.push(p.hole[0]);
                hidden_pool.push(p.hole[1]);
            }
        }
        hidden_pool.shuffle(rng);
        for (i, p) in cloned.players.iter_mut().enumerate() {
            if i != viewer_idx
                && p.has_hole
                && !p.eliminated
                && let (Some(c0), Some(c1)) = (hidden_pool.pop(), hidden_pool.pop())
            {
                p.hole = [c0, c1];
            }
        }
        cloned.deck = hidden_pool;
        Box::new(cloned)
    }

    fn clone_state(&self) -> Box<dyn NeuralState> {
        Box::new(self.clone())
    }
}
