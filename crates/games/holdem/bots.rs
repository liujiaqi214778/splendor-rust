//! Built-in baseline bots for Texas Hold'em (Random, CallStation, and Equity+PotOdds Heuristic).

use rand::Rng;
use rand::rngs::StdRng;

use crate::encoding::{
    ACT_ALL_IN, ACT_BET_33, ACT_BET_66, ACT_BET_100, ACT_CHECK_CALL, ACT_FOLD, legal_action_mask,
};
use crate::eval::evaluate_7;
use crate::models::{DECK_SIZE, HoldemState, Street, card_rank, card_suit};

pub fn random_action_id(state: &HoldemState, rng: &mut StdRng) -> usize {
    let mask = legal_action_mask(state, state.current_idx);
    let legal: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if legal.is_empty() {
        ACT_CHECK_CALL
    } else {
        legal[rng.random_range(0..legal.len())]
    }
}

pub fn call_station_action_id(state: &HoldemState) -> usize {
    let mask = legal_action_mask(state, state.current_idx);
    if mask[ACT_CHECK_CALL] {
        ACT_CHECK_CALL
    } else {
        mask.iter().position(|&ok| ok).unwrap_or(ACT_CHECK_CALL)
    }
}

/// Chen formula preflop hand strength normalized roughly into `[0.0, 1.0]`.
fn preflop_strength(hole: [u8; 2]) -> f32 {
    let r0 = card_rank(hole[0]).max(card_rank(hole[1]));
    let r1 = card_rank(hole[0]).min(card_rank(hole[1]));
    let suited = card_suit(hole[0]) == card_suit(hole[1]);

    let base = match r0 {
        12 => 10.0, // A
        11 => 8.0,  // K
        10 => 7.0,  // Q
        9 => 6.0,   // J
        _ => (r0 as f32 + 2.0) / 2.0,
    };

    let mut score = if r0 == r1 {
        (base * 2.0).max(5.0)
    } else {
        let mut s = base;
        if suited {
            s += 2.0;
        }
        let gap = r0 - r1 - 1;
        s -= match gap {
            0 => 0.0,
            1 => 1.0,
            2 => 2.0,
            3 => 4.0,
            _ => 5.0,
        };
        if gap <= 1 && r0 < 10 {
            s += 1.0;
        }
        s
    };
    score = (score + 1.0) / 21.0;
    score.clamp(0.05, 1.0)
}

/// Fast Monte Carlo equity estimate vs `num_opps` random hands using our ~20ns bitboard evaluator.
fn postflop_equity(hole: [u8; 2], board: &[u8], num_opps: usize, rollouts: usize, rng: &mut StdRng) -> f32 {
    let mut used = [false; DECK_SIZE];
    used[hole[0] as usize] = true;
    used[hole[1] as usize] = true;
    for &c in board {
        used[c as usize] = true;
    }
    let mut rem: Vec<u8> = (0..DECK_SIZE as u8)
        .filter(|&c| !used[c as usize])
        .collect();
    let opps = num_opps.clamp(1, 5);
    let board_need = 5usize.saturating_sub(board.len());
    let draw_need = board_need + opps * 2;
    if rem.len() < draw_need {
        return 0.5;
    }

    let mut wins = 0.0f32;
    let mut sim_board = [0u8; 5];
    sim_board[..board.len()].copy_from_slice(board);

    for _ in 0..rollouts {
        // Partial Fisher-Yates for only `draw_need` cards
        for i in 0..draw_need {
            let j = rng.random_range(i..rem.len());
            rem.swap(i, j);
        }
        for k in 0..board_need {
            sim_board[board.len() + k] = rem[k];
        }
        let my_score = evaluate_7(hole, &sim_board);
        let mut best_opp = 0u32;
        let mut tied = 0u32;
        for o in 0..opps {
            let base = board_need + o * 2;
            let osc = evaluate_7([rem[base], rem[base + 1]], &sim_board);
            if osc > best_opp {
                best_opp = osc;
                tied = 1;
            } else if osc == best_opp {
                tied += 1;
            }
        }
        if my_score > best_opp {
            wins += 1.0;
        } else if my_score == best_opp {
            wins += 1.0 / ((tied + 1) as f32);
        }
    }
    wins / (rollouts.max(1) as f32)
}

/// Strong fast heuristic bot: Chen preflop ranges + Monte Carlo postflop equity vs pot odds + light bluffing.
pub fn heuristic_action_id(state: &HoldemState, rng: &mut StdRng) -> usize {
    let idx = state.current_idx;
    let mask = legal_action_mask(state, idx);
    let me = &state.players[idx];
    let to_call = state.to_call(idx);
    let pot_odds = to_call as f32 / (state.pot + to_call).max(1) as f32;
    let num_opps = state.in_hand_count().saturating_sub(1).max(1);

    let strength = if state.street == Street::Preflop {
        let base = preflop_strength(me.hole);
        // Slightly tighten in multiway pots, loosen in HU / BTN
        let pos_bonus = if idx == state.button_idx { 0.05 } else { 0.0 };
        let mw_pen = ((num_opps.saturating_sub(1)) as f32) * 0.035;
        (base + pos_bonus - mw_pen).clamp(0.05, 0.99)
    } else {
        postflop_equity(me.hole, &state.board, num_opps, 48, rng)
    };

    let bluff_roll: f32 = rng.random();
    let pick_raise = |preferred: &[usize]| -> Option<usize> {
        preferred.iter().copied().find(|&a| mask[a])
    };

    // Very strong hand: value bet / raise / jam
    if strength >= 0.78 {
        if let Some(a) = pick_raise(&[ACT_BET_100, ACT_BET_66, ACT_ALL_IN, ACT_BET_33]) {
            return a;
        }
        return ACT_CHECK_CALL;
    }

    // Solid hand: bet/raise when checked to or facing small bet, otherwise call
    if strength >= 0.56 {
        if to_call == 0 || (state.num_raises_this_street == 0 && strength >= 0.64) {
            if let Some(a) = pick_raise(&[ACT_BET_66, ACT_BET_33, ACT_BET_100]) {
                return a;
            }
        }
        return ACT_CHECK_CALL;
    }

    // Occasional semi-bluff when checked to
    if to_call == 0 && bluff_roll < 0.14 && strength >= 0.28 {
        if let Some(a) = pick_raise(&[ACT_BET_33, ACT_BET_66]) {
            return a;
        }
    }

    // Facing a bet: compare equity against pot odds with small safety margin
    if to_call > 0 {
        let needed = (pot_odds + 0.04).min(0.60);
        if strength >= needed {
            return ACT_CHECK_CALL;
        }
        // Defend BB lightly vs min-raises
        if state.street == Street::Preflop && idx == state.bb_idx && to_call <= state.big_blind && strength >= 0.30 {
            return ACT_CHECK_CALL;
        }
        if mask[ACT_FOLD] {
            return ACT_FOLD;
        }
    }

    ACT_CHECK_CALL
}
