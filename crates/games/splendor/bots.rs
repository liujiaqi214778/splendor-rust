//! Splendor built-in non-neural bots and benchmark baselines:
//! - `heuristic_action_id`: fast 0-ply rule heuristic
//! - `strong_heuristic_action_id`: 1-ply lookahead tactical heuristic
//! - `heuristic_mcts_action_id`: multi-ply Determinized PUCT MCTS guided by `eval_player_potential`

use rand::RngCore;
use serde_json::Value;

use boardgame_engine::mcts::{MctsConfig, run_determinized_mcts};
use boardgame_engine::{LeafValue, NeuralState, RuleError, relative_seat_values};
use crate::encoding::{
    ACTION_BUY_RESERVED_START, ACTION_CHOOSE_NOBLE_START, ACTION_DIM, ACTION_DISCARD_COLOR_START,
    ACTION_DISCARD_GOLD, ACTION_PASS, ACTION_RESERVE_BLIND_START, ACTION_TAKE_1_START,
    ACTION_TAKE_2_DIFF_START, ACTION_TAKE_2_SAME_START, ACTION_TAKE_3_DIFF_START, IDENTITY_PERM,
    MAX_PLAYERS, PAIRS, TRIPLES, action_id_to_json, apply_action_id, determinize_by_idx,
    terminal_values,
};
use crate::models::{Card, MAX_TOKENS, NUM_COLORS, PlayerState, SplendorState, TurnPhase};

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
                    let metric = dist as f64
                        - card.points as f64 * pt_w
                        - noble_w[card.bonus as usize] as f64 * 0.3
                        - bias;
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
                    if target_sf[c] > 0 {
                        s += 80;
                    }
                    s += noble_w[c] * 8;
                }
                if my_tokens + cols.len() as i64 > MAX_TOKENS as i64 {
                    s -= 90;
                }
                s
            };

            (0..ACTION_DIM)
                .filter(|&a| mask[a])
                .max_by_key(|&a| match a {
                    0..=11 => {
                        let c = &state.board[a / 4][a % 4];
                        1000 + c.points as i64 * 120 + noble_w[c.bonus as usize] * 35 + ((a / 4) as i64 + 1) * 12
                    }
                    12..=14 => {
                        let c = &me.reserved[a - ACTION_BUY_RESERVED_START].card;
                        1000 + c.points as i64 * 120 + noble_w[c.bonus as usize] * 35 + 15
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

/// 1-ply lookahead tactical heuristic benchmark opponent.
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
        let mut next = *state;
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

/// Heuristic leaf evaluation mapped to zero-mean per-seat values in `[-1, 1]`.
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
    let cfg = MctsConfig {
        num_simulations: num_sims,
        num_determinizations: if num_sims >= 32 { 2 } else { 1 },
        c_puct: 1.4,
        prior_temp: 1.0,
        fpu_reduction: 0.2,
    };

    let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
    if legal.len() <= 1 {
        return legal.first().copied().unwrap_or(ACTION_PASS);
    }

    struct HeurState(SplendorState);
    impl NeuralState for HeurState {
        fn game_name(&self) -> &'static str { "Splendor" }
        fn obs_dim(&self) -> usize { MAX_PLAYERS + ACTION_DIM }
        fn action_dim(&self) -> usize { ACTION_DIM }
        fn num_players(&self) -> usize { self.0.players.len() }
        fn current_player_idx(&self) -> usize { self.0.current_idx }
        fn is_over(&self) -> bool { self.0.is_over }
        fn encode_obs(&self) -> Vec<f32> {
            let mut out = vec![-10.0f32; MAX_PLAYERS + ACTION_DIM];
            let vals = heuristic_leaf_values(&self.0);
            let rel = relative_seat_values::<MAX_PLAYERS>(&vals, self.0.current_idx);
            out[..MAX_PLAYERS].copy_from_slice(&rel);

            let mask = self.0.legal_mask_with_perm(self.0.current_idx, &IDENTITY_PERM);
            let actor = self.0.current_idx;
            for a in 0..ACTION_DIM {
                if !mask[a] {
                    continue;
                }
                let mut next = self.0;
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
        fn clone_state(&self) -> Box<dyn NeuralState> { Box::new(Self(self.0)) }
    }

    let hs = HeurState(*state);
    run_determinized_mcts(&hs, &cfg, rng, |packed, _mask| {
        let vals = packed[..MAX_PLAYERS].to_vec();
        let logits = packed[MAX_PLAYERS..MAX_PLAYERS + ACTION_DIM].to_vec();
        (logits, LeafValue::PerSeat(vals))
    })
}

pub fn eval_player_potential(state: &SplendorState, p: &PlayerState) -> f32 {
    let card_threat = |c: &Card, pt_w: f32, base: f32| -> f32 {
        let dist: u32 = (0..NUM_COLORS)
            .map(|col| c.cost[col].saturating_sub(p.bonuses[col]).saturating_sub(p.gems[col]) as u32)
            .sum();
        let eff = dist.saturating_sub(p.gold as u32);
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
                .map(|c| n.cost[c].saturating_sub(p.bonuses[c]) as u32)
                .sum();
            if short <= 5 { ((6 - short) as f32).powi(2) * 0.08 } else { 0.0 }
        })
        .sum();

    let win_f = state.winning_score as f32;
    let score_w = if p.score as u32 + 4 >= state.winning_score { 2.6 } else { 1.8 };
    let win_bonus = if p.score as u32 >= state.winning_score {
        6.0 + (p.score as f32 - win_f) * 2.0
    } else {
        0.0
    };

    p.score as f32 * score_w
        + win_bonus
        + p.bonuses.iter().map(|&x| x as u32).sum::<u32>() as f32 * 1.15
        + p.gems.iter().map(|&x| x as u32).sum::<u32>() as f32 * 0.22
        + p.gold as f32 * 0.42
        + top1 * 0.55
        + top2 * 0.20
        + noble_prog
}
