//! Splendor-specific bindings for the generic `SearchState` and `TrainingGame` traits.

use rand::prelude::IndexedRandom;
use rand::rngs::StdRng;

use boardgame_engine::{RuleError, SearchState, TrainingGame};
use crate::bots::{heuristic_action_id, heuristic_mcts_action_id, strong_heuristic_action_id};
use crate::encoding::{
    ACTION_DIM, ACTION_PASS, AUX_DIM, IDENTITY_PERM, MAX_PLAYERS, OBS_DIM, apply_action_id,
    determinize_by_idx, encode_observation_by_idx, encode_observation_by_idx_into,
    permute_action_id, random_color_perm, terminal_values,
};
use crate::models::{DEFAULT_WINNING_SCORE, SplendorState};

const HEURISTIC_MCTS_SIMS: usize = 128;

impl SearchState for SplendorState {
    fn num_players(&self) -> usize { self.players.len() }
    fn current_player_idx(&self) -> usize { self.current_idx }
    fn is_over(&self) -> bool { self.is_over }
    fn round_num(&self) -> u32 { self.round_num }
    fn action_dim(&self) -> usize { ACTION_DIM }
    fn fallback_action_id(&self) -> usize { ACTION_PASS }

    fn encode_obs(&self) -> Vec<f32> {
        encode_observation_by_idx(self, self.current_idx, &IDENTITY_PERM).to_vec()
    }

    fn encode_obs_into(&self, out: &mut [f32]) {
        encode_observation_by_idx_into(self, self.current_idx, &IDENTITY_PERM, out);
    }

    fn legal_actions(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(32);
        self.fill_legal_actions(&mut out);
        out
    }

    fn fill_legal_actions(&self, out: &mut Vec<usize>) {
        out.clear();
        let mask = self.legal_mask_with_perm(self.current_idx, &IDENTITY_PERM);
        for (a, &ok) in mask.iter().enumerate() {
            if ok {
                out.push(a);
            }
        }
    }

    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
        apply_action_id(self, action_id)
    }

    fn terminal_values(&self) -> Vec<f32> {
        terminal_values(self)
    }

    fn determinize(&self, viewer_idx: usize, rng: &mut StdRng) -> Self {
        determinize_by_idx(self, viewer_idx, rng)
    }
}

fn score_margin(state: &SplendorState, seat: usize) -> f32 {
    let my_score = state.players[seat].score as f32;
    let best_opp = state
        .players
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != seat)
        .map(|(_, p)| p.score)
        .max()
        .unwrap_or(0) as f32;
    ((my_score - best_opp) / DEFAULT_WINNING_SCORE as f32).clamp(-1.0, 1.0)
}

/// Plugs Splendor into the generic `GumbelSelfPlayEngine` & `BatchedEvalEngine`.
pub struct SplendorTrainingGame;

impl TrainingGame for SplendorTrainingGame {
    type State = SplendorState;

    const OBS_DIM: usize = OBS_DIM;
    const ACTION_DIM: usize = ACTION_DIM;
    const AUX_DIM: usize = AUX_DIM;
    const MAX_PLAYERS: usize = MAX_PLAYERS;
    const MAX_STEPS_PER_GAME: u32 = 340;

    fn new_state(num_players: usize, deal_seed: u64) -> Self::State {
        SplendorState::new_for_training(num_players, deal_seed)
    }

    fn encode_augmented_sample(
        state: &Self::State,
        seat: usize,
        improved_pi: &[f32],
        augment: bool,
        rng: &mut StdRng,
    ) -> (Vec<f32>, Vec<bool>, Vec<f32>) {
        let perm = if augment {
            random_color_perm(rng)
        } else {
            IDENTITY_PERM
        };
        let obs = encode_observation_by_idx(state, seat, &perm).to_vec();
        let mask = state.legal_mask_with_perm(seat, &perm).to_vec();
        let mut pi_perm = vec![0.0f32; ACTION_DIM];
        for (a, &p) in improved_pi.iter().enumerate() {
            if p > 0.0 {
                pi_perm[permute_action_id(a, &perm)] = p;
            }
        }
        (obs, mask, pi_perm)
    }

    fn aux_targets(final_state: &Self::State, seat: usize, move_round: u32) -> Vec<f32> {
        let final_round = final_state.round_num.max(1);
        vec![
            score_margin(final_state, seat),
            (final_round.saturating_sub(move_round) as f32 / 30.0).min(1.0),
        ]
    }

    fn validate_opponent(name: &str) -> Result<(), String> {
        match name.to_lowercase().as_str() {
            "external" | "random" | "heuristic" | "strong" | "heuristic_mcts" => Ok(()),
            other => Err(format!(
                "unknown Splendor opponent '{other}' (expected external|random|heuristic|strong|heuristic_mcts)"
            )),
        }
    }

    fn builtin_action(state: &Self::State, opponent: &str, rng: &mut StdRng) -> usize {
        match opponent {
            "heuristic" => heuristic_action_id(state),
            "strong" => strong_heuristic_action_id(state),
            "heuristic_mcts" => heuristic_mcts_action_id(state, HEURISTIC_MCTS_SIMS, rng),
            _ => {
                let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
                let legals: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
                *legals.choose(rng).unwrap_or(&ACTION_PASS)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use boardgame_engine::{GumbelConfig, GumbelSelfPlayEngine, MAX_SEATS};

    #[test]
    fn step_packed_into_matches_step_bit_for_bit() {
        let num_envs = 4;
        let num_players = 2;
        let cfg = GumbelConfig {
            num_sims: 4,
            max_considered: 4,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: true,
            gumbel_decay_round: Some(12),
            gumbel_late_scale: 0.25,
        };

        let mut eng_ref =
            GumbelSelfPlayEngine::<SplendorTrainingGame>::new(num_envs, num_players, cfg, true, 12345)
                .expect("ref engine");
        let mut eng_packed =
            GumbelSelfPlayEngine::<SplendorTrainingGame>::new(num_envs, num_players, cfg, true, 12345)
                .expect("packed engine");

        let mut obs_buf = vec![0.0f32; num_envs * OBS_DIM];
        eng_packed.write_current_obs_into(&mut obs_buf).unwrap();
        assert_eq!(obs_buf, eng_ref.current_obs_flat());

        let eval_stride = ACTION_DIM + MAX_SEATS;
        for step_i in 0..40 {
            let mut logits = vec![0.0f32; num_envs * ACTION_DIM];
            let mut values = vec![0.0f32; num_envs * MAX_SEATS];
            let mut packed = vec![0.0f32; num_envs * eval_stride];

            for e in 0..num_envs {
                for a in 0..ACTION_DIM {
                    let v = (((step_i * 31 + e * 7 + a * 13) % 97) as f32 - 48.0) * 0.05;
                    logits[e * ACTION_DIM + a] = v;
                    packed[e * eval_stride + a] = v;
                }
                for s in 0..MAX_SEATS {
                    let v = if s < num_players {
                        ((((step_i + e + s) % 11) as f32) - 5.0) * 0.15
                    } else {
                        0.0
                    };
                    values[e * MAX_SEATS + s] = v;
                    packed[e * eval_stride + ACTION_DIM + s] = v;
                }
            }

            let b_ref = eng_ref.step(&logits, &values).unwrap();
            let b_packed = eng_packed.step_packed_into(&packed, &mut obs_buf).unwrap();

            assert_eq!(obs_buf, eng_ref.current_obs_flat());
            assert_eq!(b_packed.num_samples, b_ref.num_samples);
            assert_eq!(b_packed.completed_games, b_ref.completed_games);
            assert_eq!(b_packed.completed_rounds_sum, b_ref.completed_rounds_sum);
            assert_eq!(b_packed.obs, b_ref.obs);
            assert_eq!(b_packed.mask, b_ref.mask);
            assert_eq!(b_packed.pi, b_ref.pi);
            assert_eq!(b_packed.val, b_ref.val);
            assert_eq!(b_packed.aux, b_ref.aux);
        }
    }

    #[test]
    fn step_packed_into_f16_matches_quantized_reference() {
        let num_envs = 8;
        let num_players = 2;
        let cfg = GumbelConfig {
            num_sims: 8,
            max_considered: 4,
            ..GumbelConfig::default()
        };
        let mut eng_f32 = GumbelSelfPlayEngine::<SplendorTrainingGame>::new(
            num_envs, num_players, cfg, true, 12345,
        )
        .unwrap();
        let mut eng_f16 = GumbelSelfPlayEngine::<SplendorTrainingGame>::new(
            num_envs, num_players, cfg, true, 12345,
        )
        .unwrap();

        let mut obs_f32 = vec![0.0f32; num_envs * OBS_DIM];
        let mut obs_f16 = vec![0u16; num_envs * OBS_DIM];
        eng_f32.write_current_obs_into(&mut obs_f32).unwrap();
        eng_f16.write_current_obs_into_f16(&mut obs_f16).unwrap();
        for (&bits, &v) in obs_f16.iter().zip(&obs_f32) {
            assert_eq!(bits, half::f16::from_f32(v).to_bits());
        }

        let eval_stride = ACTION_DIM + MAX_SEATS;
        for step_i in 0..40 {
            let mut packed_f32 = vec![0.0f32; num_envs * eval_stride];
            let mut packed_f16 = vec![0u16; num_envs * eval_stride];
            for e in 0..num_envs {
                for a in 0..ACTION_DIM {
                    let raw = (((step_i * 31 + e * 7 + a * 13) % 97) as f32 - 48.0) * 0.05;
                    let q = half::f16::from_f32(raw);
                    packed_f16[e * eval_stride + a] = q.to_bits();
                    packed_f32[e * eval_stride + a] = q.to_f32();
                }
                for s in 0..MAX_SEATS {
                    let raw = if s < num_players {
                        ((((step_i + e + s) % 11) as f32) - 5.0) * 0.15
                    } else {
                        0.0
                    };
                    let q = half::f16::from_f32(raw);
                    packed_f16[e * eval_stride + ACTION_DIM + s] = q.to_bits();
                    packed_f32[e * eval_stride + ACTION_DIM + s] = q.to_f32();
                }
            }

            let b_ref = eng_f32.step_packed_into(&packed_f32, &mut obs_f32).unwrap();
            let b_f16 = eng_f16.step_packed_into_f16(&packed_f16, &mut obs_f16).unwrap();

            for (&bits, &v) in obs_f16.iter().zip(&obs_f32) {
                assert_eq!(bits, half::f16::from_f32(v).to_bits());
            }
            assert_eq!(b_f16.num_samples, b_ref.num_samples);
            assert_eq!(b_f16.completed_games, b_ref.completed_games);
            assert_eq!(b_f16.completed_rounds_sum, b_ref.completed_rounds_sum);
            assert_eq!(b_f16.obs, b_ref.obs);
            assert_eq!(b_f16.mask, b_ref.mask);
            assert_eq!(b_f16.pi, b_ref.pi);
            assert_eq!(b_f16.val, b_ref.val);
            assert_eq!(b_f16.aux, b_ref.aux);
        }
    }
}
