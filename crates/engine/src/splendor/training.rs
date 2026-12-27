//! Splendor-specific bindings for the generic `SearchState` and `TrainingGame` traits.

use std::collections::BTreeMap;

use rand::prelude::IndexedRandom;
use rand::rngs::StdRng;

use crate::base::RuleError;
use crate::gumbel_mcts::SearchState;
use crate::splendor::SplendorMatch;
use crate::splendor::bots::{heuristic_action_id, heuristic_mcts_action_id, strong_heuristic_action_id};
use crate::splendor::encoding::{
    ACTION_DIM, ACTION_PASS, AUX_DIM, IDENTITY_PERM, MAX_PLAYERS, OBS_DIM, apply_action_id,
    determinize_by_idx, encode_observation_by_idx, permute_action_id, random_color_perm,
    terminal_values,
};
use crate::splendor::models::SplendorState;
use crate::training::TrainingGame;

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

    fn legal_actions(&self) -> Vec<usize> {
        let mask = self.legal_mask_with_perm(self.current_idx, &IDENTITY_PERM);
        (0..ACTION_DIM).filter(|&a| mask[a]).collect()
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
    ((my_score - best_opp) / 15.0).clamp(-1.0, 1.0)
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
        let players: Vec<String> = (0..num_players).map(|i| format!("p{i}")).collect();
        SplendorMatch::setup(&players, Some(deal_seed), &BTreeMap::new())
            .expect("valid Splendor setup")
            .state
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
