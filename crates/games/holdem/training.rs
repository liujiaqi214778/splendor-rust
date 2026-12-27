//! `RnadGame` implementation binding No-Limit Texas Hold'em (2–10P) to `crates/engine/rnad.rs`.

use rand::rngs::StdRng;

use boardgame_engine::{RnadGame, RuleError};

use crate::bots::{call_station_action_id, heuristic_action_id, random_action_id};
use crate::encoding::{ACTION_DIM, OBS_DIM, apply_action_id, encode_observation, hand_rewards_bb, legal_action_mask};
use crate::models::{DEFAULT_SMALL_BLIND, DEFAULT_STARTING_CHIPS, HoldemState, MAX_PLAYERS};
use crate::rules::create_initial_state;

pub struct HoldemRnadGame;

impl RnadGame for HoldemRnadGame {
    type State = HoldemState;

    const OBS_DIM: usize = OBS_DIM;
    const ACTION_DIM: usize = ACTION_DIM;
    const MAX_PLAYERS: usize = MAX_PLAYERS;
    const MAX_STEPS_PER_EPISODE: u32 = 80;

    fn new_episode(num_players: usize, deal_seed: u64) -> Self::State {
        let names: Vec<String> = (0..num_players).map(|i| format!("P{i}")).collect();
        // 100 BB single-hand cash-style episode for clean zero-sum EV in BB
        create_initial_state(
            &names,
            DEFAULT_STARTING_CHIPS,
            DEFAULT_SMALL_BLIND,
            1,
            true,
            deal_seed,
        )
    }

    fn num_players(state: &Self::State) -> usize {
        state.players.len()
    }

    fn current_player_idx(state: &Self::State) -> usize {
        state.current_idx
    }

    fn is_over(state: &Self::State) -> bool {
        state.is_over
    }

    fn encode_obs(state: &Self::State) -> Vec<f32> {
        encode_observation(state, state.current_idx)
    }

    fn legal_mask(state: &Self::State) -> Vec<bool> {
        legal_action_mask(state, state.current_idx)
    }

    fn step_action(state: &mut Self::State, action_id: usize) -> Result<(), RuleError> {
        apply_action_id(state, action_id)
    }

    fn terminal_rewards(state: &Self::State) -> Vec<f32> {
        hand_rewards_bb(state)
    }

    fn validate_opponent(name: &str) -> Result<(), String> {
        match name.to_lowercase().as_str() {
            "random" | "call" | "call_station" | "heuristic" | "external" => Ok(()),
            other => Err(format!(
                "unknown Hold'em opponent '{other}' (expected random|call|heuristic|external)"
            )),
        }
    }

    fn builtin_action(state: &Self::State, opponent: &str, rng: &mut StdRng) -> usize {
        match opponent {
            "random" => random_action_id(state, rng),
            "call" | "call_station" => call_station_action_id(state),
            _ => heuristic_action_id(state, rng),
        }
    }
}
