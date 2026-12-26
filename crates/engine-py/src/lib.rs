//! High-throughput PyO3 + Rayon vectorized Splendor environment for BC warm-start,
//! Maskable PPO self-play with PFSP opponent pools, and fast benchmark evaluation.
//!
//! Directly links `boardgame-engine` (zero rule drift between training and server deployment).

use std::collections::BTreeMap;

use boardgame_engine::splendor::SplendorMatch;
use boardgame_engine::splendor::ai::{
    ACTION_DIM, AUX_DIM, IDENTITY_PERM, OBS_DIM, apply_action_id, encode_observation_with_perm,
    heuristic_action_id, invert_perm, legal_action_mask_with_perm, permute_action_id,
    random_color_perm, strong_heuristic_action_id, terminal_values,
};
use boardgame_engine::splendor::models::{NUM_COLORS, PlayerState, SplendorState};
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use rand::prelude::IndexedRandom;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

const MAX_STEPS_PER_GAME: u32 = 220;

/// Opponent driver for non-hero seats in `SplendorVecEnv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpponentKind {
    /// Controlled externally by Python (e.g. frozen historical checkpoint from PFSP pool).
    External = 0,
    /// Built-in 0-ply rule heuristic (`heuristic_action_id`), executed inside Rust.
    Heuristic = 1,
    /// Built-in 1-ply lookahead heuristic (`strong_heuristic_action_id`), executed inside Rust.
    StrongHeuristic = 2,
    /// Uniform random legal move, executed inside Rust.
    Random = 3,
}

impl OpponentKind {
    fn from_u8(code: u8) -> Self {
        match code {
            0 => Self::External,
            1 => Self::Heuristic,
            2 => Self::StrongHeuristic,
            _ => Self::Random,
        }
    }
}

/// Potential function for optional annealed dense reward shaping (Ng et al. 1999 PBRS).
/// Potential-based shaping `gamma * Phi(s') - Phi(s)` preserves optimal policy while
/// giving early PPO dense credit assignment for building gem engines and scoring cards.
fn hero_potential(state: &SplendorState, hero_id: &str) -> f32 {
    let Some(me) = state.players.get(hero_id) else {
        return 0.0;
    };
    let my_val = single_potential(state, me);
    let opp_val = state
        .player_order
        .iter()
        .filter(|pid| pid.as_str() != hero_id)
        .filter_map(|pid| state.players.get(pid).map(|p| single_potential(state, p)))
        .fold(0.0f32, f32::max);
    (my_val - 0.5 * opp_val) / 25.0
}

#[inline]
fn single_potential(state: &SplendorState, p: &PlayerState) -> f32 {
    let bonuses: u32 = p.bonuses.iter().sum();
    let gems: u32 = p.gems.iter().sum();
    let mut noble_prog = 0.0f32;
    for n in &state.nobles {
        let mut short = 0u32;
        for c in 0..NUM_COLORS {
            short += n.cost[c].saturating_sub(p.bonuses[c]);
        }
        if short <= 4 {
            noble_prog += (5 - short) as f32 * 0.15;
        }
    }
    (p.score as f32) * 1.25
        + (bonuses as f32) * 0.55
        + (gems as f32) * 0.08
        + (p.gold as f32) * 0.18
        + noble_prog
}

fn pick_builtin_action(state: &SplendorState, kind: OpponentKind, rng: &mut StdRng) -> usize {
    match kind {
        OpponentKind::Heuristic => heuristic_action_id(state),
        OpponentKind::StrongHeuristic => strong_heuristic_action_id(state),
        OpponentKind::Random | OpponentKind::External => {
            let actor = state.current_player_id().unwrap_or("");
            let mask = legal_action_mask_with_perm(state, actor, &IDENTITY_PERM);
            let legals: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
            *legals.choose(rng).unwrap_or(&60)
        }
    }
}

struct EnvSlot {
    state: SplendorState,
    num_players: usize,
    hero_seat: usize,
    opponent_kind: OpponentKind,
    perm: [usize; NUM_COLORS],
    inv_perm: [usize; NUM_COLORS],
    color_augment: bool,
    step_count: u32,
    hero_turns: u32,
    prev_potential: f32,
    rng: StdRng,
    /// Accumulated pending shaping reward for the hero since the hero's last action.
    pending_shaping: f32,
}

impl EnvSlot {
    fn new(
        num_players: usize,
        opponent_kind: OpponentKind,
        color_augment: bool,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut slot = Self {
            state: make_fresh_state(num_players, &mut rng),
            num_players,
            hero_seat: 0,
            opponent_kind,
            perm: IDENTITY_PERM,
            inv_perm: IDENTITY_PERM,
            color_augment,
            step_count: 0,
            hero_turns: 0,
            prev_potential: 0.0,
            rng,
            pending_shaping: 0.0,
        };
        slot.reset_inner(opponent_kind);
        slot
    }

    fn reset_inner(&mut self, opponent_kind: OpponentKind) {
        self.opponent_kind = opponent_kind;
        self.state = make_fresh_state(self.num_players, &mut self.rng);
        self.hero_seat = self.rng.random_range(0..self.num_players);
        self.perm = if self.color_augment {
            random_color_perm(&mut self.rng)
        } else {
            IDENTITY_PERM
        };
        self.inv_perm = invert_perm(&self.perm);
        self.step_count = 0;
        self.hero_turns = 0;
        self.pending_shaping = 0.0;

        // Advance any built-in opponent turns before the first decision needed from Python
        self.advance_builtin_opponents(0.0);
        let hero_id = self.hero_id().to_string();
        self.prev_potential = hero_potential(&self.state, &hero_id);
    }

    #[inline]
    fn hero_id(&self) -> &str {
        &self.state.player_order[self.hero_seat]
    }

    #[inline]
    fn is_hero_turn(&self) -> bool {
        !self.state.is_over && self.state.current_idx == self.hero_seat
    }

    /// Advance consecutive built-in opponent moves until either game ends or an external/hero seat acts.
    fn advance_builtin_opponents(&mut self, shaping_coef: f32) {
        if self.opponent_kind == OpponentKind::External {
            return;
        }
        while !self.state.is_over
            && self.state.current_idx != self.hero_seat
            && self.step_count < MAX_STEPS_PER_GAME
        {
            let act = pick_builtin_action(&self.state, self.opponent_kind, &mut self.rng);
            if apply_action_id(&mut self.state, act).is_err() {
                break;
            }
            self.step_count += 1;
        }
        if shaping_coef > 0.0 && !self.state.is_over {
            let hero_id = self.hero_id().to_string();
            let pot = hero_potential(&self.state, &hero_id);
            self.pending_shaping += shaping_coef * (pot - self.prev_potential);
            self.prev_potential = pot;
        }
    }

    fn current_obs_and_mask(&self) -> ([f32; OBS_DIM], [bool; ACTION_DIM]) {
        let actor = self.state.current_player_id().unwrap_or("");
        let obs = encode_observation_with_perm(&self.state, actor, &self.perm);
        let mask = legal_action_mask_with_perm(&self.state, actor, &self.perm);
        (obs, mask)
    }

    /// Apply one permuted action from the current actor (hero or external opponent),
    /// auto-advance any built-in opponents, and auto-reset if episode terminates.
    ///
    /// Returns: `(hero_reward, done, terminal_hero_outcome, terminal_score_margin, episode_rounds, acted_was_hero)`.
    fn step_action(
        &mut self,
        permuted_action: usize,
        shaping_coef: f32,
        next_opponent_if_done: OpponentKind,
    ) -> (f32, bool, f32, f32, u32, bool) {
        let acted_was_hero = self.state.current_idx == self.hero_seat;
        // Map permuted action back into real engine color space via inv_perm
        let real_action = permute_action_id(permuted_action, &self.inv_perm);

        if apply_action_id(&mut self.state, real_action).is_err() {
            // Defensive fallback to first legal move (should never occur with masked sampling)
            let actor = self.state.current_player_id().unwrap_or("").to_string();
            let mask = legal_action_mask_with_perm(&self.state, &actor, &IDENTITY_PERM);
            if let Some(fallback) = (0..ACTION_DIM).find(|&a| mask[a]) {
                let _ = apply_action_id(&mut self.state, fallback);
            }
        }
        self.step_count += 1;
        if acted_was_hero {
            self.hero_turns += 1;
        }

        // Update PBRS potential after this step
        if shaping_coef > 0.0 && !self.state.is_over {
            let hero_id = self.hero_id().to_string();
            let pot = hero_potential(&self.state, &hero_id);
            self.pending_shaping += shaping_coef * (pot - self.prev_potential);
            self.prev_potential = pot;
        }

        // Auto-advance any built-in opponent moves immediately
        self.advance_builtin_opponents(shaping_coef);

        let truncated = !self.state.is_over && self.step_count >= MAX_STEPS_PER_GAME;
        if self.state.is_over || truncated {
            let hero_id = self.hero_id().to_string();
            let hero_score = self.state.players[&hero_id].score as f32;
            let best_opp_score = self
                .state
                .player_order
                .iter()
                .filter(|pid| pid.as_str() != hero_id)
                .map(|pid| self.state.players[pid].score)
                .max()
                .unwrap_or(0) as f32;
            let margin = ((hero_score - best_opp_score) / 15.0).clamp(-1.0, 1.0);
            let outcome = if truncated {
                // Break timeout ties gently by score margin, penalized slightly to discourage stalling
                if hero_score > best_opp_score {
                    0.3
                } else if hero_score < best_opp_score {
                    -0.5
                } else {
                    -0.2
                }
            } else {
                terminal_values(&self.state)[self.hero_seat]
            };
            // Tiny speed bonus on wins encourages decisive 20-26 round finishes over slow stalls
            let speed_bonus = if outcome > 0.5 {
                0.04 * (1.0 - (self.state.round_num as f32 / 50.0).min(1.0))
            } else {
                0.0
            };
            let total_reward = outcome + speed_bonus + self.pending_shaping;
            let rounds = self.state.round_num;

            self.reset_inner(next_opponent_if_done);
            return (total_reward, true, outcome, margin, rounds, acted_was_hero);
        }

        // Non-terminal: flush shaping reward only when returning control to hero
        let reward = if self.is_hero_turn() {
            let r = self.pending_shaping;
            self.pending_shaping = 0.0;
            r
        } else {
            0.0
        };
        (reward, false, 0.0, 0.0, self.state.round_num, acted_was_hero)
    }
}

fn make_fresh_state(num_players: usize, rng: &mut StdRng) -> SplendorState {
    let players: Vec<String> = (0..num_players).map(|i| format!("p{i}")).collect();
    let seed = rng.random::<u64>();
    SplendorMatch::setup(&players, Some(seed), &BTreeMap::new())
        .expect("valid Splendor setup")
        .state
}

/// Vectorized Rayon-parallel Splendor environment supporting mixed opponent pools
/// (frozen external neural checkpoints + Rust built-in heuristics) with automatic
/// 5! color-permutation symmetry augmentation.
#[pyclass]
pub struct SplendorVecEnv {
    envs: Vec<EnvSlot>,
    num_players: usize,
    shaping_coef: f32,
}

#[pymethods]
impl SplendorVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, opponent_kinds, num_players=2, seed=42, color_augment=true, shaping_coef=0.15))]
    fn new(
        num_envs: usize,
        opponent_kinds: Vec<u8>,
        num_players: usize,
        seed: u64,
        color_augment: bool,
        shaping_coef: f32,
    ) -> PyResult<Self> {
        if !(2..=4).contains(&num_players) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "num_players must be 2, 3, or 4",
            ));
        }
        if opponent_kinds.len() != num_envs {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "opponent_kinds length must equal num_envs",
            ));
        }

        let envs: Vec<EnvSlot> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                EnvSlot::new(
                    num_players,
                    OpponentKind::from_u8(opponent_kinds[i]),
                    color_augment,
                    seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
            })
            .collect();

        Ok(Self {
            envs,
            num_players,
            shaping_coef,
        })
    }

    fn set_shaping_coef(&mut self, coef: f32) {
        self.shaping_coef = coef;
    }

    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Observe current active actor in each env:
    /// returns `(obs [N, 541], mask [N, 72], is_hero_turn [N])`.
    fn observe<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
    ) {
        let n = self.envs.len();
        let (obs_flat, mask_flat, hero_flags) = py.allow_threads(|| {
            let results: Vec<([f32; OBS_DIM], [bool; ACTION_DIM], bool)> = self
                .envs
                .par_iter()
                .map(|e| {
                    let (o, m) = e.current_obs_and_mask();
                    (o, m, e.is_hero_turn())
                })
                .collect();

            let mut obs_flat = Vec::with_capacity(n * OBS_DIM);
            let mut mask_flat = Vec::with_capacity(n * ACTION_DIM);
            let mut hero_flags = Vec::with_capacity(n);
            for (o, m, h) in results {
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&m);
                hero_flags.push(h);
            }
            (obs_flat, mask_flat, hero_flags)
        });

        let obs_arr = Array2::from_shape_vec((n, OBS_DIM), obs_flat)
            .unwrap()
            .into_pyarray(py);
        let mask_arr = Array2::from_shape_vec((n, ACTION_DIM), mask_flat)
            .unwrap()
            .into_pyarray(py);
        let hero_arr = Array1::from_vec(hero_flags).into_pyarray(py);
        (obs_arr, mask_arr, hero_arr)
    }

    /// Step all `N` environments in parallel with `actions [N]` (in permuted space) and
    /// `next_opponent_kinds [N]` (used when an env finishes an episode and auto-resets).
    ///
    /// Returns:
    /// `(obs, mask, is_hero_turn, hero_rewards, dones, outcomes, margins, rounds, acted_was_hero)`.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
        next_opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let act_slice = actions.as_slice()?;
        let opp_slice = next_opponent_kinds.as_slice()?;
        let n = self.envs.len();
        if act_slice.len() != n || opp_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "actions and next_opponent_kinds must have length num_envs",
            ));
        }

        let shaping = self.shaping_coef;
        let (
            obs_flat,
            mask_flat,
            hero_flags,
            rewards,
            dones,
            outcomes,
            margins,
            rounds,
            acted_hero,
        ) = py.allow_threads(|| {
            let results: Vec<(
                [f32; OBS_DIM],
                [bool; ACTION_DIM],
                bool,
                f32,
                bool,
                f32,
                f32,
                u32,
                bool,
            )> = self
                .envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let act = act_slice[i].clamp(0, (ACTION_DIM - 1) as i64) as usize;
                    let next_opp = OpponentKind::from_u8(opp_slice[i]);
                    let (rew, done, outcome, margin, rnd, was_hero) =
                        env.step_action(act, shaping, next_opp);
                    let (o, m) = env.current_obs_and_mask();
                    (o, m, env.is_hero_turn(), rew, done, outcome, margin, rnd, was_hero)
                })
                .collect();

            let mut obs_flat = Vec::with_capacity(n * OBS_DIM);
            let mut mask_flat = Vec::with_capacity(n * ACTION_DIM);
            let mut hero_flags = Vec::with_capacity(n);
            let mut rewards = Vec::with_capacity(n);
            let mut dones = Vec::with_capacity(n);
            let mut outcomes = Vec::with_capacity(n);
            let mut margins = Vec::with_capacity(n);
            let mut rounds = Vec::with_capacity(n);
            let mut acted_hero = Vec::with_capacity(n);

            for (o, m, hf, r, d, out, mg, rnd, ah) in results {
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&m);
                hero_flags.push(hf);
                rewards.push(r);
                dones.push(d);
                outcomes.push(out);
                margins.push(mg);
                rounds.push(rnd);
                acted_hero.push(ah);
            }
            (
                obs_flat, mask_flat, hero_flags, rewards, dones, outcomes, margins, rounds,
                acted_hero,
            )
        });

        Ok((
            Array2::from_shape_vec((n, OBS_DIM), obs_flat)
                .unwrap()
                .into_pyarray(py),
            Array2::from_shape_vec((n, ACTION_DIM), mask_flat)
                .unwrap()
                .into_pyarray(py),
            Array1::from_vec(hero_flags).into_pyarray(py),
            Array1::from_vec(rewards).into_pyarray(py),
            Array1::from_vec(dones).into_pyarray(py),
            Array1::from_vec(outcomes).into_pyarray(py),
            Array1::from_vec(margins).into_pyarray(py),
            Array1::from_vec(rounds).into_pyarray(py),
            Array1::from_vec(acted_hero).into_pyarray(py),
        ))
    }

    /// Selectively step ONLY the environments listed in `indices` (used to batch-advance
    /// external PFSP opponent turns without touching envs already waiting on Hero).
    fn step_indices<'py>(
        &mut self,
        py: Python<'py>,
        indices: PyReadonlyArray1<'py, u64>,
        actions: PyReadonlyArray1<'py, i64>,
        next_opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<u32>>,
    )> {
        let idx_slice = indices.as_slice()?;
        let act_slice = actions.as_slice()?;
        let opp_slice = next_opponent_kinds.as_slice()?;
        let m = idx_slice.len();
        if act_slice.len() != m || opp_slice.len() != m {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "indices, actions, and next_opponent_kinds must have equal length",
            ));
        }

        let num_envs = self.envs.len();
        for &id in idx_slice {
            if (id as usize) >= num_envs {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "env index out of bounds",
                ));
            }
        }

        let shaping = self.shaping_coef;
        let (obs_flat, mask_flat, hero_flags, rewards, dones, outcomes, margins, rounds) =
            py.allow_threads(|| {
                let mut obs_flat = Vec::with_capacity(m * OBS_DIM);
                let mut mask_flat = Vec::with_capacity(m * ACTION_DIM);
                let mut hero_flags = Vec::with_capacity(m);
                let mut rewards = Vec::with_capacity(m);
                let mut dones = Vec::with_capacity(m);
                let mut outcomes = Vec::with_capacity(m);
                let mut margins = Vec::with_capacity(m);
                let mut rounds = Vec::with_capacity(m);

                for k in 0..m {
                    let env = &mut self.envs[idx_slice[k] as usize];
                    let act = act_slice[k].clamp(0, (ACTION_DIM - 1) as i64) as usize;
                    let next_opp = OpponentKind::from_u8(opp_slice[k]);
                    let (rew, done, outcome, margin, rnd, _was_hero) =
                        env.step_action(act, shaping, next_opp);
                    let (o, mk) = env.current_obs_and_mask();
                    obs_flat.extend_from_slice(&o);
                    mask_flat.extend_from_slice(&mk);
                    hero_flags.push(env.is_hero_turn());
                    rewards.push(rew);
                    dones.push(done);
                    outcomes.push(outcome);
                    margins.push(margin);
                    rounds.push(rnd);
                }

                (
                    obs_flat, mask_flat, hero_flags, rewards, dones, outcomes, margins, rounds,
                )
            });

        Ok((
            Array2::from_shape_vec((m, OBS_DIM), obs_flat)
                .unwrap()
                .into_pyarray(py),
            Array2::from_shape_vec((m, ACTION_DIM), mask_flat)
                .unwrap()
                .into_pyarray(py),
            Array1::from_vec(hero_flags).into_pyarray(py),
            Array1::from_vec(rewards).into_pyarray(py),
            Array1::from_vec(dones).into_pyarray(py),
            Array1::from_vec(outcomes).into_pyarray(py),
            Array1::from_vec(margins).into_pyarray(py),
            Array1::from_vec(rounds).into_pyarray(py),
        ))
    }

    /// Reset all environments with fresh seeds and opponent assignments.
    fn reset_all<'py>(
        &mut self,
        py: Python<'py>,
        opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let opp_slice = opponent_kinds.as_slice()?;
        if opp_slice.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "opponent_kinds length must equal num_envs",
            ));
        }
        py.allow_threads(|| {
            self.envs.par_iter_mut().enumerate().for_each(|(i, e)| {
                e.reset_inner(OpponentKind::from_u8(opp_slice[i]));
            });
        });
        Ok(self.observe(py))
    }

    fn num_players(&self) -> usize {
        self.num_players
    }
}

/// Generate a large Behavior Cloning (BC) warm-start dataset in parallel on CPU cores.
///
/// Plays `num_games` full Splendor matches using the chosen teacher (`"strong"`, `"heuristic"`,
/// or `"mixed"`) with optional exploration noise `epsilon` (only un-noised teacher targets are
/// recorded as supervision labels, preventing the network from imitating noise while still
/// seeing off-policy recovery states — classic DAgger-style state coverage!).
///
/// Returns `(obs [M, 541], mask [M, 72], actions [M], values [M], aux [M, 2])` where
/// `aux = [final_score_margin_norm, remaining_turns_norm]`.
#[pyfunction]
#[pyo3(signature = (num_games=4000, teacher="strong", epsilon=0.08, seed=42, num_players=2, augment_colors=true))]
fn generate_bc_dataset<'py>(
    py: Python<'py>,
    num_games: usize,
    teacher: &str,
    epsilon: f32,
    seed: u64,
    num_players: usize,
    augment_colors: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray2<f32>>,
)> {
    if !(2..=4).contains(&num_players) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "num_players must be 2, 3, or 4",
        ));
    }
    let teacher_mode = teacher.to_lowercase();

    let (obs_flat, mask_flat, actions_vec, values_vec, aux_flat, total_samples) =
        py.allow_threads(|| {
            let per_game: Vec<(Vec<f32>, Vec<bool>, Vec<i64>, Vec<f32>, Vec<f32>, usize)> = (0
                ..num_games)
                .into_par_iter()
                .map(|g_idx| {
                    let mut rng = StdRng::seed_from_u64(
                        seed.wrapping_add((g_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                    );
                    let mut state = make_fresh_state(num_players, &mut rng);

                    let mut step_obs: Vec<[f32; OBS_DIM]> = Vec::with_capacity(64);
                    let mut step_masks: Vec<[bool; ACTION_DIM]> = Vec::with_capacity(64);
                    let mut step_actions: Vec<i64> = Vec::with_capacity(64);
                    let mut step_seats: Vec<usize> = Vec::with_capacity(64);
                    let mut step_rounds: Vec<u32> = Vec::with_capacity(64);

                    let mut steps = 0u32;
                    while !state.is_over && steps < MAX_STEPS_PER_GAME {
                        let seat = state.current_idx;
                        let actor = state.player_order[seat].clone();

                        // Compute clean teacher action BEFORE optional exploration noise
                        let use_strong = match teacher_mode.as_str() {
                            "heuristic" => false,
                            "mixed" => (g_idx + seat) % 2 == 0,
                            _ => true,
                        };
                        let teacher_act = if use_strong {
                            strong_heuristic_action_id(&state)
                        } else {
                            heuristic_action_id(&state)
                        };

                        let perm = if augment_colors {
                            random_color_perm(&mut rng)
                        } else {
                            IDENTITY_PERM
                        };
                        let obs = encode_observation_with_perm(&state, &actor, &perm);
                        let mask = legal_action_mask_with_perm(&state, &actor, &perm);
                        let target_act = permute_action_id(teacher_act, &perm);

                        // Only record teacher decisions (in "mixed" mode, only record strong seat)
                        if teacher_mode != "mixed" || use_strong {
                            step_obs.push(obs);
                            step_masks.push(mask);
                            step_actions.push(target_act as i64);
                            step_seats.push(seat);
                            step_rounds.push(state.round_num);
                        }

                        // Execute teacher move or epsilon-random exploration for richer state coverage
                        let exec_act = if epsilon > 0.0 && rng.random::<f32>() < epsilon {
                            let raw_mask =
                                legal_action_mask_with_perm(&state, &actor, &IDENTITY_PERM);
                            let legals: Vec<usize> =
                                (0..ACTION_DIM).filter(|&a| raw_mask[a]).collect();
                            *legals.choose(&mut rng).unwrap_or(&teacher_act)
                        } else {
                            teacher_act
                        };

                        if apply_action_id(&mut state, exec_act).is_err() {
                            break;
                        }
                        steps += 1;
                    }

                    let tv = terminal_values(&state);
                    let final_round = state.round_num.max(1);
                    let m = step_actions.len();

                    let mut g_obs = Vec::with_capacity(m * OBS_DIM);
                    let mut g_mask = Vec::with_capacity(m * ACTION_DIM);
                    let mut g_vals = Vec::with_capacity(m);
                    let mut g_aux = Vec::with_capacity(m * AUX_DIM);

                    for i in 0..m {
                        g_obs.extend_from_slice(&step_obs[i]);
                        g_mask.extend_from_slice(&step_masks[i]);
                        let seat = step_seats[i];
                        g_vals.push(tv[seat]);

                        let pid = &state.player_order[seat];
                        let my_s = state.players[pid].score as f32;
                        let best_opp = state
                            .player_order
                            .iter()
                            .filter(|p| p.as_str() != pid)
                            .map(|p| state.players[p].score)
                            .max()
                            .unwrap_or(0) as f32;
                        let margin = ((my_s - best_opp) / 15.0).clamp(-1.0, 1.0);
                        let rem_turns =
                            (final_round.saturating_sub(step_rounds[i]) as f32 / 30.0).min(1.0);
                        g_aux.push(margin);
                        g_aux.push(rem_turns);
                    }

                    (g_obs, g_mask, step_actions, g_vals, g_aux, m)
                })
                .collect();

            let total: usize = per_game.iter().map(|g| g.5).sum();
            let mut obs_flat = Vec::with_capacity(total * OBS_DIM);
            let mut mask_flat = Vec::with_capacity(total * ACTION_DIM);
            let mut actions_vec = Vec::with_capacity(total);
            let mut values_vec = Vec::with_capacity(total);
            let mut aux_flat = Vec::with_capacity(total * AUX_DIM);

            for (o, mk, a, v, ax, _) in per_game {
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&mk);
                actions_vec.extend_from_slice(&a);
                values_vec.extend_from_slice(&v);
                aux_flat.extend_from_slice(&ax);
            }
            (obs_flat, mask_flat, actions_vec, values_vec, aux_flat, total)
        });

    Ok((
        Array2::from_shape_vec((total_samples, OBS_DIM), obs_flat)
            .unwrap()
            .into_pyarray(py),
        Array2::from_shape_vec((total_samples, ACTION_DIM), mask_flat)
            .unwrap()
            .into_pyarray(py),
        Array1::from_vec(actions_vec).into_pyarray(py),
        Array1::from_vec(values_vec).into_pyarray(py),
        Array2::from_shape_vec((total_samples, AUX_DIM), aux_flat)
            .unwrap()
            .into_pyarray(py),
    ))
}

/// Fast Rust-side benchmark pitting two built-in bots against each other (sanity baseline).
/// Returns `(seat0_win_rate, draw_rate, avg_rounds)`.
#[pyfunction]
#[pyo3(signature = (bot_a="strong", bot_b="heuristic", num_games=200, seed=7))]
fn benchmark_builtins(
    py: Python<'_>,
    bot_a: &str,
    bot_b: &str,
    num_games: usize,
    seed: u64,
) -> (f32, f32, f32) {
    let parse = |s: &str| match s.to_lowercase().as_str() {
        "strong" => OpponentKind::StrongHeuristic,
        "heuristic" => OpponentKind::Heuristic,
        _ => OpponentKind::Random,
    };
    let ka = parse(bot_a);
    let kb = parse(bot_b);

    py.allow_threads(|| {
        let stats: Vec<(f32, f32, u32)> = (0..num_games)
            .into_par_iter()
            .map(|i| {
                let mut rng = StdRng::seed_from_u64(seed + i as u64);
                let mut state = make_fresh_state(2, &mut rng);
                let a_seat = i % 2; // Fair 50/50 seat alternation
                let mut steps = 0u32;
                while !state.is_over && steps < MAX_STEPS_PER_GAME {
                    let kind = if state.current_idx == a_seat { ka } else { kb };
                    let act = pick_builtin_action(&state, kind, &mut rng);
                    if apply_action_id(&mut state, act).is_err() {
                        break;
                    }
                    steps += 1;
                }
                let tv = terminal_values(&state);
                let win = if tv[a_seat] > 0.5 { 1.0 } else { 0.0 };
                let draw = if tv[a_seat].abs() < 0.1 { 1.0 } else { 0.0 };
                (win, draw, state.round_num)
            })
            .collect();

        let n = num_games.max(1) as f32;
        let wins: f32 = stats.iter().map(|s| s.0).sum::<f32>() / n;
        let draws: f32 = stats.iter().map(|s| s.1).sum::<f32>() / n;
        let rounds: f32 = stats.iter().map(|s| s.2 as f32).sum::<f32>() / n;
        (wins, draws, rounds)
    })
}

#[pymodule]
fn splendor_engine_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    m.add("AUX_DIM", AUX_DIM)?;
    m.add_class::<SplendorVecEnv>()?;
    m.add_function(wrap_pyfunction!(generate_bc_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_builtins, m)?)?;
    Ok(())
}
