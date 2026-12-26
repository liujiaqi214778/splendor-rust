//! High-throughput PyO3 + Rayon vectorized Splendor environment for BC warm-start,
//! Maskable PPO self-play with heterogeneous per-seat PFSP opponent pools (2-4 players),
//! zero-mean / rank-blended terminal payoffs, and fast benchmark evaluation.
//!
//! Directly links `boardgame-engine` (zero rule drift between training and server deployment).

use std::collections::BTreeMap;

use boardgame_engine::splendor::SplendorMatch;
use boardgame_engine::splendor::ai::{
    ACTION_DIM, AUX_DIM, IDENTITY_PERM, MAX_PLAYERS, OBS_DIM, apply_action_id,
    encode_observation_with_perm, heuristic_action_id, invert_perm, legal_action_mask_with_perm,
    permute_action_id, random_color_perm, ranked_terminal_values, relative_seat_values,
    strong_heuristic_action_id, terminal_values,
};
use boardgame_engine::splendor::models::{NUM_COLORS, PlayerState, SplendorState};
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use rand::prelude::IndexedRandom;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

const MAX_STEPS_PER_GAME: u32 = 340;
const MAX_OPPS: usize = MAX_PLAYERS - 1;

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

/// Parse flat opponent-kind buffer into per-env `[OpponentKind; MAX_OPPS]`.
/// Accepts either length `count` (broadcast to all opponent slots) or
/// length `count * num_opps` (independent per-seat opponent kinds).
fn parse_opp_kinds(
    slice: &[u8],
    count: usize,
    num_opps: usize,
) -> PyResult<Vec<[OpponentKind; MAX_OPPS]>> {
    if slice.len() == count {
        Ok(slice
            .iter()
            .map(|&code| [OpponentKind::from_u8(code); MAX_OPPS])
            .collect())
    } else if slice.len() == count * num_opps {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut row = [OpponentKind::Heuristic; MAX_OPPS];
            for j in 0..num_opps {
                row[j] = OpponentKind::from_u8(slice[i * num_opps + j]);
            }
            out.push(row);
        }
        Ok(out)
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "opponent_kinds length must be {count} or {} (count * (num_players - 1)), got {}",
            count * num_opps,
            slice.len()
        )))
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
    /// Per-seat opponent drivers indexed by `relative_offset - 1` (`0..num_players-1`).
    opp_kinds: [OpponentKind; MAX_OPPS],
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
        opp_kinds: [OpponentKind; MAX_OPPS],
        color_augment: bool,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut slot = Self {
            state: make_fresh_state(num_players, &mut rng),
            num_players,
            hero_seat: 0,
            opp_kinds,
            perm: IDENTITY_PERM,
            inv_perm: IDENTITY_PERM,
            color_augment,
            step_count: 0,
            hero_turns: 0,
            prev_potential: 0.0,
            rng,
            pending_shaping: 0.0,
        };
        slot.reset_inner(opp_kinds);
        slot
    }

    fn reset_inner(&mut self, opp_kinds: [OpponentKind; MAX_OPPS]) {
        self.opp_kinds = opp_kinds;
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

    /// Relative clockwise seat offset of the current acting seat (`0` = Hero, `1..N-1` = opp1..opp3).
    #[inline]
    fn acting_seat_offset(&self) -> u8 {
        ((self.state.current_idx + self.num_players - self.hero_seat) % self.num_players) as u8
    }

    #[inline]
    fn is_hero_turn(&self) -> bool {
        !self.state.is_over && self.state.current_idx == self.hero_seat
    }

    /// Advance consecutive built-in opponent moves until either game ends or Hero/External seat acts.
    fn advance_builtin_opponents(&mut self, shaping_coef: f32) {
        while !self.state.is_over
            && self.state.current_idx != self.hero_seat
            && self.step_count < MAX_STEPS_PER_GAME
        {
            let offset = self.acting_seat_offset() as usize;
            debug_assert!(offset >= 1 && offset <= MAX_OPPS);
            let kind = self.opp_kinds[offset - 1];
            if kind == OpponentKind::External {
                break;
            }
            let act = pick_builtin_action(&self.state, kind, &mut self.rng);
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
    /// Returns:
    /// `(hero_reward, done, pure_hero_outcome, score_margin, episode_rounds, acted_was_hero, rel_seat_vals)`.
    fn step_action(
        &mut self,
        permuted_action: usize,
        shaping_coef: f32,
        rank_blend: f32,
        next_opps_if_done: [OpponentKind; MAX_OPPS],
    ) -> (f32, bool, f32, f32, u32, bool, [f32; MAX_PLAYERS]) {
        let acted_was_hero = self.state.current_idx == self.hero_seat;
        let real_action = permute_action_id(permuted_action, &self.inv_perm);

        if apply_action_id(&mut self.state, real_action).is_err() {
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

            let (pure_tv, train_tv) = if truncated {
                // Penalize timeout slightly while still distinguishing relative standings
                let ranked = ranked_terminal_values(&self.state, 1.0);
                let scaled: Vec<f32> = ranked.iter().map(|&v| v * 0.4 - 0.1).collect();
                (scaled.clone(), scaled)
            } else {
                let pure = terminal_values(&self.state);
                let blended = ranked_terminal_values(&self.state, rank_blend);
                (pure, blended)
            };

            let pure_outcome = pure_tv[self.hero_seat];
            let train_outcome = train_tv[self.hero_seat];
            let rel_seat_vals = relative_seat_values(&pure_tv, self.hero_seat);

            // Tiny speed bonus on sole wins encourages decisive finishes over slow stalls
            let speed_bonus = if !truncated && pure_outcome > 0.99 {
                0.04 * (1.0 - (self.state.round_num as f32 / 50.0).min(1.0))
            } else {
                0.0
            };
            let total_reward = train_outcome + speed_bonus + self.pending_shaping;
            let rounds = self.state.round_num;

            self.reset_inner(next_opps_if_done);
            return (
                total_reward,
                true,
                pure_outcome,
                margin,
                rounds,
                acted_was_hero,
                rel_seat_vals,
            );
        }

        // Non-terminal: flush shaping reward only when returning control to hero
        let reward = if self.is_hero_turn() {
            let r = self.pending_shaping;
            self.pending_shaping = 0.0;
            r
        } else {
            0.0
        };
        (
            reward,
            false,
            0.0,
            0.0,
            self.state.round_num,
            acted_was_hero,
            [0.0; MAX_PLAYERS],
        )
    }
}

fn make_fresh_state(num_players: usize, rng: &mut StdRng) -> SplendorState {
    let players: Vec<String> = (0..num_players).map(|i| format!("p{i}")).collect();
    let seed = rng.random::<u64>();
    SplendorMatch::setup(&players, Some(seed), &BTreeMap::new())
        .expect("valid Splendor setup")
        .state
}

/// Vectorized Rayon-parallel Splendor environment supporting heterogeneous per-seat
/// opponent pools (frozen external neural checkpoints + Rust built-in heuristics),
/// 2-4 players, zero-mean/rank-blended payoffs, and 5! color-permutation symmetry.
#[pyclass]
pub struct SplendorVecEnv {
    envs: Vec<EnvSlot>,
    num_players: usize,
    shaping_coef: f32,
    rank_blend: f32,
}

#[pymethods]
impl SplendorVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, opponent_kinds, num_players=2, seed=42, color_augment=true, shaping_coef=0.15, rank_blend=0.0))]
    fn new(
        num_envs: usize,
        opponent_kinds: Vec<u8>,
        num_players: usize,
        seed: u64,
        color_augment: bool,
        shaping_coef: f32,
        rank_blend: f32,
    ) -> PyResult<Self> {
        if !(2..=MAX_PLAYERS).contains(&num_players) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "num_players must be 2, 3, or 4",
            ));
        }
        let num_opps = num_players - 1;
        let parsed = parse_opp_kinds(&opponent_kinds, num_envs, num_opps)?;

        let envs: Vec<EnvSlot> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                EnvSlot::new(
                    num_players,
                    parsed[i],
                    color_augment,
                    seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
            })
            .collect();

        Ok(Self {
            envs,
            num_players,
            shaping_coef,
            rank_blend: rank_blend.clamp(0.0, 1.0),
        })
    }

    fn set_shaping_coef(&mut self, coef: f32) {
        self.shaping_coef = coef;
    }

    fn set_rank_blend(&mut self, blend: f32) {
        self.rank_blend = blend.clamp(0.0, 1.0);
    }

    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    fn num_players(&self) -> usize {
        self.num_players
    }

    /// Observe current active actor in each env:
    /// returns `(obs [N, 541], mask [N, 72], is_hero_turn [N], acting_offset [N])`.
    /// `acting_offset` is `0` when Hero acts, or `1..num_players-1` for relative clockwise opponent slots.
    fn observe<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<u8>>,
    ) {
        let n = self.envs.len();
        let (obs_flat, mask_flat, hero_flags, offsets) = py.allow_threads(|| {
            let results: Vec<([f32; OBS_DIM], [bool; ACTION_DIM], bool, u8)> = self
                .envs
                .par_iter()
                .map(|e| {
                    let (o, m) = e.current_obs_and_mask();
                    (o, m, e.is_hero_turn(), e.acting_seat_offset())
                })
                .collect();

            let mut obs_flat = Vec::with_capacity(n * OBS_DIM);
            let mut mask_flat = Vec::with_capacity(n * ACTION_DIM);
            let mut hero_flags = Vec::with_capacity(n);
            let mut offsets = Vec::with_capacity(n);
            for (o, m, h, off) in results {
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&m);
                hero_flags.push(h);
                offsets.push(off);
            }
            (obs_flat, mask_flat, hero_flags, offsets)
        });

        let obs_arr = Array2::from_shape_vec((n, OBS_DIM), obs_flat)
            .unwrap()
            .into_pyarray(py);
        let mask_arr = Array2::from_shape_vec((n, ACTION_DIM), mask_flat)
            .unwrap()
            .into_pyarray(py);
        let hero_arr = Array1::from_vec(hero_flags).into_pyarray(py);
        let off_arr = Array1::from_vec(offsets).into_pyarray(py);
        (obs_arr, mask_arr, hero_arr, off_arr)
    }

    /// Step all `N` environments in parallel with `actions [N]` (in permuted space) and
    /// `next_opponent_kinds` (`[N]` broadcast or `[N * (num_players - 1)]` per-seat).
    ///
    /// Returns:
    /// `(obs, mask, is_hero, acting_offset, hero_rewards, dones, outcomes, margins, rounds, acted_was_hero, seat_vals [N, 4])`.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
        next_opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<f32>>,
    )> {
        let act_slice = actions.as_slice()?;
        let opp_slice = next_opponent_kinds.as_slice()?;
        let n = self.envs.len();
        if act_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "actions must have length num_envs",
            ));
        }
        let next_opps = parse_opp_kinds(opp_slice, n, self.num_players - 1)?;

        let shaping = self.shaping_coef;
        let rank_blend = self.rank_blend;
        let (
            obs_flat,
            mask_flat,
            hero_flags,
            offsets,
            rewards,
            dones,
            outcomes,
            margins,
            rounds,
            acted_hero,
            seat_vals_flat,
        ) = py.allow_threads(|| {
            let results: Vec<(
                [f32; OBS_DIM],
                [bool; ACTION_DIM],
                bool,
                u8,
                f32,
                bool,
                f32,
                f32,
                u32,
                bool,
                [f32; MAX_PLAYERS],
            )> = self
                .envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let act = act_slice[i].clamp(0, (ACTION_DIM - 1) as i64) as usize;
                    let (rew, done, outcome, margin, rnd, was_hero, svals) =
                        env.step_action(act, shaping, rank_blend, next_opps[i]);
                    let (o, m) = env.current_obs_and_mask();
                    (
                        o,
                        m,
                        env.is_hero_turn(),
                        env.acting_seat_offset(),
                        rew,
                        done,
                        outcome,
                        margin,
                        rnd,
                        was_hero,
                        svals,
                    )
                })
                .collect();

            let mut obs_flat = Vec::with_capacity(n * OBS_DIM);
            let mut mask_flat = Vec::with_capacity(n * ACTION_DIM);
            let mut hero_flags = Vec::with_capacity(n);
            let mut offsets = Vec::with_capacity(n);
            let mut rewards = Vec::with_capacity(n);
            let mut dones = Vec::with_capacity(n);
            let mut outcomes = Vec::with_capacity(n);
            let mut margins = Vec::with_capacity(n);
            let mut rounds = Vec::with_capacity(n);
            let mut acted_hero = Vec::with_capacity(n);
            let mut seat_vals_flat = Vec::with_capacity(n * MAX_PLAYERS);

            for (o, m, hf, off, r, d, out, mg, rnd, ah, sv) in results {
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&m);
                hero_flags.push(hf);
                offsets.push(off);
                rewards.push(r);
                dones.push(d);
                outcomes.push(out);
                margins.push(mg);
                rounds.push(rnd);
                acted_hero.push(ah);
                seat_vals_flat.extend_from_slice(&sv);
            }
            (
                obs_flat,
                mask_flat,
                hero_flags,
                offsets,
                rewards,
                dones,
                outcomes,
                margins,
                rounds,
                acted_hero,
                seat_vals_flat,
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
            Array1::from_vec(offsets).into_pyarray(py),
            Array1::from_vec(rewards).into_pyarray(py),
            Array1::from_vec(dones).into_pyarray(py),
            Array1::from_vec(outcomes).into_pyarray(py),
            Array1::from_vec(margins).into_pyarray(py),
            Array1::from_vec(rounds).into_pyarray(py),
            Array1::from_vec(acted_hero).into_pyarray(py),
            Array2::from_shape_vec((n, MAX_PLAYERS), seat_vals_flat)
                .unwrap()
                .into_pyarray(py),
        ))
    }

    /// Selectively step ONLY the environments listed in `indices` (used to batch-advance
    /// external PFSP opponent turns without touching envs already waiting on Hero).
    ///
    /// Returns:
    /// `(obs, mask, is_hero, acting_offset, rewards, dones, outcomes, margins, rounds, seat_vals [M, 4])`.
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
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray2<f32>>,
    )> {
        let idx_slice = indices.as_slice()?;
        let act_slice = actions.as_slice()?;
        let opp_slice = next_opponent_kinds.as_slice()?;
        let m = idx_slice.len();
        if act_slice.len() != m {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "indices and actions must have equal length",
            ));
        }
        let next_opps = parse_opp_kinds(opp_slice, m, self.num_players - 1)?;

        let num_envs = self.envs.len();
        for &id in idx_slice {
            if (id as usize) >= num_envs {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "env index out of bounds",
                ));
            }
        }

        let shaping = self.shaping_coef;
        let rank_blend = self.rank_blend;
        let (
            obs_flat,
            mask_flat,
            hero_flags,
            offsets,
            rewards,
            dones,
            outcomes,
            margins,
            rounds,
            seat_vals_flat,
        ) = py.allow_threads(|| {
            let mut obs_flat = Vec::with_capacity(m * OBS_DIM);
            let mut mask_flat = Vec::with_capacity(m * ACTION_DIM);
            let mut hero_flags = Vec::with_capacity(m);
            let mut offsets = Vec::with_capacity(m);
            let mut rewards = Vec::with_capacity(m);
            let mut dones = Vec::with_capacity(m);
            let mut outcomes = Vec::with_capacity(m);
            let mut margins = Vec::with_capacity(m);
            let mut rounds = Vec::with_capacity(m);
            let mut seat_vals_flat = Vec::with_capacity(m * MAX_PLAYERS);

            for k in 0..m {
                let env = &mut self.envs[idx_slice[k] as usize];
                let act = act_slice[k].clamp(0, (ACTION_DIM - 1) as i64) as usize;
                let (rew, done, outcome, margin, rnd, _was_hero, sv) =
                    env.step_action(act, shaping, rank_blend, next_opps[k]);
                let (o, mk) = env.current_obs_and_mask();
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&mk);
                hero_flags.push(env.is_hero_turn());
                offsets.push(env.acting_seat_offset());
                rewards.push(rew);
                dones.push(done);
                outcomes.push(outcome);
                margins.push(margin);
                rounds.push(rnd);
                seat_vals_flat.extend_from_slice(&sv);
            }

            (
                obs_flat,
                mask_flat,
                hero_flags,
                offsets,
                rewards,
                dones,
                outcomes,
                margins,
                rounds,
                seat_vals_flat,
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
            Array1::from_vec(offsets).into_pyarray(py),
            Array1::from_vec(rewards).into_pyarray(py),
            Array1::from_vec(dones).into_pyarray(py),
            Array1::from_vec(outcomes).into_pyarray(py),
            Array1::from_vec(margins).into_pyarray(py),
            Array1::from_vec(rounds).into_pyarray(py),
            Array2::from_shape_vec((m, MAX_PLAYERS), seat_vals_flat)
                .unwrap()
                .into_pyarray(py),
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
        Bound<'py, PyArray1<u8>>,
    )> {
        let opp_slice = opponent_kinds.as_slice()?;
        let parsed = parse_opp_kinds(opp_slice, self.envs.len(), self.num_players - 1)?;
        py.allow_threads(|| {
            self.envs.par_iter_mut().enumerate().for_each(|(i, e)| {
                e.reset_inner(parsed[i]);
            });
        });
        Ok(self.observe(py))
    }
}

/// Generate a large Behavior Cloning (BC) warm-start dataset in parallel on CPU cores.
///
/// Plays `num_games` full Splendor matches (`num_players` in `2..=4`) using the chosen teacher
/// (`"strong"`, `"heuristic"`, or `"mixed"`) with optional exploration noise `epsilon`
/// (DAgger-style state coverage with clean teacher labels).
///
/// Returns `(obs [M, 541], mask [M, 72], actions [M], values [M, 4], aux [M, 2])` where
/// `values[i]` holds the zero-mean relative clockwise terminal payoffs `[actor, opp1, opp2, opp3]`
/// and `aux = [final_score_margin_norm, remaining_turns_norm]`.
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
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
)> {
    if !(2..=MAX_PLAYERS).contains(&num_players) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "num_players must be 2, 3, or 4",
        ));
    }
    let teacher_mode = teacher.to_lowercase();

    let (obs_flat, mask_flat, actions_vec, values_flat, aux_flat, total_samples) =
        py.allow_threads(|| {
            let per_game: Vec<(Vec<f32>, Vec<bool>, Vec<i64>, Vec<f32>, Vec<f32>, usize)> = (0
                ..num_games)
                .into_par_iter()
                .map(|g_idx| {
                    let mut rng = StdRng::seed_from_u64(
                        seed.wrapping_add((g_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                    );
                    let mut state = make_fresh_state(num_players, &mut rng);

                    let mut step_obs: Vec<[f32; OBS_DIM]> = Vec::with_capacity(96);
                    let mut step_masks: Vec<[bool; ACTION_DIM]> = Vec::with_capacity(96);
                    let mut step_actions: Vec<i64> = Vec::with_capacity(96);
                    let mut step_seats: Vec<usize> = Vec::with_capacity(96);
                    let mut step_rounds: Vec<u32> = Vec::with_capacity(96);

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
                    let mut g_vals = Vec::with_capacity(m * MAX_PLAYERS);
                    let mut g_aux = Vec::with_capacity(m * AUX_DIM);

                    for i in 0..m {
                        g_obs.extend_from_slice(&step_obs[i]);
                        g_mask.extend_from_slice(&step_masks[i]);
                        let seat = step_seats[i];
                        let rel_tv = relative_seat_values(&tv, seat);
                        g_vals.extend_from_slice(&rel_tv);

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
            let mut values_flat = Vec::with_capacity(total * MAX_PLAYERS);
            let mut aux_flat = Vec::with_capacity(total * AUX_DIM);

            for (o, mk, a, v, ax, _) in per_game {
                obs_flat.extend_from_slice(&o);
                mask_flat.extend_from_slice(&mk);
                actions_vec.extend_from_slice(&a);
                values_flat.extend_from_slice(&v);
                aux_flat.extend_from_slice(&ax);
            }
            (obs_flat, mask_flat, actions_vec, values_flat, aux_flat, total)
        });

    Ok((
        Array2::from_shape_vec((total_samples, OBS_DIM), obs_flat)
            .unwrap()
            .into_pyarray(py),
        Array2::from_shape_vec((total_samples, ACTION_DIM), mask_flat)
            .unwrap()
            .into_pyarray(py),
        Array1::from_vec(actions_vec).into_pyarray(py),
        Array2::from_shape_vec((total_samples, MAX_PLAYERS), values_flat)
            .unwrap()
            .into_pyarray(py),
        Array2::from_shape_vec((total_samples, AUX_DIM), aux_flat)
            .unwrap()
            .into_pyarray(py),
    ))
}

/// Fast Rust-side benchmark pitting 1 `bot_a` seat against `num_players - 1` `bot_b` seats.
/// Returns `(bot_a_win_rate, draw_or_tie1st_rate, avg_rounds)`.
#[pyfunction]
#[pyo3(signature = (bot_a="strong", bot_b="heuristic", num_games=200, seed=7, num_players=2))]
fn benchmark_builtins(
    py: Python<'_>,
    bot_a: &str,
    bot_b: &str,
    num_games: usize,
    seed: u64,
    num_players: usize,
) -> PyResult<(f32, f32, f32)> {
    if !(2..=MAX_PLAYERS).contains(&num_players) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "num_players must be 2, 3, or 4",
        ));
    }
    let parse = |s: &str| match s.to_lowercase().as_str() {
        "strong" => OpponentKind::StrongHeuristic,
        "heuristic" => OpponentKind::Heuristic,
        _ => OpponentKind::Random,
    };
    let ka = parse(bot_a);
    let kb = parse(bot_b);

    Ok(py.allow_threads(|| {
        let stats: Vec<(f32, f32, u32)> = (0..num_games)
            .into_par_iter()
            .map(|i| {
                let mut rng = StdRng::seed_from_u64(seed + i as u64);
                let mut state = make_fresh_state(num_players, &mut rng);
                let a_seat = i % num_players;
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
                let win = if tv[a_seat] > 0.99 { 1.0 } else { 0.0 };
                let draw = if tv[a_seat] <= 0.99 && tv[a_seat] >= 0.0 {
                    1.0
                } else {
                    0.0
                };
                (win, draw, state.round_num)
            })
            .collect();

        let n = num_games.max(1) as f32;
        let wins: f32 = stats.iter().map(|s| s.0).sum::<f32>() / n;
        let draws: f32 = stats.iter().map(|s| s.1).sum::<f32>() / n;
        let rounds: f32 = stats.iter().map(|s| s.2 as f32).sum::<f32>() / n;
        (wins, draws, rounds)
    }))
}

#[pymodule]
fn splendor_engine_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    m.add("AUX_DIM", AUX_DIM)?;
    m.add("MAX_PLAYERS", MAX_PLAYERS)?;
    m.add_class::<SplendorVecEnv>()?;
    m.add_function(wrap_pyfunction!(generate_bc_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_builtins, m)?)?;
    Ok(())
}
