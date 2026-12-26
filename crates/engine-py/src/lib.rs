//! High-throughput PyO3 + Rayon vectorized Splendor environment for BC warm-start,
//! Maskable PPO self-play (2-4 players), per-seat PFSP pools, and benchmarking.
//!
//! Directly links `boardgame-engine` for zero rule/feature drift between training and serving.

use std::collections::BTreeMap;

use boardgame_engine::splendor::SplendorMatch;
use boardgame_engine::splendor::ai::{
    ACTION_DIM, AUX_DIM, IDENTITY_PERM, MAX_PLAYERS, OBS_DIM, apply_action_id,
    encode_observation_by_idx, heuristic_action_id, invert_perm, permute_action_id,
    random_color_perm, ranked_terminal_values, relative_seat_values, strong_heuristic_action_id,
    terminal_values,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpponentKind {
    External = 0,
    Heuristic = 1,
    StrongHeuristic = 2,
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

/// Accept either `[count]` (broadcast to all opponent seats) or `[count * num_opps]` (per-seat).
fn parse_opp_kinds(
    slice: &[u8],
    count: usize,
    num_opps: usize,
) -> PyResult<Vec<[OpponentKind; MAX_OPPS]>> {
    if slice.len() == count {
        Ok(slice.iter().map(|&c| [OpponentKind::from_u8(c); MAX_OPPS]).collect())
    } else if slice.len() == count * num_opps {
        Ok((0..count)
            .map(|i| {
                let mut row = [OpponentKind::Heuristic; MAX_OPPS];
                for j in 0..num_opps {
                    row[j] = OpponentKind::from_u8(slice[i * num_opps + j]);
                }
                row
            })
            .collect())
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "opponent_kinds length must be {count} or {}, got {}",
            count * num_opps,
            slice.len()
        )))
    }
}

/// Potential-Based Reward Shaping (Ng et al. 1999) annealed to 0 over early PPO updates.
fn hero_potential(state: &SplendorState, hero_seat: usize) -> f32 {
    let Some(me) = state.players.get(hero_seat) else {
        return 0.0;
    };
    let my_val = single_potential(state, me);
    let opp_val = state
        .players
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != hero_seat)
        .map(|(_, p)| single_potential(state, p))
        .fold(0.0f32, f32::max);
    (my_val - 0.5 * opp_val) / 25.0
}

#[inline]
fn single_potential(state: &SplendorState, p: &PlayerState) -> f32 {
    let noble_prog: f32 = state
        .nobles
        .iter()
        .map(|n| {
            let short: u32 = (0..NUM_COLORS)
                .map(|c| n.cost[c].saturating_sub(p.bonuses[c]))
                .sum();
            if short <= 4 { (5 - short) as f32 * 0.15 } else { 0.0 }
        })
        .sum();
    p.score as f32 * 1.25
        + p.bonuses.iter().sum::<u32>() as f32 * 0.55
        + p.gems.iter().sum::<u32>() as f32 * 0.08
        + p.gold as f32 * 0.18
        + noble_prog
}

fn pick_builtin_action(state: &SplendorState, kind: OpponentKind, rng: &mut StdRng) -> usize {
    match kind {
        OpponentKind::Heuristic => heuristic_action_id(state),
        OpponentKind::StrongHeuristic => strong_heuristic_action_id(state),
        OpponentKind::Random | OpponentKind::External => {
            let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
            let legals: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
            *legals.choose(rng).unwrap_or(&60)
        }
    }
}

fn make_fresh_state(num_players: usize, rng: &mut StdRng) -> SplendorState {
    let players: Vec<String> = (0..num_players).map(|i| format!("p{i}")).collect();
    SplendorMatch::setup(&players, Some(rng.random()), &BTreeMap::new())
        .expect("valid Splendor setup")
        .state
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

// ======================================================================
// Single Environment Slot & Shared Step Output Collector
// ======================================================================

struct StepResult {
    obs: [f32; OBS_DIM],
    mask: [bool; ACTION_DIM],
    is_hero: bool,
    offset: u8,
    reward: f32,
    done: bool,
    outcome: f32,
    margin: f32,
    rounds: u32,
    acted_was_hero: bool,
    seat_vals: [f32; MAX_PLAYERS],
}

struct EnvSlot {
    state: SplendorState,
    num_players: usize,
    hero_seat: usize,
    opp_kinds: [OpponentKind; MAX_OPPS],
    perm: [usize; NUM_COLORS],
    inv_perm: [usize; NUM_COLORS],
    color_augment: bool,
    step_count: u32,
    prev_potential: f32,
    pending_shaping: f32,
    rng: StdRng,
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
            prev_potential: 0.0,
            pending_shaping: 0.0,
            rng,
        };
        slot.reset(opp_kinds);
        slot
    }

    fn reset(&mut self, opp_kinds: [OpponentKind; MAX_OPPS]) {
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
        self.pending_shaping = 0.0;
        self.advance_builtins(0.0);
        self.prev_potential = hero_potential(&self.state, self.hero_seat);
    }

    #[inline]
    fn acting_offset(&self) -> u8 {
        ((self.state.current_idx + self.num_players - self.hero_seat) % self.num_players) as u8
    }

    #[inline]
    fn is_hero_turn(&self) -> bool {
        !self.state.is_over && self.state.current_idx == self.hero_seat
    }

    #[inline]
    fn observe(&self) -> ([f32; OBS_DIM], [bool; ACTION_DIM]) {
        let idx = self.state.current_idx;
        (
            encode_observation_by_idx(&self.state, idx, &self.perm),
            self.state.legal_mask_with_perm(idx, &self.perm),
        )
    }

    fn update_shaping(&mut self, shaping_coef: f32) {
        if shaping_coef > 0.0 && !self.state.is_over {
            let pot = hero_potential(&self.state, self.hero_seat);
            self.pending_shaping += shaping_coef * (pot - self.prev_potential);
            self.prev_potential = pot;
        }
    }

    fn advance_builtins(&mut self, shaping_coef: f32) {
        while !self.state.is_over
            && self.state.current_idx != self.hero_seat
            && self.step_count < MAX_STEPS_PER_GAME
        {
            let kind = self.opp_kinds[self.acting_offset() as usize - 1];
            if kind == OpponentKind::External {
                break;
            }
            let act = pick_builtin_action(&self.state, kind, &mut self.rng);
            if apply_action_id(&mut self.state, act).is_err() {
                break;
            }
            self.step_count += 1;
        }
        self.update_shaping(shaping_coef);
    }

    fn step(
        &mut self,
        permuted_action: usize,
        shaping_coef: f32,
        rank_blend: f32,
        next_opps: [OpponentKind; MAX_OPPS],
    ) -> StepResult {
        let acted_was_hero = self.state.current_idx == self.hero_seat;
        let real_action = permute_action_id(permuted_action, &self.inv_perm);

        if apply_action_id(&mut self.state, real_action).is_err() {
            let mask = self.state.legal_mask_with_perm(self.state.current_idx, &IDENTITY_PERM);
            if let Some(fallback) = (0..ACTION_DIM).find(|&a| mask[a]) {
                let _ = apply_action_id(&mut self.state, fallback);
            }
        }
        self.step_count += 1;
        self.update_shaping(shaping_coef);
        self.advance_builtins(shaping_coef);

        let truncated = !self.state.is_over && self.step_count >= MAX_STEPS_PER_GAME;
        let (reward, done, outcome, margin, rounds, seat_vals) = if self.state.is_over || truncated {
            let margin = score_margin(&self.state, self.hero_seat);
            let (pure_tv, train_tv) = if truncated {
                let scaled: Vec<f32> = ranked_terminal_values(&self.state, 1.0)
                    .into_iter()
                    .map(|v| v * 0.4 - 0.1)
                    .collect();
                (scaled.clone(), scaled)
            } else {
                (
                    terminal_values(&self.state),
                    ranked_terminal_values(&self.state, rank_blend),
                )
            };
            let pure_out = pure_tv[self.hero_seat];
            let speed_bonus = if !truncated && pure_out > 0.99 {
                0.04 * (1.0 - (self.state.round_num as f32 / 50.0).min(1.0))
            } else {
                0.0
            };
            let total_rew = train_tv[self.hero_seat] + speed_bonus + self.pending_shaping;
            let svals = relative_seat_values(&pure_tv, self.hero_seat);
            let rnds = self.state.round_num;
            self.reset(next_opps);
            (total_rew, true, pure_out, margin, rnds, svals)
        } else {
            let rew = if self.is_hero_turn() {
                std::mem::take(&mut self.pending_shaping)
            } else {
                0.0
            };
            (rew, false, 0.0, 0.0, self.state.round_num, [0.0; MAX_PLAYERS])
        };

        let (obs, mask) = self.observe();
        StepResult {
            obs,
            mask,
            is_hero: self.is_hero_turn(),
            offset: self.acting_offset(),
            reward,
            done,
            outcome,
            margin,
            rounds,
            acted_was_hero,
            seat_vals,
        }
    }
}

type ObsTuple<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u8>>,
);

type BcDatasetTuple<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
);

struct BcStep {
    obs: [f32; OBS_DIM],
    mask: [bool; ACTION_DIM],
    act: i64,
    seat: usize,
    round: u32,
}

type FullStepTuple<'py> = (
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
);

type SubStepTuple<'py> = (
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
);

fn pack_step_results<'py>(py: Python<'py>, results: Vec<StepResult>) -> FullStepTuple<'py> {
    let n = results.len();
    let mut obs = Vec::with_capacity(n * OBS_DIM);
    let mut mask = Vec::with_capacity(n * ACTION_DIM);
    let mut is_hero = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    let mut rewards = Vec::with_capacity(n);
    let mut dones = Vec::with_capacity(n);
    let mut outcomes = Vec::with_capacity(n);
    let mut margins = Vec::with_capacity(n);
    let mut rounds = Vec::with_capacity(n);
    let mut acted_hero = Vec::with_capacity(n);
    let mut seat_vals = Vec::with_capacity(n * MAX_PLAYERS);

    for r in results {
        obs.extend_from_slice(&r.obs);
        mask.extend_from_slice(&r.mask);
        is_hero.push(r.is_hero);
        offsets.push(r.offset);
        rewards.push(r.reward);
        dones.push(r.done);
        outcomes.push(r.outcome);
        margins.push(r.margin);
        rounds.push(r.rounds);
        acted_hero.push(r.acted_was_hero);
        seat_vals.extend_from_slice(&r.seat_vals);
    }

    (
        Array2::from_shape_vec((n, OBS_DIM), obs).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, ACTION_DIM), mask).unwrap().into_pyarray(py),
        Array1::from_vec(is_hero).into_pyarray(py),
        Array1::from_vec(offsets).into_pyarray(py),
        Array1::from_vec(rewards).into_pyarray(py),
        Array1::from_vec(dones).into_pyarray(py),
        Array1::from_vec(outcomes).into_pyarray(py),
        Array1::from_vec(margins).into_pyarray(py),
        Array1::from_vec(rounds).into_pyarray(py),
        Array1::from_vec(acted_hero).into_pyarray(py),
        Array2::from_shape_vec((n, MAX_PLAYERS), seat_vals).unwrap().into_pyarray(py),
    )
}

// ======================================================================
// PyO3 Vectorized Environment & Parallel Data Generators
// ======================================================================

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
            return Err(pyo3::exceptions::PyValueError::new_err("num_players must be 2, 3, or 4"));
        }
        let parsed = parse_opp_kinds(&opponent_kinds, num_envs, num_players - 1)?;
        let envs = (0..num_envs)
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

    fn observe<'py>(&self, py: Python<'py>) -> ObsTuple<'py> {
        let n = self.envs.len();
        let (obs_flat, mask_flat, hero, offsets) = py.allow_threads(|| {
            let rows: Vec<_> = self
                .envs
                .par_iter()
                .map(|e| {
                    let (o, m) = e.observe();
                    (o, m, e.is_hero_turn(), e.acting_offset())
                })
                .collect();
            let mut obs = Vec::with_capacity(n * OBS_DIM);
            let mut mask = Vec::with_capacity(n * ACTION_DIM);
            let mut hero = Vec::with_capacity(n);
            let mut off = Vec::with_capacity(n);
            for (o, m, h, f) in rows {
                obs.extend_from_slice(&o);
                mask.extend_from_slice(&m);
                hero.push(h);
                off.push(f);
            }
            (obs, mask, hero, off)
        });

        (
            Array2::from_shape_vec((n, OBS_DIM), obs_flat).unwrap().into_pyarray(py),
            Array2::from_shape_vec((n, ACTION_DIM), mask_flat).unwrap().into_pyarray(py),
            Array1::from_vec(hero).into_pyarray(py),
            Array1::from_vec(offsets).into_pyarray(py),
        )
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
        next_opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<FullStepTuple<'py>> {
        let act_slice = actions.as_slice()?;
        let n = self.envs.len();
        if act_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("actions must have length num_envs"));
        }
        let next_opps = parse_opp_kinds(next_opponent_kinds.as_slice()?, n, self.num_players - 1)?;
        let (shaping, rank_blend) = (self.shaping_coef, self.rank_blend);

        let results = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let act = act_slice[i].clamp(0, (ACTION_DIM - 1) as i64) as usize;
                    env.step(act, shaping, rank_blend, next_opps[i])
                })
                .collect()
        });
        Ok(pack_step_results(py, results))
    }

    fn step_indices<'py>(
        &mut self,
        py: Python<'py>,
        indices: PyReadonlyArray1<'py, u64>,
        actions: PyReadonlyArray1<'py, i64>,
        next_opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<SubStepTuple<'py>> {
        let idx_slice = indices.as_slice()?;
        let act_slice = actions.as_slice()?;
        let m = idx_slice.len();
        if act_slice.len() != m {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "indices and actions must have equal length",
            ));
        }
        let next_opps = parse_opp_kinds(next_opponent_kinds.as_slice()?, m, self.num_players - 1)?;
        if idx_slice.iter().any(|&id| (id as usize) >= self.envs.len()) {
            return Err(pyo3::exceptions::PyIndexError::new_err("env index out of bounds"));
        }
        let (shaping, rank_blend) = (self.shaping_coef, self.rank_blend);

        let results = py.allow_threads(|| {
            (0..m)
                .map(|k| {
                    let act = act_slice[k].clamp(0, (ACTION_DIM - 1) as i64) as usize;
                    self.envs[idx_slice[k] as usize].step(act, shaping, rank_blend, next_opps[k])
                })
                .collect()
        });
        let (obs, mask, hero, off, rew, done, out, margin, rnd, _acted, svals) =
            pack_step_results(py, results);
        Ok((obs, mask, hero, off, rew, done, out, margin, rnd, svals))
    }

    fn reset_all<'py>(
        &mut self,
        py: Python<'py>,
        opponent_kinds: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<ObsTuple<'py>> {
        let parsed = parse_opp_kinds(opponent_kinds.as_slice()?, self.envs.len(), self.num_players - 1)?;
        py.allow_threads(|| {
            self.envs.par_iter_mut().enumerate().for_each(|(i, e)| e.reset(parsed[i]));
        });
        Ok(self.observe(py))
    }
}

/// Generate a DAgger-style BC warm-start dataset in parallel on CPU cores.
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
) -> PyResult<BcDatasetTuple<'py>> {
    if !(2..=MAX_PLAYERS).contains(&num_players) {
        return Err(pyo3::exceptions::PyValueError::new_err("num_players must be 2, 3, or 4"));
    }
    let teacher_mode = teacher.to_lowercase();

    let (obs_flat, mask_flat, actions_vec, values_flat, aux_flat, total) = py.allow_threads(|| {
        let per_game: Vec<_> = (0..num_games)
            .into_par_iter()
            .map(|g_idx| {
                let mut rng = StdRng::seed_from_u64(
                    seed.wrapping_add((g_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                );
                let mut state = make_fresh_state(num_players, &mut rng);
                let mut steps_data: Vec<BcStep> = Vec::with_capacity(96);

                let mut steps = 0u32;
                while !state.is_over && steps < MAX_STEPS_PER_GAME {
                    let seat = state.current_idx;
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
                    let perm = if augment_colors { random_color_perm(&mut rng) } else { IDENTITY_PERM };

                    if teacher_mode != "mixed" || use_strong {
                        steps_data.push(BcStep {
                            obs: encode_observation_by_idx(&state, seat, &perm),
                            mask: state.legal_mask_with_perm(seat, &perm),
                            act: permute_action_id(teacher_act, &perm) as i64,
                            seat,
                            round: state.round_num,
                        });
                    }

                    let exec_act = if epsilon > 0.0 && rng.random::<f32>() < epsilon {
                        let raw_mask = state.legal_mask_with_perm(seat, &IDENTITY_PERM);
                        let legals: Vec<usize> = (0..ACTION_DIM).filter(|&a| raw_mask[a]).collect();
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
                let m = steps_data.len();
                let mut g_obs = Vec::with_capacity(m * OBS_DIM);
                let mut g_mask = Vec::with_capacity(m * ACTION_DIM);
                let mut g_acts = Vec::with_capacity(m);
                let mut g_vals = Vec::with_capacity(m * MAX_PLAYERS);
                let mut g_aux = Vec::with_capacity(m * AUX_DIM);

                for s in steps_data {
                    g_obs.extend_from_slice(&s.obs);
                    g_mask.extend_from_slice(&s.mask);
                    g_acts.push(s.act);
                    g_vals.extend_from_slice(&relative_seat_values(&tv, s.seat));
                    g_aux.push(score_margin(&state, s.seat));
                    g_aux.push((final_round.saturating_sub(s.round) as f32 / 30.0).min(1.0));
                }
                (g_obs, g_mask, g_acts, g_vals, g_aux, m)
            })
            .collect();

        let total: usize = per_game.iter().map(|g| g.5).sum();
        let mut obs = Vec::with_capacity(total * OBS_DIM);
        let mut mask = Vec::with_capacity(total * ACTION_DIM);
        let mut acts = Vec::with_capacity(total);
        let mut vals = Vec::with_capacity(total * MAX_PLAYERS);
        let mut aux = Vec::with_capacity(total * AUX_DIM);
        for (o, mk, a, v, ax, _) in per_game {
            obs.extend_from_slice(&o);
            mask.extend_from_slice(&mk);
            acts.extend_from_slice(&a);
            vals.extend_from_slice(&v);
            aux.extend_from_slice(&ax);
        }
        (obs, mask, acts, vals, aux, total)
    });

    Ok((
        Array2::from_shape_vec((total, OBS_DIM), obs_flat).unwrap().into_pyarray(py),
        Array2::from_shape_vec((total, ACTION_DIM), mask_flat).unwrap().into_pyarray(py),
        Array1::from_vec(actions_vec).into_pyarray(py),
        Array2::from_shape_vec((total, MAX_PLAYERS), values_flat).unwrap().into_pyarray(py),
        Array2::from_shape_vec((total, AUX_DIM), aux_flat).unwrap().into_pyarray(py),
    ))
}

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
        return Err(pyo3::exceptions::PyValueError::new_err("num_players must be 2, 3, or 4"));
    }
    let parse = |s: &str| match s.to_lowercase().as_str() {
        "strong" => OpponentKind::StrongHeuristic,
        "heuristic" => OpponentKind::Heuristic,
        _ => OpponentKind::Random,
    };
    let (ka, kb) = (parse(bot_a), parse(bot_b));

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
                let tv = terminal_values(&state)[a_seat];
                let win = f32::from(tv > 0.99);
                let draw = f32::from((0.0..=0.99).contains(&tv));
                (win, draw, state.round_num)
            })
            .collect();

        let n = num_games.max(1) as f32;
        (
            stats.iter().map(|s| s.0).sum::<f32>() / n,
            stats.iter().map(|s| s.1).sum::<f32>() / n,
            stats.iter().map(|s| s.2 as f32).sum::<f32>() / n,
        )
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
