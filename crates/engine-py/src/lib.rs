//! High-throughput PyO3 + Rayon Batched Determinized Gumbel AlphaZero engine for Splendor (2-4P).
//!
//! Exports:
//! - `GumbelSelfPlayPool`: lockstep batched Determinized Gumbel MCTS self-play with 5! color symmetry.
//! - `BatchedEvalPool`: duplicate-deal batched evaluator supporting 0-sim or MCTS neural vs neural/builtins.
//! - `benchmark_builtins`: pure-Rust duplicate-deal matchup between built-in baselines.

use std::collections::BTreeMap;

use boardgame_engine::splendor::SplendorMatch;
use boardgame_engine::splendor::ai::{
    ACTION_DIM, AUX_DIM, IDENTITY_PERM, MAX_PLAYERS, OBS_DIM, apply_action_id, determinize_by_idx,
    encode_observation_by_idx, heuristic_action_id, heuristic_mcts_action_id, permute_action_id,
    random_color_perm, relative_seat_values, strong_heuristic_action_id, terminal_values,
};
use boardgame_engine::splendor::models::SplendorState;
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rand::prelude::IndexedRandom;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

const MAX_STEPS_PER_GAME: u32 = 340;
const NONE_NODE: u32 = u32::MAX;
const HEURISTIC_MCTS_SIMS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpponentKind {
    External,
    Random,
    Heuristic,
    Strong,
    HeuristicMcts,
}

impl OpponentKind {
    fn from_str(s: &str) -> PyResult<Self> {
        match s.to_lowercase().as_str() {
            "external" => Ok(Self::External),
            "random" => Ok(Self::Random),
            "heuristic" => Ok(Self::Heuristic),
            "strong" => Ok(Self::Strong),
            "heuristic_mcts" => Ok(Self::HeuristicMcts),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown opponent '{other}' (expected external|random|heuristic|strong|heuristic_mcts)"
            ))),
        }
    }
}

fn make_state_with_seed(num_players: usize, deal_seed: u64) -> SplendorState {
    let players: Vec<String> = (0..num_players).map(|i| format!("p{i}")).collect();
    SplendorMatch::setup(&players, Some(deal_seed), &BTreeMap::new())
        .expect("valid Splendor setup")
        .state
}

fn pick_builtin_action(state: &SplendorState, kind: OpponentKind, rng: &mut StdRng) -> usize {
    match kind {
        OpponentKind::Heuristic => heuristic_action_id(state),
        OpponentKind::Strong => strong_heuristic_action_id(state),
        OpponentKind::HeuristicMcts => heuristic_mcts_action_id(state, HEURISTIC_MCTS_SIMS, rng),
        OpponentKind::Random | OpponentKind::External => {
            let mask = state.legal_mask_with_perm(state.current_idx, &IDENTITY_PERM);
            let legals: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
            *legals.choose(rng).unwrap_or(&60)
        }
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

#[inline]
fn rel_to_abs_values(rel: &[f32], actor_idx: usize, num_players: usize) -> [f32; MAX_PLAYERS] {
    let mut clamped = [0.0f32; MAX_PLAYERS];
    let mut sum = 0.0f32;
    for o in 0..num_players {
        let v = rel.get(o).copied().unwrap_or(0.0);
        let v = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        clamped[o] = v;
        sum += v;
    }
    let mean = sum / (num_players.max(1) as f32);
    let mut abs = [0.0f32; MAX_PLAYERS];
    for o in 0..num_players {
        abs[(actor_idx + o) % num_players] = (clamped[o] - mean).clamp(-1.0, 1.0);
    }
    abs
}

#[inline]
fn term_to_fixed(tv: &[f32]) -> [f32; MAX_PLAYERS] {
    let mut out = [0.0f32; MAX_PLAYERS];
    for (i, &v) in tv.iter().take(MAX_PLAYERS).enumerate() {
        out[i] = v;
    }
    out
}

#[inline]
fn sample_gumbel(rng: &mut StdRng) -> f32 {
    let u: f32 = rng.random::<f32>().clamp(1e-7, 1.0 - 1e-7);
    -(-u.ln()).ln()
}

fn softmax_slice(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l - max_l).exp();
        exps.push(e);
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return vec![1.0 / (logits.len() as f32); logits.len()];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

// ======================================================================
// Exact Gumbel AlphaZero Tree (Danihelka et al., ICLR 2022)
// ======================================================================

#[derive(Clone, Copy)]
struct GumbelConfig {
    num_sims: usize,
    max_considered: usize,
    c_visit: f32,
    c_scale: f32,
    add_gumbel: bool,
}

struct GNode {
    state: SplendorState,
    actor_idx: usize,
    legal: Vec<usize>,
    logits: Vec<f32>,
    priors: Vec<f32>,
    visits: Vec<u32>,
    value_sum: Vec<f32>,
    children: Vec<u32>,
    total_visits: u32,
    raw_value: f32, // [-1, 1] for actor_idx
}

impl GNode {
    fn from_eval(state: SplendorState, raw_logits: &[f32], abs_vals: &[f32; MAX_PLAYERS]) -> Self {
        let actor_idx = state.current_idx;
        let mask = state.legal_mask_with_perm(actor_idx, &IDENTITY_PERM);
        let legal: Vec<usize> = (0..ACTION_DIM).filter(|&a| mask[a]).collect();
        let k = legal.len();

        let mut logits = Vec::with_capacity(k);
        let mut max_l = f32::NEG_INFINITY;
        for &a in &legal {
            let v = raw_logits.get(a).copied().unwrap_or(0.0);
            let v = if v.is_finite() { v } else { 0.0 };
            if v > max_l {
                max_l = v;
            }
            logits.push(v);
        }
        if max_l.is_finite() {
            for l in &mut logits {
                *l -= max_l;
            }
        }
        let priors = softmax_slice(&logits);
        let raw_value = abs_vals[actor_idx];
        Self {
            state,
            actor_idx,
            legal,
            logits,
            priors,
            visits: vec![0; k],
            value_sum: vec![0.0; k],
            children: vec![NONE_NODE; k],
            total_visits: 0,
            raw_value,
        }
    }

    /// Completed Q-values in `[0, 1]` using Danihelka et al. Eq. 33 `v_mix`.
    fn completed_q_and_scale(&self, c_visit: f32, c_scale: f32) -> (Vec<f32>, f32) {
        let k = self.legal.len();
        let v_raw = 0.5 * (self.raw_value.clamp(-1.0, 1.0) + 1.0);
        let mut sum_pi = 0.0f32;
        let mut sum_pi_q = 0.0f32;
        let mut max_v = 0u32;

        for i in 0..k {
            let n = self.visits[i];
            if n > 0 {
                if n > max_v {
                    max_v = n;
                }
                let q = 0.5 * ((self.value_sum[i] / (n as f32)).clamp(-1.0, 1.0) + 1.0);
                sum_pi += self.priors[i];
                sum_pi_q += self.priors[i] * q;
            }
        }

        let v_mix = if self.total_visits > 0 && sum_pi > 1e-8 {
            let nf = self.total_visits as f32;
            (v_raw + nf * (sum_pi_q / sum_pi)) / (1.0 + nf)
        } else {
            v_raw
        };

        let mut comp_q = Vec::with_capacity(k);
        for i in 0..k {
            let n = self.visits[i];
            if n > 0 {
                comp_q.push(0.5 * ((self.value_sum[i] / (n as f32)).clamp(-1.0, 1.0) + 1.0));
            } else {
                comp_q.push(v_mix);
            }
        }
        // DeepMind mctx `rescale_values=True` with safe floor to prevent amplifying tiny noise
        let mut min_q = v_mix;
        let mut max_q = v_mix;
        for &q in &comp_q {
            if q < min_q {
                min_q = q;
            }
            if q > max_q {
                max_q = q;
            }
        }
        let span = (max_q - min_q).max(0.10);
        for q in &mut comp_q {
            *q = (*q - min_q) / span;
        }
        let scale = (c_visit + max_v as f32) * c_scale;
        (comp_q, scale)
    }

    /// Improved policy `softmax(logits + sigma(completed_q))` over legal actions.
    fn improved_policy(&self, c_visit: f32, c_scale: f32) -> Vec<f32> {
        let (comp_q, scale) = self.completed_q_and_scale(c_visit, c_scale);
        let shifted: Vec<f32> = self
            .logits
            .iter()
            .zip(comp_q.iter())
            .map(|(&l, &q)| l + scale * q)
            .collect();
        softmax_slice(&shifted)
    }

    /// Deterministic interior selection (`mctx` Eq. 12): `argmax_a (pi'(a) - N(a)/(1+sum N))`.
    fn select_interior_edge(&self, c_visit: f32, c_scale: f32) -> usize {
        let pi = self.improved_policy(c_visit, c_scale);
        let denom = 1.0 + self.total_visits as f32;
        let mut best_i = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (i, &p) in pi.iter().enumerate() {
            let s = p - (self.visits[i] as f32) / denom;
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        best_i
    }
}

struct PendingLeaf {
    parent_idx: usize,
    edge_i: usize,
    next_state: SplendorState,
    path: Vec<(usize, usize)>,
}

struct SearchOutcome {
    action_id: usize,
    improved_pi: [f32; ACTION_DIM],
    root_value_self: f32,
}

enum SearchState {
    Idle,
    AwaitRoot { det_state: SplendorState },
    AwaitLeaf { pending: PendingLeaf },
}

struct GumbelTree {
    nodes: Vec<GNode>,
    gumbel: Vec<f32>,
    active: Vec<usize>,
    num_phases: usize,
    sims_done: usize,
    phase_cursor: usize,
    phase_visits_done: usize,
    phase_visits_target: usize,
    state: SearchState,
}

impl GumbelTree {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(64),
            gumbel: Vec::new(),
            active: Vec::new(),
            num_phases: 1,
            sims_done: 0,
            phase_cursor: 0,
            phase_visits_done: 0,
            phase_visits_target: 0,
            state: SearchState::Idle,
        }
    }

    fn reset(&mut self) {
        self.nodes.clear();
        self.gumbel.clear();
        self.active.clear();
        self.sims_done = 0;
        self.phase_cursor = 0;
        self.phase_visits_done = 0;
        self.phase_visits_target = 0;
        self.state = SearchState::Idle;
    }

    fn start_root(&mut self, real_state: &SplendorState, rng: &mut StdRng) -> [f32; OBS_DIM] {
        self.reset();
        let det = determinize_by_idx(real_state, real_state.current_idx, rng);
        let obs = encode_observation_by_idx(&det, det.current_idx, &IDENTITY_PERM);
        self.state = SearchState::AwaitRoot { det_state: det };
        obs
    }

    fn future_min_visits(mut k: usize) -> usize {
        let mut total = 0usize;
        while k > 2 {
            k = k.div_ceil(2);
            total += k;
        }
        total
    }

    fn compute_phase_target(k: usize, budget: usize, remaining: usize, num_phases: usize) -> usize {
        if k <= 2 {
            remaining.div_ceil(k.max(1)).max(1)
        } else {
            let future_min = Self::future_min_visits(k);
            let usable = remaining.saturating_sub(future_min);
            let ideal = (budget / (num_phases.max(1) * k)).max(1);
            ideal.min((usable / k).max(1))
        }
    }

    /// Feed GPU evaluation `(logits, rel_values)` and advance until either another leaf eval is
    /// needed (`Ok(obs)`) or the move search completes (`Err(SearchOutcome)`).
    fn feed_eval(
        &mut self,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        rng: &mut StdRng,
    ) -> Result<[f32; OBS_DIM], SearchOutcome> {
        let prev = std::mem::replace(&mut self.state, SearchState::Idle);
        match prev {
            SearchState::AwaitRoot { det_state } => {
                let actor_idx = det_state.current_idx;
                let abs_vals = rel_to_abs_values(rel_vals, actor_idx, num_players);
                let root = GNode::from_eval(det_state, raw_logits, &abs_vals);
                let k = root.legal.len();
                let root_v = root.raw_value;

                if k == 0 {
                    return Err(SearchOutcome {
                        action_id: 60,
                        improved_pi: [0.0; ACTION_DIM],
                        root_value_self: root_v,
                    });
                }
                if k == 1 || cfg.num_sims == 0 {
                    let best_i = root
                        .logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let mut pi = [0.0f32; ACTION_DIM];
                    for (&act, &p) in root.legal.iter().zip(root.priors.iter()) {
                        pi[act] = p;
                    }
                    return Err(SearchOutcome {
                        action_id: root.legal[best_i],
                        improved_pi: pi,
                        root_value_self: root_v,
                    });
                }

                self.gumbel = if cfg.add_gumbel {
                    let g_scale = if root.state.round_num <= 12 { 1.0f32 } else { 0.25f32 };
                    (0..k).map(|_| g_scale * sample_gumbel(rng)).collect()
                } else {
                    vec![0.0; k]
                };

                let mut order: Vec<usize> = (0..k).collect();
                order.sort_by(|&a, &b| {
                    let sa = self.gumbel[a] + root.logits[a];
                    let sb = self.gumbel[b] + root.logits[b];
                    sb.total_cmp(&sa)
                });
                let m = cfg.max_considered.max(2).min(k);
                order.truncate(m);

                self.num_phases = ((m as f32).log2().ceil() as usize).max(1);
                self.active = order;
                self.sims_done = 0;
                self.phase_cursor = 0;
                self.phase_visits_done = 0;
                self.phase_visits_target =
                    Self::compute_phase_target(m, cfg.num_sims, cfg.num_sims, self.num_phases);
                self.nodes.push(root);
            }
            SearchState::AwaitLeaf { pending } => {
                let actor_idx = pending.next_state.current_idx;
                let abs_vals = rel_to_abs_values(rel_vals, actor_idx, num_players);
                let new_idx = self.nodes.len() as u32;
                let node = GNode::from_eval(pending.next_state, raw_logits, &abs_vals);
                self.nodes.push(node);
                self.nodes[pending.parent_idx].children[pending.edge_i] = new_idx;
                self.backup(&pending.path, &abs_vals);
                self.sims_done += 1;
            }
            SearchState::Idle => unreachable!("feed_eval called while Idle"),
        }

        self.advance_search(cfg)
    }

    fn backup(&mut self, path: &[(usize, usize)], abs_vals: &[f32; MAX_PLAYERS]) {
        for &(node_idx, edge_i) in path {
            let node = &mut self.nodes[node_idx];
            node.total_visits += 1;
            node.visits[edge_i] += 1;
            node.value_sum[edge_i] += abs_vals[node.actor_idx];
        }
    }

    fn advance_search(&mut self, cfg: GumbelConfig) -> Result<[f32; OBS_DIM], SearchOutcome> {
        loop {
            if self.sims_done >= cfg.num_sims || self.active.len() <= 1 {
                return Err(self.finalize_root(cfg));
            }

            if self.phase_visits_done >= self.phase_visits_target {
                // Prune bottom half of active candidates using completed Q-values
                let (comp_q, scale) = self.nodes[0].completed_q_and_scale(cfg.c_visit, cfg.c_scale);
                self.active.sort_by(|&a, &b| {
                    let sa = self.gumbel[a] + self.nodes[0].logits[a] + scale * comp_q[a];
                    let sb = self.gumbel[b] + self.nodes[0].logits[b] + scale * comp_q[b];
                    sb.total_cmp(&sa)
                });
                let next_k = (self.active.len() / 2).max(1);
                self.active.truncate(next_k);
                if self.active.len() <= 1 {
                    return Err(self.finalize_root(cfg));
                }
                let remaining = cfg.num_sims.saturating_sub(self.sims_done);
                self.phase_cursor = 0;
                self.phase_visits_done = 0;
                self.phase_visits_target =
                    Self::compute_phase_target(next_k, cfg.num_sims, remaining, self.num_phases);
            }

            let root_edge = self.active[self.phase_cursor];
            self.phase_cursor += 1;
            if self.phase_cursor >= self.active.len() {
                self.phase_cursor = 0;
                self.phase_visits_done += 1;
            }

            // Descend from root through `root_edge`
            let mut path: Vec<(usize, usize)> = Vec::with_capacity(16);
            let mut cur_node = 0usize;
            let mut cur_edge = root_edge;

            loop {
                path.push((cur_node, cur_edge));
                let child_u32 = self.nodes[cur_node].children[cur_edge];
                if child_u32 == NONE_NODE {
                    let act = self.nodes[cur_node].legal[cur_edge];
                    let mut next = self.nodes[cur_node].state.clone();
                    if apply_action_id(&mut next, act).is_err() {
                        self.backup(&path, &[-1.0; MAX_PLAYERS]);
                        self.sims_done += 1;
                        break;
                    }
                    if next.is_over {
                        let tv = term_to_fixed(&terminal_values(&next));
                        self.backup(&path, &tv);
                        self.sims_done += 1;
                        break;
                    }
                    let obs = encode_observation_by_idx(&next, next.current_idx, &IDENTITY_PERM);
                    self.state = SearchState::AwaitLeaf {
                        pending: PendingLeaf {
                            parent_idx: cur_node,
                            edge_i: cur_edge,
                            next_state: next,
                            path,
                        },
                    };
                    return Ok(obs);
                } else {
                    cur_node = child_u32 as usize;
                    if self.nodes[cur_node].state.is_over || self.nodes[cur_node].legal.is_empty() {
                        let tv = term_to_fixed(&terminal_values(&self.nodes[cur_node].state));
                        self.backup(&path, &tv);
                        self.sims_done += 1;
                        break;
                    }
                    cur_edge = self.nodes[cur_node].select_interior_edge(cfg.c_visit, cfg.c_scale);
                }
            }
        }
    }

    fn finalize_root(&self, cfg: GumbelConfig) -> SearchOutcome {
        let root = &self.nodes[0];
        let (comp_q, scale) = root.completed_q_and_scale(cfg.c_visit, cfg.c_scale);

        let best_edge = self
            .active
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let sa = self.gumbel[a] + root.logits[a] + scale * comp_q[a];
                let sb = self.gumbel[b] + root.logits[b] + scale * comp_q[b];
                sa.total_cmp(&sb)
            })
            .unwrap_or(0);

        let pi_vec = root.improved_policy(cfg.c_visit, cfg.c_scale);
        let mut improved_pi = [0.0f32; ACTION_DIM];
        for (&act, &p) in root.legal.iter().zip(pi_vec.iter()) {
            improved_pi[act] = p;
        }

        SearchOutcome {
            action_id: root.legal[best_edge],
            improved_pi,
            root_value_self: root.raw_value,
        }
    }
}

// ======================================================================
// 1. Batched Determinized Gumbel AlphaZero Self-Play Pool
// ======================================================================

struct RecordedMove {
    state_obs: [f32; OBS_DIM],
    state_mask: [bool; ACTION_DIM],
    improved_pi: [f32; ACTION_DIM],
    perm: [usize; 5],
    seat: usize,
    round: u32,
}

struct CompletedSample {
    obs: [f32; OBS_DIM],
    mask: [bool; ACTION_DIM],
    pi: [f32; ACTION_DIM],
    val: [f32; MAX_PLAYERS],
    aux: [f32; AUX_DIM],
}

struct SelfPlaySlot {
    state: SplendorState,
    tree: GumbelTree,
    history: Vec<RecordedMove>,
    steps: u32,
    pending_obs: [f32; OBS_DIM],
    rng: StdRng,
}

impl SelfPlaySlot {
    fn new(num_players: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let deal_seed: u64 = rng.random();
        let state = make_state_with_seed(num_players, deal_seed);
        let mut slot = Self {
            state,
            tree: GumbelTree::new(),
            history: Vec::with_capacity(96),
            steps: 0,
            pending_obs: [0.0; OBS_DIM],
            rng,
        };
        slot.park_at_next_root(num_players, false, &mut Vec::new());
        slot
    }

    fn reset_game(&mut self, num_players: usize) {
        let deal_seed: u64 = self.rng.random();
        self.state = make_state_with_seed(num_players, deal_seed);
        self.tree.reset();
        self.history.clear();
        self.steps = 0;
    }

    /// Advance past terminal games and forced 1-action turns until parked at a non-trivial root.
    fn park_at_next_root(
        &mut self,
        num_players: usize,
        color_augment: bool,
        completed_out: &mut Vec<CompletedSample>,
    ) -> (usize, u64) {
        let mut done_games = 0usize;
        let mut done_rounds = 0u64;

        loop {
            if self.state.is_over || self.steps >= MAX_STEPS_PER_GAME {
                done_games += 1;
                done_rounds += self.state.round_num as u64;
                self.flush_completed(color_augment, completed_out);
                self.reset_game(num_players);
                continue;
            }

            let seat = self.state.current_idx;
            let mask = self.state.legal_mask_with_perm(seat, &IDENTITY_PERM);
            let mut single_act = None;
            let mut count = 0usize;
            for (a, &ok) in mask.iter().enumerate() {
                if ok {
                    count += 1;
                    single_act = Some(a);
                    if count > 1 {
                        break;
                    }
                }
            }

            if count == 0 {
                done_games += 1;
                done_rounds += self.state.round_num as u64;
                self.flush_completed(color_augment, completed_out);
                self.reset_game(num_players);
                continue;
            }
            if count == 1 {
                if apply_action_id(&mut self.state, single_act.unwrap()).is_err() {
                    self.reset_game(num_players);
                } else {
                    self.steps += 1;
                }
                continue;
            }

            self.pending_obs = self.tree.start_root(&self.state, &mut self.rng);
            return (done_games, done_rounds);
        }
    }

    fn flush_completed(&mut self, _color_augment: bool, out: &mut Vec<CompletedSample>) {
        if self.history.is_empty() {
            return;
        }
        let tv = terminal_values(&self.state);
        let final_round = self.state.round_num.max(1);
        for rec in self.history.drain(..) {
            let mut pi_perm = [0.0f32; ACTION_DIM];
            for (a, &p) in rec.improved_pi.iter().enumerate() {
                if p > 0.0 {
                    pi_perm[permute_action_id(a, &rec.perm)] = p;
                }
            }
            let rel_v = relative_seat_values(&tv, rec.seat);
            let aux = [
                score_margin(&self.state, rec.seat),
                (final_round.saturating_sub(rec.round) as f32 / 30.0).min(1.0),
            ];
            out.push(CompletedSample {
                obs: rec.state_obs,
                mask: rec.state_mask,
                pi: pi_perm,
                val: rel_v,
                aux,
            });
        }
    }

    fn step_eval(
        &mut self,
        logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        color_augment: bool,
    ) -> (Vec<CompletedSample>, usize, u64) {
        let mut completed = Vec::new();
        match self.tree.feed_eval(logits, rel_vals, num_players, cfg, &mut self.rng) {
            Ok(next_obs) => {
                self.pending_obs = next_obs;
                (completed, 0, 0)
            }
            Err(outcome) => {
                let seat = self.state.current_idx;
                let perm = if color_augment {
                    random_color_perm(&mut self.rng)
                } else {
                    IDENTITY_PERM
                };
                self.history.push(RecordedMove {
                    state_obs: encode_observation_by_idx(&self.state, seat, &perm),
                    state_mask: self.state.legal_mask_with_perm(seat, &perm),
                    improved_pi: outcome.improved_pi,
                    perm,
                    seat,
                    round: self.state.round_num,
                });
                if apply_action_id(&mut self.state, outcome.action_id).is_err() {
                    self.reset_game(num_players);
                } else {
                    self.steps += 1;
                }
                let (dg, dr) = self.park_at_next_root(num_players, color_augment, &mut completed);
                (completed, dg, dr)
            }
        }
    }
}

type SelfPlayStepTuple<'py> = (
    Bound<'py, PyArray2<f32>>,  // obs [M, 541]
    Bound<'py, PyArray2<bool>>, // mask [M, 72]
    Bound<'py, PyArray2<f32>>,  // pi [M, 72]
    Bound<'py, PyArray2<f32>>,  // val [M, 4]
    Bound<'py, PyArray2<f32>>,  // aux [M, 2]
    usize,                      // completed_games
    u64,                        // completed_rounds_sum
);

#[pyclass]
struct GumbelSelfPlayPool {
    slots: Vec<SelfPlaySlot>,
    num_players: usize,
    cfg: GumbelConfig,
    color_augment: bool,
}

#[pymethods]
impl GumbelSelfPlayPool {
    #[new]
    #[pyo3(signature = (num_envs=128, num_players=2, num_sims=16, max_considered=8, c_visit=50.0, c_scale=0.1, color_augment=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        num_players: usize,
        num_sims: usize,
        max_considered: usize,
        c_visit: f32,
        c_scale: f32,
        color_augment: bool,
        seed: u64,
    ) -> PyResult<Self> {
        if !(2..=MAX_PLAYERS).contains(&num_players) {
            return Err(pyo3::exceptions::PyValueError::new_err("num_players must be 2, 3, or 4"));
        }
        let slots: Vec<SelfPlaySlot> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let s = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                SelfPlaySlot::new(num_players, s)
            })
            .collect();
        Ok(Self {
            slots,
            num_players,
            cfg: GumbelConfig {
                num_sims,
                max_considered,
                c_visit,
                c_scale,
                add_gumbel: true,
            },
            color_augment,
        })
    }

    fn current_obs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let n = self.slots.len();
        let mut flat = Vec::with_capacity(n * OBS_DIM);
        for slot in &self.slots {
            flat.extend_from_slice(&slot.pending_obs);
        }
        Array2::from_shape_vec((n, OBS_DIM), flat).unwrap().into_pyarray(py)
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        logits: PyReadonlyArray2<'py, f32>,
        values: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<SelfPlayStepTuple<'py>> {
        let n = self.slots.len();
        if logits.shape() != [n, ACTION_DIM] || values.shape() != [n, MAX_PLAYERS] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected logits [{n}, {ACTION_DIM}] and values [{n}, {MAX_PLAYERS}], got {:?} and {:?}",
                logits.shape(),
                values.shape()
            )));
        }
        let logits_slice = logits.as_slice()?;
        let values_slice = values.as_slice()?;
        let num_players = self.num_players;
        let cfg = self.cfg;
        let color_augment = self.color_augment;

        let (obs_flat, mask_flat, pi_flat, val_flat, aux_flat, total_m, done_games, done_rounds) =
            py.allow_threads(|| {
                let per_slot: Vec<(Vec<CompletedSample>, usize, u64)> = self
                    .slots
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, slot)| {
                        let l = &logits_slice[i * ACTION_DIM..(i + 1) * ACTION_DIM];
                        let v = &values_slice[i * MAX_PLAYERS..(i + 1) * MAX_PLAYERS];
                        slot.step_eval(l, v, num_players, cfg, color_augment)
                    })
                    .collect();

                let total_m: usize = per_slot.iter().map(|r| r.0.len()).sum();
                let mut obs = Vec::with_capacity(total_m * OBS_DIM);
                let mut mask = Vec::with_capacity(total_m * ACTION_DIM);
                let mut pi = Vec::with_capacity(total_m * ACTION_DIM);
                let mut val = Vec::with_capacity(total_m * MAX_PLAYERS);
                let mut aux = Vec::with_capacity(total_m * AUX_DIM);
                let mut dg = 0usize;
                let mut dr = 0u64;

                for (samples, g, r) in per_slot {
                    dg += g;
                    dr += r;
                    for s in samples {
                        obs.extend_from_slice(&s.obs);
                        mask.extend_from_slice(&s.mask);
                        pi.extend_from_slice(&s.pi);
                        val.extend_from_slice(&s.val);
                        aux.extend_from_slice(&s.aux);
                    }
                }
                (obs, mask, pi, val, aux, total_m, dg, dr)
            });

        Ok((
            Array2::from_shape_vec((total_m, OBS_DIM), obs_flat).unwrap().into_pyarray(py),
            Array2::from_shape_vec((total_m, ACTION_DIM), mask_flat).unwrap().into_pyarray(py),
            Array2::from_shape_vec((total_m, ACTION_DIM), pi_flat).unwrap().into_pyarray(py),
            Array2::from_shape_vec((total_m, MAX_PLAYERS), val_flat).unwrap().into_pyarray(py),
            Array2::from_shape_vec((total_m, AUX_DIM), aux_flat).unwrap().into_pyarray(py),
            done_games,
            done_rounds,
        ))
    }
}

// ======================================================================
// 2. Duplicate-Deal Batched Evaluator (0-sim or MCTS, Neural vs Any)
// ======================================================================

struct EvalGame {
    state: SplendorState,
    hero_seat: usize,
    tree: GumbelTree,
    steps: u32,
    finished: bool,
    pending_obs: [f32; OBS_DIM],
    pending_is_hero: bool,
    hero_root_preds: Vec<f32>,
    outcome: f32,
    final_rounds: u32,
    rng: StdRng,
}

impl EvalGame {
    fn new(num_players: usize, deal_seed: u64, hero_seat: usize, rng_seed: u64) -> Self {
        Self {
            state: make_state_with_seed(num_players, deal_seed),
            hero_seat,
            tree: GumbelTree::new(),
            steps: 0,
            finished: false,
            pending_obs: [0.0; OBS_DIM],
            pending_is_hero: true,
            hero_root_preds: Vec::with_capacity(48),
            outcome: 0.0,
            final_rounds: 0,
            rng: StdRng::seed_from_u64(rng_seed),
        }
    }

    fn advance_until_neural(&mut self, opp_kind: OpponentKind) {
        loop {
            if self.state.is_over || self.steps >= MAX_STEPS_PER_GAME {
                let tv = terminal_values(&self.state);
                self.outcome = tv[self.hero_seat];
                self.final_rounds = self.state.round_num;
                self.finished = true;
                return;
            }

            let cur = self.state.current_idx;
            let is_hero = cur == self.hero_seat;

            if !is_hero && opp_kind != OpponentKind::External {
                let act = pick_builtin_action(&self.state, opp_kind, &mut self.rng);
                if apply_action_id(&mut self.state, act).is_err() {
                    self.state.is_over = true;
                } else {
                    self.steps += 1;
                }
                continue;
            }

            // Skip forced 1-action decisions
            let mask = self.state.legal_mask_with_perm(cur, &IDENTITY_PERM);
            let mut single_act = None;
            let mut count = 0usize;
            for (a, &ok) in mask.iter().enumerate() {
                if ok {
                    count += 1;
                    single_act = Some(a);
                    if count > 1 {
                        break;
                    }
                }
            }
            if count == 0 {
                self.state.is_over = true;
                continue;
            }
            if count == 1 {
                if apply_action_id(&mut self.state, single_act.unwrap()).is_err() {
                    self.state.is_over = true;
                } else {
                    self.steps += 1;
                }
                continue;
            }

            self.pending_is_hero = is_hero;
            self.pending_obs = self.tree.start_root(&self.state, &mut self.rng);
            return;
        }
    }

    fn feed_eval(
        &mut self,
        logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg_hero: GumbelConfig,
        cfg_opp: GumbelConfig,
        opp_kind: OpponentKind,
    ) {
        let cfg = if self.pending_is_hero { cfg_hero } else { cfg_opp };
        match self.tree.feed_eval(logits, rel_vals, num_players, cfg, &mut self.rng) {
            Ok(next_obs) => {
                self.pending_obs = next_obs;
            }
            Err(outcome) => {
                if self.pending_is_hero {
                    self.hero_root_preds.push(outcome.root_value_self);
                }
                if apply_action_id(&mut self.state, outcome.action_id).is_err() {
                    self.state.is_over = true;
                } else {
                    self.steps += 1;
                }
                self.advance_until_neural(opp_kind);
            }
        }
    }
}

#[pyclass]
struct BatchedEvalPool {
    games: Vec<EvalGame>,
    active_indices: Vec<usize>,
    num_players: usize,
    opp_kind: OpponentKind,
    cfg_hero: GumbelConfig,
    cfg_opp: GumbelConfig,
}

#[pymethods]
impl BatchedEvalPool {
    #[new]
    #[pyo3(signature = (num_deals=50, num_players=2, opponent="strong", hero_sims=0, opp_sims=0, seed=10000))]
    fn new(
        num_deals: usize,
        num_players: usize,
        opponent: &str,
        hero_sims: usize,
        opp_sims: usize,
        seed: u64,
    ) -> PyResult<Self> {
        if !(2..=MAX_PLAYERS).contains(&num_players) {
            return Err(pyo3::exceptions::PyValueError::new_err("num_players must be 2, 3, or 4"));
        }
        let opp_kind = OpponentKind::from_str(opponent)?;
        let total = num_deals * num_players;
        let mut games: Vec<EvalGame> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let deal_id = idx / num_players;
                let hero_seat = idx % num_players;
                let deal_seed = seed.wrapping_add((deal_id as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                let rng_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut g = EvalGame::new(num_players, deal_seed, hero_seat, rng_seed);
                g.advance_until_neural(opp_kind);
                g
            })
            .collect();

        let active_indices: Vec<usize> = games
            .iter()
            .enumerate()
            .filter_map(|(i, g)| (!g.finished).then_some(i))
            .collect();
        let _ = &mut games;

        let make_cfg = |sims: usize| GumbelConfig {
            num_sims: sims,
            max_considered: if sims >= 96 { 12 } else { 8 },
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
        };
        Ok(Self {
            games,
            active_indices,
            num_players,
            opp_kind,
            cfg_hero: make_cfg(hero_sims),
            cfg_opp: make_cfg(opp_sims),
        })
    }

    fn is_done(&self) -> bool {
        self.active_indices.is_empty()
    }

    fn pending_batch<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>) {
        let m = self.active_indices.len();
        let mut obs = Vec::with_capacity(m * OBS_DIM);
        let mut is_hero = Vec::with_capacity(m);
        for &idx in &self.active_indices {
            obs.extend_from_slice(&self.games[idx].pending_obs);
            is_hero.push(self.games[idx].pending_is_hero);
        }
        (
            Array2::from_shape_vec((m, OBS_DIM), obs).unwrap().into_pyarray(py),
            Array1::from_vec(is_hero).into_pyarray(py),
        )
    }

    fn apply_eval<'py>(
        &mut self,
        py: Python<'py>,
        logits: PyReadonlyArray2<'py, f32>,
        values: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<bool> {
        let m = self.active_indices.len();
        if m == 0 {
            return Ok(true);
        }
        if logits.shape() != [m, ACTION_DIM] || values.shape() != [m, MAX_PLAYERS] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected logits [{m}, {ACTION_DIM}] and values [{m}, {MAX_PLAYERS}]"
            )));
        }
        let logits_slice = logits.as_slice()?;
        let values_slice = values.as_slice()?;
        let num_players = self.num_players;
        let cfg_hero = self.cfg_hero;
        let cfg_opp = self.cfg_opp;
        let opp_kind = self.opp_kind;

        // Build position map so Rayon can iterate mutably over `self.games` in parallel
        let mut slot_pos = vec![usize::MAX; self.games.len()];
        for (pos, &g_idx) in self.active_indices.iter().enumerate() {
            slot_pos[g_idx] = pos;
        }

        py.allow_threads(|| {
            self.games.par_iter_mut().enumerate().for_each(|(g_idx, g)| {
                let pos = slot_pos[g_idx];
                if pos != usize::MAX {
                    let l = &logits_slice[pos * ACTION_DIM..(pos + 1) * ACTION_DIM];
                    let v = &values_slice[pos * MAX_PLAYERS..(pos + 1) * MAX_PLAYERS];
                    g.feed_eval(l, v, num_players, cfg_hero, cfg_opp, opp_kind);
                }
            });
        });

        self.active_indices.retain(|&idx| !self.games[idx].finished);
        Ok(self.active_indices.is_empty())
    }

    /// Returns `(win_rate, draw_rate, avg_rounds, avg_win_rounds, value_mse, value_brier, total_games)`.
    fn summary(&self) -> (f64, f64, f64, f64, f64, f64, usize) {
        let n = self.games.len().max(1);
        let mut wins = 0usize;
        let mut draws = 0usize;
        let mut total_rounds = 0u64;
        let mut win_rounds = 0u64;
        let mut v_sq_err = 0.0f64;
        let mut brier_sum = 0.0f64;
        let mut v_cnt = 0usize;

        for g in &self.games {
            total_rounds += g.final_rounds as u64;
            let is_win = g.outcome > 0.99;
            let is_draw = !is_win && g.outcome >= 0.0;
            if is_win {
                wins += 1;
                win_rounds += g.final_rounds as u64;
            } else if is_draw {
                draws += 1;
            }
            let target_p = (g.outcome as f64 + 1.0) * 0.5;
            for &pred in &g.hero_root_preds {
                let pf = pred as f64;
                v_sq_err += (pf - g.outcome as f64).powi(2);
                brier_sum += ((pf + 1.0) * 0.5 - target_p).powi(2);
                v_cnt += 1;
            }
        }

        let nf = n as f64;
        let avg_win_rnd = if wins > 0 { win_rounds as f64 / wins as f64 } else { 0.0 };
        let vc = v_cnt.max(1) as f64;
        (
            wins as f64 / nf,
            draws as f64 / nf,
            total_rounds as f64 / nf,
            avg_win_rnd,
            v_sq_err / vc,
            brier_sum / vc,
            self.games.len(),
        )
    }
}

/// Pure-Rust duplicate-deal matchup between built-in baselines.
#[pyfunction]
#[pyo3(signature = (bot_a="heuristic_mcts", bot_b="strong", num_deals=40, num_players=2, seed=7))]
fn benchmark_builtins(
    py: Python<'_>,
    bot_a: &str,
    bot_b: &str,
    num_deals: usize,
    num_players: usize,
    seed: u64,
) -> PyResult<(f32, f32, f32)> {
    if !(2..=MAX_PLAYERS).contains(&num_players) {
        return Err(pyo3::exceptions::PyValueError::new_err("num_players must be 2, 3, or 4"));
    }
    let ka = OpponentKind::from_str(bot_a)?;
    let kb = OpponentKind::from_str(bot_b)?;
    let total = num_deals * num_players;

    Ok(py.allow_threads(|| {
        let stats: Vec<(f32, f32, u32)> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let deal_id = idx / num_players;
                let a_seat = idx % num_players;
                let deal_seed = seed.wrapping_add((deal_id as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                let mut rng = StdRng::seed_from_u64(seed.wrapping_add(idx as u64));
                let mut state = make_state_with_seed(num_players, deal_seed);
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

        let n = total.max(1) as f32;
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
    m.add_class::<GumbelSelfPlayPool>()?;
    m.add_class::<BatchedEvalPool>()?;
    m.add_function(wrap_pyfunction!(benchmark_builtins, m)?)?;
    Ok(())
}
