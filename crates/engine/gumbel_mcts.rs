//! 2022 DeepMind Gumbel AlphaZero Tree Search (`mctx`, Danihelka et al., ICLR 2022).
//!
//! **Status: Active unified search engine** used by both batched self-play training
//! ([`crate::training`]) and online batched Determinized ONNX inference
//! ([`run_determinized_gumbel_mcts`]).
//!
//! # Module Layout
//! 1. **Public Contracts**: [`SearchState`], [`GumbelConfig`], [`SearchOutcome`], [`RootStats`].
//! 2. **Core Gumbel AlphaZero Algorithm Primitives**: Pure, single-responsibility math functions
//!    for value normalization, `v_mix` completion (Eq. 33), `mctx` min-max Q rescaling,
//!    improved policy $\pi'$ (Eq. 11), interior selection (Eq. 12), Gumbel-Top-m sampling,
//!    and Sequential Halving scheduling/pruning — shared by both single-tree and multi-world search.
//! 3. **Arena-Backed Search Tree (`GNode` / `GumbelTree`)**: Pause-and-resume state machine so
//!    batched GPU/CPU runners can step many trees in lockstep with one batched NN forward per ply.
//! 4. **Online Batched Determinized Search (`run_determinized_gumbel_mcts`)**: Runs `K` parallel
//!    determinized worlds in lockstep and pools their root statistics through the same Q-rescaling
//!    primitives used by single-world search.

use std::future::Future;

use rand::Rng;
use rand::rngs::StdRng;

use crate::base::{NeuralState, RuleError};
use crate::mcts::{MAX_SEATS, rel_to_abs_zero_mean, softmax_in_place, softmax_into};

const NONE_NODE: u32 = u32::MAX;
/// Stack-allocated scratch capacity for zero-allocation interior MCTS selection
/// (covers all games with <= 128 legal moves per node; transparently falls back to heap above).
const STACK_ACTION_CAP: usize = 128;
/// Minimum Q-span floor for DeepMind `mctx` min-max Q rescaling (`rescale_values=True`),
/// preventing tiny floating-point noise from being amplified into huge logit shifts.
const Q_RESCALE_MIN_SPAN: f32 = 0.10;

// ======================================================================
// 1. Public Contracts
// ======================================================================

/// Borrowed view of a root node's `(legal_actions, centered_logits, visits, value_sum)`.
pub type RootStats<'a> = (&'a [usize], &'a [f32], &'a [u32], &'a [f32]);

/// Game-agnostic search state contract for zero-vtable batched tree search.
pub trait SearchState: Clone + Send {
    fn num_players(&self) -> usize;
    fn current_player_idx(&self) -> usize;
    fn is_over(&self) -> bool;
    fn round_num(&self) -> u32;
    fn action_dim(&self) -> usize;
    fn fallback_action_id(&self) -> usize;
    fn encode_obs(&self) -> Vec<f32>;
    /// Optional zero-allocation observation writer (writes directly into caller slice, e.g. pinned RAM).
    fn encode_obs_into(&self, out: &mut [f32]) {
        let v = self.encode_obs();
        out[..v.len()].copy_from_slice(&v);
    }
    fn legal_actions(&self) -> Vec<usize>;
    /// Optional zero-allocation legal action filler reusing `out`'s existing capacity.
    fn fill_legal_actions(&self, out: &mut Vec<usize>) {
        out.clear();
        out.extend(self.legal_actions());
    }
    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError>;
    fn terminal_values(&self) -> Vec<f32>;
    fn determinize(&self, viewer_idx: usize, rng: &mut StdRng) -> Self;
}

/// Hyperparameters controlling Gumbel AlphaZero root noise, Sequential Halving, and Q scaling.
#[derive(Debug, Clone, Copy)]
pub struct GumbelConfig {
    /// Total leaf-simulation budget for this search (0 = greedy neural policy, no search).
    pub num_sims: usize,
    /// Initial number of root actions kept by Gumbel-Top-m Sequential Halving (`m`).
    pub max_considered: usize,
    /// Visit offset `c_visit` in monotonic Q scaling `sigma(q) = (c_visit + max_N) * c_scale * q`.
    pub c_visit: f32,
    /// Scale multiplier `c_scale` in monotonic Q scaling.
    pub c_scale: f32,
    /// Whether to add Gumbel(0, 1) exploration noise at root (true for self-play, false for eval/serving).
    pub add_gumbel: bool,
    /// Optional round threshold after which root Gumbel noise scales down to `gumbel_late_scale`.
    /// `None` keeps unattenuated (`1.0`) root noise across all rounds (game-agnostic default).
    pub gumbel_decay_round: Option<u32>,
    /// Multiplier applied to root Gumbel noise when `round_num > gumbel_decay_round`.
    pub gumbel_late_scale: f32,
}

impl GumbelConfig {
    /// Effective root Gumbel noise multiplier for `round_num` (0.0 when `add_gumbel` is false).
    #[inline]
    pub fn gumbel_scale_for_round(self, round_num: u32) -> f32 {
        if !self.add_gumbel {
            return 0.0;
        }
        match self.gumbel_decay_round {
            Some(decay_round) if round_num > decay_round => self.gumbel_late_scale.max(0.0),
            _ => 1.0,
        }
    }
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            num_sims: 32,
            max_considered: 8,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: true,
            gumbel_decay_round: None,
            gumbel_late_scale: 1.0,
        }
    }
}

/// Completed move-search result emitted once a [`GumbelTree`] finishes all simulations.
pub struct SearchOutcome {
    /// Selected legal action ID in `0..action_dim`.
    pub action_id: usize,
    /// Full-width improved policy target `pi'` over `0..action_dim` (zeros on illegal actions).
    pub improved_pi: Vec<f32>,
    /// Acting seat's raw neural root value in `[-1, 1]` before tree backup.
    pub root_value_self: f32,
}

// ======================================================================
// 2. Core Gumbel AlphaZero Algorithm Primitives (Danihelka et al., ICLR 2022)
// ======================================================================

/// Run `f` with a zero-initialized `f32` scratch slice of length `k`, using a stack buffer
/// when `k <= STACK_ACTION_CAP` (zero heap allocation) and falling back to a `Vec` otherwise.
#[inline]
fn with_action_scratch<R>(k: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    let mut stack_buf = [0.0f32; STACK_ACTION_CAP];
    let mut heap_buf = Vec::new();
    let buf: &mut [f32] = if k <= STACK_ACTION_CAP {
        &mut stack_buf[..k]
    } else {
        heap_buf.resize(k, 0.0);
        &mut heap_buf
    };
    f(buf)
}

/// Copy a variable-length terminal payoff vector into a fixed `[f32; MAX_SEATS]` array.
#[inline]
fn term_to_fixed(tv: &[f32]) -> [f32; MAX_SEATS] {
    let mut out = [0.0f32; MAX_SEATS];
    for (i, &v) in tv.iter().take(MAX_SEATS).enumerate() {
        out[i] = v;
    }
    out
}

/// Map a zero-mean value in `[-1, 1]` to the unit interval `[0, 1]` expected by `mctx` Q-completion.
#[inline]
fn value_to_unit_interval(v: f32) -> f32 {
    0.5 * (v.clamp(-1.0, 1.0) + 1.0)
}

/// Compute empirical mean Q-value in `[0, 1]` for a visited edge (`visits > 0`).
#[inline]
fn mean_q_unit(value_sum: f32, visits: u32) -> f32 {
    value_to_unit_interval(value_sum / (visits as f32))
}

/// Compute the monotonic Q-transform scale factor `(c_visit + max_visits) * c_scale`
/// (Danihelka et al., Eq. 8).
#[inline]
fn sigma_scale(c_visit: f32, c_scale: f32, max_visits: f32) -> f32 {
    (c_visit + max_visits) * c_scale
}

/// Sample a standard `Gumbel(0, 1)` variate via inverse CDF `-ln(-ln(U))`.
#[inline]
fn sample_gumbel(rng: &mut StdRng) -> f32 {
    let u: f32 = rng.random::<f32>().clamp(1e-7, 1.0 - 1e-7);
    -(-u.ln()).ln()
}

/// Fill `out` with `k` root Gumbel noise values scaled by `g_scale` (all zeros when `g_scale <= 0`).
fn sample_root_gumbel_into(k: usize, g_scale: f32, rng: &mut StdRng, out: &mut Vec<f32>) {
    out.clear();
    if g_scale > 0.0 {
        out.extend((0..k).map(|_| g_scale * sample_gumbel(rng)));
    } else {
        out.resize(k, 0.0);
    }
}

/// Extract logits for each legal action ID, sanitize non-finite values to `0.0`, and shift
/// by `-max_logit` so the maximum legal logit is `0.0` (numerically stable for softmax/scoring).
fn center_legal_logits_into(legal: &[usize], raw_logits: &[f32], out: &mut Vec<f32>) {
    out.clear();
    let mut max_l = f32::NEG_INFINITY;
    for &a in legal {
        let v = raw_logits.get(a).copied().unwrap_or(0.0);
        let v = if v.is_finite() { v } else { 0.0 };
        if v > max_l {
            max_l = v;
        }
        out.push(v);
    }
    if max_l.is_finite() {
        for l in out.iter_mut() {
            *l -= max_l;
        }
    }
}

/// Gumbel-Top-m candidate selection without replacement (ICLR 2022 Alg. 1):
/// sorts legal edge indices `0..k` by descending `gumbel[i] + logits[i]` and keeps the top
/// `m = clamp(max_considered, 2, k)` candidates for Sequential Halving.
fn select_top_m_gumbel_candidates(
    k: usize,
    logits: &[f32],
    gumbel: &[f32],
    max_considered: usize,
    out: &mut Vec<usize>,
) {
    out.clear();
    out.extend(0..k);
    out.sort_by(|&a, &b| {
        let sa = gumbel[a] + logits[a];
        let sb = gumbel[b] + logits[b];
        sb.total_cmp(&sa)
    });
    let m = max_considered.max(2).min(k);
    out.truncate(m);
}

/// Compute mixed root/node value `v_mix` (Danihelka et al., Eq. 33) in `[0, 1]`:
///
/// `v_mix = (v_raw + N * (sum_{visited} pi(a) q(a) / sum_{visited} pi(a))) / (1 + N)`
///
/// Blends the raw neural value `v_raw` with the prior-weighted average of visited Q-values.
/// Used to impute Completed Q-values for unvisited actions. `total_visits_f` is `total_visits`
/// for a single tree, or the per-world average visit count when pooling across `K` worlds.
#[inline]
fn compute_mixed_value(
    raw_value: f32,
    priors: &[f32],
    visits: &[u32],
    value_sum: &[f32],
    total_visits_f: f32,
) -> f32 {
    let v_raw = value_to_unit_interval(raw_value);
    let mut sum_pi = 0.0f32;
    let mut sum_pi_q = 0.0f32;

    for i in 0..priors.len() {
        let n = visits[i];
        if n > 0 {
            let q = mean_q_unit(value_sum[i], n);
            sum_pi += priors[i];
            sum_pi_q += priors[i] * q;
        }
    }

    if total_visits_f > 0.0 && sum_pi > 1e-8 {
        (v_raw + total_visits_f * (sum_pi_q / sum_pi)) / (1.0 + total_visits_f)
    } else {
        v_raw
    }
}

/// Write Completed Q-values with DeepMind `mctx` min-max rescaling (`rescale_values=True`)
/// into `out[..k]`:
/// 1. Visited edges use empirical `mean_q_unit(value_sum[i], visits[i])`; unvisited edges use `v_mix`.
/// 2. All `k` values are rescaled to `(q - min_q) / max(max_q - min_q, Q_RESCALE_MIN_SPAN)`.
///
/// Shared identically by single-tree `GNode::completed_q_into` and multi-world pooling.
#[inline]
fn completed_q_rescaled_into(
    raw_value: f32,
    priors: &[f32],
    visits: &[u32],
    value_sum: &[f32],
    total_visits_f: f32,
    out: &mut [f32],
) {
    let k = priors.len();
    debug_assert!(out.len() >= k);
    let v_mix = compute_mixed_value(raw_value, priors, visits, value_sum, total_visits_f);

    let mut min_q = v_mix;
    let mut max_q = v_mix;
    for i in 0..k {
        let n = visits[i];
        let q = if n > 0 {
            mean_q_unit(value_sum[i], n)
        } else {
            v_mix
        };
        out[i] = q;
        if q < min_q {
            min_q = q;
        }
        if q > max_q {
            max_q = q;
        }
    }

    let inv_span = 1.0 / (max_q - min_q).max(Q_RESCALE_MIN_SPAN);
    for q in &mut out[..k] {
        *q = (*q - min_q) * inv_span;
    }
}

/// Compute the Gumbel AlphaZero improved policy `pi' = softmax(logits + scale * rescaled_q)`
/// in-place into `buf` (which initially holds `rescaled_q[..k]`; Danihelka et al., Eq. 11).
#[inline]
fn improved_policy_from_rescaled_q_in_place(logits: &[f32], scale: f32, buf: &mut [f32]) {
    for (slot, &lg) in buf.iter_mut().zip(logits.iter()) {
        *slot = lg + scale * (*slot);
    }
    softmax_in_place(buf);
}

/// Deterministic interior node selection (`mctx`, Eq. 12):
/// chooses `argmax_i (improved_pi[i] - visits[i] / (1 + total_visits))` so visit frequencies
/// track the improved policy without requiring extra exploration noise inside the tree.
#[inline]
fn select_interior_action(improved_pi: &[f32], visits: &[u32], total_visits: u32) -> usize {
    let denom = 1.0 + total_visits as f32;
    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for (i, &p) in improved_pi.iter().enumerate() {
        let s = p - (visits[i] as f32) / denom;
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    best_i
}

/// Minimum simulations reserved for all subsequent Sequential Halving phases after shrinking `k`
/// (ensures every later halving stage gets at least 1 visit per surviving candidate).
fn sequential_halving_future_min_visits(mut active_k: usize) -> usize {
    let mut total = 0usize;
    while active_k > 2 {
        active_k = active_k.div_ceil(2);
        total += active_k;
    }
    total
}

/// Compute the per-candidate visit target for the current Sequential Halving phase.
///
/// - When `active_k <= 2` (final showdown), splits all remaining budget evenly across finalists.
/// - Otherwise divides `total_budget / (num_phases * active_k)`, capped so enough budget remains
///   for later halving rounds.
fn sequential_halving_phase_visits(
    active_k: usize,
    total_budget: usize,
    remaining_sims: usize,
    num_phases: usize,
) -> usize {
    if active_k <= 2 {
        remaining_sims.div_ceil(active_k.max(1)).max(1)
    } else {
        let future_min = sequential_halving_future_min_visits(active_k);
        let usable = remaining_sims.saturating_sub(future_min);
        let ideal = (total_budget / (num_phases.max(1) * active_k)).max(1);
        ideal.min((usable / active_k).max(1))
    }
}

/// Rank surviving root candidates by descending Gumbel + logit + `sigma(completed_q)` score
/// and prune the bottom half (`next_k = 1` if `len <= 2`, else `ceil(len / 2)`), matching
/// `sequential_halving_future_min_visits` and `ceil(log2(m))` so non-power-of-two `m` (e.g. `6 -> 3 -> 2 -> 1`)
/// never drops the final showdown phase.
fn prune_sequential_halving(
    active: &mut Vec<usize>,
    logits: &[f32],
    gumbel: &[f32],
    rescaled_q: &[f32],
    scale: f32,
) {
    active.sort_by(|&a, &b| {
        let sa = gumbel[a] + logits[a] + scale * rescaled_q[a];
        let sb = gumbel[b] + logits[b] + scale * rescaled_q[b];
        sb.total_cmp(&sa)
    });
    let next_k = if active.len() <= 2 {
        1
    } else {
        active.len().div_ceil(2)
    };
    active.truncate(next_k);
}

/// Pick the winning edge index among `candidates` maximizing
/// `gumbel[i] + logits[i] + scale * rescaled_q[i]` (where `gumbel` may be omitted / `None`
/// for deterministic multi-world evaluation).
fn pick_best_scored_edge(
    candidates: &[usize],
    logits: &[f32],
    gumbel: Option<&[f32]>,
    rescaled_q: &[f32],
    scale: f32,
) -> usize {
    candidates
        .iter()
        .copied()
        .max_by(|&a, &b| {
            let ga = gumbel.map_or(0.0, |g| g[a]);
            let gb = gumbel.map_or(0.0, |g| g[b]);
            let sa = ga + logits[a] + scale * rescaled_q[a];
            let sb = gb + logits[b] + scale * rescaled_q[b];
            sa.total_cmp(&sb)
        })
        .unwrap_or(0)
}

/// Scatter a compact legal-action distribution `probs[..legal.len()]` into a full-width
/// `action_dim` policy vector (zeros on illegal actions).
fn scatter_legal_policy(legal: &[usize], probs: &[f32], action_dim: usize) -> Vec<f32> {
    let mut pi = vec![0.0f32; action_dim];
    for (&act, &p) in legal.iter().zip(probs.iter()) {
        if act < action_dim {
            pi[act] = p;
        }
    }
    pi
}

// ======================================================================
// 3. Arena-Backed Gumbel AlphaZero Tree (`GNode` / `GumbelTree`)
// ======================================================================

struct GNode<S: SearchState> {
    state: S,
    actor_idx: usize,
    legal: Vec<usize>,
    logits: Vec<f32>,
    priors: Vec<f32>,
    visits: Vec<u32>,
    value_sum: Vec<f32>,
    children: Vec<u32>,
    total_visits: u32,
    raw_value: f32,
}

impl<S: SearchState> GNode<S> {
    fn from_eval(state: S, raw_logits: &[f32], abs_vals: &[f32; MAX_SEATS]) -> Self {
        let mut node = Self {
            actor_idx: 0,
            state,
            legal: Vec::with_capacity(32),
            logits: Vec::with_capacity(32),
            priors: Vec::with_capacity(32),
            visits: Vec::with_capacity(32),
            value_sum: Vec::with_capacity(32),
            children: Vec::with_capacity(32),
            total_visits: 0,
            raw_value: 0.0,
        };
        node.populate_from_eval(raw_logits, abs_vals);
        node
    }

    fn reset_from_eval(&mut self, state: S, raw_logits: &[f32], abs_vals: &[f32; MAX_SEATS]) {
        self.state = state;
        self.populate_from_eval(raw_logits, abs_vals);
    }

    fn populate_from_eval(&mut self, raw_logits: &[f32], abs_vals: &[f32; MAX_SEATS]) {
        self.actor_idx = self.state.current_player_idx();
        self.state.fill_legal_actions(&mut self.legal);
        let k = self.legal.len();

        center_legal_logits_into(&self.legal, raw_logits, &mut self.logits);
        self.priors.resize(k, 0.0);
        softmax_into(&self.logits, 1.0, &mut self.priors);
        self.visits.clear();
        self.visits.resize(k, 0);
        self.value_sum.clear();
        self.value_sum.resize(k, 0.0);
        self.children.clear();
        self.children.resize(k, NONE_NODE);
        self.total_visits = 0;
        self.raw_value = abs_vals[self.actor_idx];
    }

    /// Zero-allocation Completed Q-values via [`completed_q_rescaled_into`] written into `out[..k]`.
    /// Returns the `sigma_scale` factor `(c_visit + max_v) * c_scale`.
    #[inline]
    fn completed_q_into(&self, c_visit: f32, c_scale: f32, out: &mut [f32]) -> f32 {
        let max_v = self.visits.iter().copied().max().unwrap_or(0) as f32;
        completed_q_rescaled_into(
            self.raw_value,
            &self.priors,
            &self.visits,
            &self.value_sum,
            self.total_visits as f32,
            out,
        );
        sigma_scale(c_visit, c_scale, max_v)
    }

    /// Deterministic interior selection (`mctx` Eq. 12) using zero-allocation stack scratch.
    #[inline]
    fn select_interior_edge(&self, c_visit: f32, c_scale: f32) -> usize {
        let k = self.legal.len();
        with_action_scratch(k, |buf| {
            let scale = self.completed_q_into(c_visit, c_scale, buf);
            improved_policy_from_rescaled_q_in_place(&self.logits, scale, buf);
            select_interior_action(buf, &self.visits, self.total_visits)
        })
    }
}

struct PendingLeaf<S: SearchState> {
    parent_idx: usize,
    edge_i: usize,
    next_state: S,
}

enum SearchStateMachine<S: SearchState> {
    Idle,
    AwaitRoot { det_state: S },
    AwaitLeaf { pending: PendingLeaf<S> },
}

/// Reusable arena-backed Gumbel AlphaZero search tree for a single active game slot.
///
/// Reuses both node storage (`Vec<GNode<S>>` slab + inner `Vec` capacities) and traversal
/// scratch path across moves to keep per-ply heap allocations at zero in steady state.
pub struct GumbelTree<S: SearchState> {
    nodes: Vec<GNode<S>>,
    node_count: usize,
    gumbel: Vec<f32>,
    active: Vec<usize>,
    scratch_path: Vec<(usize, usize)>,
    num_phases: usize,
    sims_done: usize,
    phase_cursor: usize,
    phase_visits_done: usize,
    phase_visits_target: usize,
    state: SearchStateMachine<S>,
}

impl<S: SearchState> Default for GumbelTree<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: SearchState> GumbelTree<S> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(65),
            node_count: 0,
            gumbel: Vec::with_capacity(32),
            active: Vec::with_capacity(16),
            scratch_path: Vec::with_capacity(16),
            num_phases: 1,
            sims_done: 0,
            phase_cursor: 0,
            phase_visits_done: 0,
            phase_visits_target: 0,
            state: SearchStateMachine::Idle,
        }
    }

    pub fn reset(&mut self) {
        self.node_count = 0;
        self.gumbel.clear();
        self.active.clear();
        self.scratch_path.clear();
        self.sims_done = 0;
        self.phase_cursor = 0;
        self.phase_visits_done = 0;
        self.phase_visits_target = 0;
        self.state = SearchStateMachine::Idle;
    }

    #[inline]
    fn alloc_node(&mut self, state: S, raw_logits: &[f32], abs_vals: &[f32; MAX_SEATS]) -> u32 {
        let idx = self.node_count;
        if idx < self.nodes.len() {
            self.nodes[idx].reset_from_eval(state, raw_logits, abs_vals);
        } else {
            self.nodes.push(GNode::from_eval(state, raw_logits, abs_vals));
        }
        self.node_count += 1;
        idx as u32
    }

    /// Determinize hidden info for the current actor and write the root observation into `obs_out`.
    pub fn start_root_into(&mut self, real_state: &S, rng: &mut StdRng, obs_out: &mut [f32]) {
        self.reset();
        let det = real_state.determinize(real_state.current_player_idx(), rng);
        det.encode_obs_into(obs_out);
        self.state = SearchStateMachine::AwaitRoot { det_state: det };
    }

    /// Determinize hidden info for the current actor and return the root observation to evaluate.
    pub fn start_root(&mut self, real_state: &S, rng: &mut StdRng) -> Vec<f32> {
        self.reset();
        let det = real_state.determinize(real_state.current_player_idx(), rng);
        let obs = det.encode_obs();
        self.state = SearchStateMachine::AwaitRoot { det_state: det };
        obs
    }

    /// Return root `(legal_actions, centered_logits, visits, value_sum)` for multi-world aggregation.
    pub fn root_stats(&self) -> Option<RootStats<'_>> {
        if self.node_count == 0 {
            return None;
        }
        let root = &self.nodes[0];
        Some((&root.legal, &root.logits, &root.visits, &root.value_sum))
    }

    /// Feed neural eval `(logits, rel_vals)` and advance until either another leaf observation
    /// is written into `obs_out` (`Ok(())`) or the move search completes (`Err(SearchOutcome)`).
    pub fn feed_eval_into(
        &mut self,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        rng: &mut StdRng,
        obs_out: &mut [f32],
    ) -> Result<(), SearchOutcome> {
        self.ingest_eval(raw_logits, rel_vals, num_players, cfg, rng)?;
        let leaf = self.advance_to_pending_leaf(cfg)?;
        leaf.encode_obs_into(obs_out);
        Ok(())
    }

    /// Feed neural eval `(logits, rel_vals)` and advance until either another leaf observation
    /// is needed (`Ok(obs)`) or the move search completes (`Err(SearchOutcome)`).
    pub fn feed_eval(
        &mut self,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        rng: &mut StdRng,
    ) -> Result<Vec<f32>, SearchOutcome> {
        self.ingest_eval(raw_logits, rel_vals, num_players, cfg, rng)?;
        let leaf = self.advance_to_pending_leaf(cfg)?;
        Ok(leaf.encode_obs())
    }

    /// Ingest the neural evaluation for whichever node (root or pending leaf) the tree is awaiting.
    fn ingest_eval(
        &mut self,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        rng: &mut StdRng,
    ) -> Result<(), SearchOutcome> {
        match std::mem::replace(&mut self.state, SearchStateMachine::Idle) {
            SearchStateMachine::AwaitRoot { det_state } => {
                self.init_root_from_eval(det_state, raw_logits, rel_vals, num_players, cfg, rng)
            }
            SearchStateMachine::AwaitLeaf { pending } => {
                self.expand_pending_leaf(pending, raw_logits, rel_vals, num_players);
                Ok(())
            }
            SearchStateMachine::Idle => unreachable!("feed_eval called while Idle"),
        }
    }

    /// Initialize root node from its neural eval, short-circuit trivial/0-sim roots, and set up
    /// Gumbel-Top-m candidates and the initial Sequential Halving schedule.
    fn init_root_from_eval(
        &mut self,
        det_state: S,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        rng: &mut StdRng,
    ) -> Result<(), SearchOutcome> {
        let actor_idx = det_state.current_player_idx();
        let action_dim = det_state.action_dim();
        let fallback = det_state.fallback_action_id();
        let abs_vals = rel_to_abs_zero_mean(rel_vals, actor_idx, num_players);
        self.alloc_node(det_state, raw_logits, &abs_vals);

        let root = &self.nodes[0];
        let k = root.legal.len();
        let root_v = root.raw_value;

        if k == 0 {
            return Err(SearchOutcome {
                action_id: fallback,
                improved_pi: vec![0.0; action_dim],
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
            return Err(SearchOutcome {
                action_id: root.legal[best_i],
                improved_pi: scatter_legal_policy(&root.legal, &root.priors, action_dim),
                root_value_self: root_v,
            });
        }

        let g_scale = cfg.gumbel_scale_for_round(root.state.round_num());
        sample_root_gumbel_into(k, g_scale, rng, &mut self.gumbel);
        select_top_m_gumbel_candidates(
            k,
            &self.nodes[0].logits,
            &self.gumbel,
            cfg.max_considered,
            &mut self.active,
        );

        let m = self.active.len();
        self.num_phases = ((m as f32).log2().ceil() as usize).max(1);
        self.sims_done = 0;
        self.phase_cursor = 0;
        self.phase_visits_done = 0;
        self.phase_visits_target =
            sequential_halving_phase_visits(m, cfg.num_sims, cfg.num_sims, self.num_phases);
        Ok(())
    }

    /// Link a newly evaluated leaf node under its parent edge and backpropagate its values.
    fn expand_pending_leaf(
        &mut self,
        pending: PendingLeaf<S>,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
    ) {
        let actor_idx = pending.next_state.current_player_idx();
        let abs_vals = rel_to_abs_zero_mean(rel_vals, actor_idx, num_players);
        let new_idx = self.alloc_node(pending.next_state, raw_logits, &abs_vals);
        self.nodes[pending.parent_idx].children[pending.edge_i] = new_idx;
        self.backup_scratch_path(&abs_vals);
        self.sims_done += 1;
    }

    /// Backpropagate per-seat zero-mean values along the current traversal path (`scratch_path`).
    #[inline]
    fn backup_scratch_path(&mut self, abs_vals: &[f32; MAX_SEATS]) {
        for &(node_idx, edge_i) in &self.scratch_path {
            let node = &mut self.nodes[node_idx];
            node.total_visits += 1;
            node.visits[edge_i] += 1;
            node.value_sum[edge_i] += abs_vals[node.actor_idx];
        }
    }

    /// If the current Sequential Halving phase reached its visit target, prune the bottom half of
    /// `self.active` and schedule the next phase. Returns `true` if `<= 1` finalist remains.
    fn maybe_advance_halving_phase(&mut self, cfg: GumbelConfig) -> bool {
        if self.phase_visits_done < self.phase_visits_target {
            return false;
        }
        let k = self.nodes[0].legal.len();
        with_action_scratch(k, |comp_q| {
            let scale = self.nodes[0].completed_q_into(cfg.c_visit, cfg.c_scale, comp_q);
            prune_sequential_halving(
                &mut self.active,
                &self.nodes[0].logits,
                &self.gumbel,
                comp_q,
                scale,
            );
        });
        if self.active.len() <= 1 {
            return true;
        }
        let remaining = cfg.num_sims.saturating_sub(self.sims_done);
        self.phase_cursor = 0;
        self.phase_visits_done = 0;
        self.phase_visits_target = sequential_halving_phase_visits(
            self.active.len(),
            cfg.num_sims,
            remaining,
            self.num_phases,
        );
        false
    }

    /// Pick the next root edge in round-robin order across the active Sequential Halving candidates.
    #[inline]
    fn next_root_candidate(&mut self) -> usize {
        let root_edge = self.active[self.phase_cursor];
        self.phase_cursor += 1;
        if self.phase_cursor >= self.active.len() {
            self.phase_cursor = 0;
            self.phase_visits_done += 1;
        }
        root_edge
    }

    /// Descend from `(root, root_edge)` using deterministic interior selection until reaching either:
    /// - an unexpanded non-terminal leaf: parks `SearchStateMachine::AwaitLeaf` and returns `true`;
    /// - a terminal/invalid state: backs up exact terminal payoffs immediately and returns `false`.
    fn descend_to_leaf(&mut self, root_edge: usize, cfg: GumbelConfig) -> bool {
        self.scratch_path.clear();
        let mut cur_node = 0usize;
        let mut cur_edge = root_edge;

        loop {
            self.scratch_path.push((cur_node, cur_edge));
            let child_u32 = self.nodes[cur_node].children[cur_edge];
            if child_u32 == NONE_NODE {
                let act = self.nodes[cur_node].legal[cur_edge];
                let mut next = self.nodes[cur_node].state.clone();
                if next.step_action(act).is_err() {
                    self.backup_scratch_path(&[-1.0; MAX_SEATS]);
                    self.sims_done += 1;
                    return false;
                }
                if next.is_over() {
                    let tv = term_to_fixed(&next.terminal_values());
                    self.backup_scratch_path(&tv);
                    self.sims_done += 1;
                    return false;
                }
                self.state = SearchStateMachine::AwaitLeaf {
                    pending: PendingLeaf {
                        parent_idx: cur_node,
                        edge_i: cur_edge,
                        next_state: next,
                    },
                };
                return true;
            }

            cur_node = child_u32 as usize;
            if self.nodes[cur_node].state.is_over() || self.nodes[cur_node].legal.is_empty() {
                let tv = term_to_fixed(&self.nodes[cur_node].state.terminal_values());
                self.backup_scratch_path(&tv);
                self.sims_done += 1;
                return false;
            }
            cur_edge = self.nodes[cur_node].select_interior_edge(cfg.c_visit, cfg.c_scale);
        }
    }

    /// Drive tree simulations forward until either a leaf needs neural evaluation (`Ok(&leaf)`)
    /// or the search budget/halving concludes (`Err(SearchOutcome)`).
    fn advance_to_pending_leaf(&mut self, cfg: GumbelConfig) -> Result<&S, SearchOutcome> {
        loop {
            if self.sims_done >= cfg.num_sims
                || self.active.len() <= 1
                || self.maybe_advance_halving_phase(cfg)
            {
                return Err(self.finalize_root(cfg));
            }

            let root_edge = self.next_root_candidate();
            if self.descend_to_leaf(root_edge, cfg) {
                if let SearchStateMachine::AwaitLeaf { pending } = &self.state {
                    return Ok(&pending.next_state);
                }
                unreachable!();
            }
        }
    }

    /// Select the final action among surviving Sequential Halving finalists and build the
    /// improved policy training target `pi'` over all legal root moves.
    fn finalize_root(&self, cfg: GumbelConfig) -> SearchOutcome {
        let root = &self.nodes[0];
        let k = root.legal.len();
        let action_dim = root.state.action_dim();

        let (best_edge, improved_pi) = with_action_scratch(k, |buf| {
            let scale = root.completed_q_into(cfg.c_visit, cfg.c_scale, buf);
            let best = pick_best_scored_edge(&self.active, &root.logits, Some(&self.gumbel), buf, scale);
            improved_policy_from_rescaled_q_in_place(&root.logits, scale, buf);
            (best, scatter_legal_policy(&root.legal, buf, action_dim))
        });

        SearchOutcome {
            action_id: root.legal[best_edge],
            improved_pi,
            root_value_self: root.raw_value,
        }
    }
}

// ======================================================================
// 4. Online Batched Determinized Gumbel MCTS over `dyn NeuralState`
// ======================================================================

struct BoxedNeuralState(Box<dyn NeuralState>);

impl Clone for BoxedNeuralState {
    fn clone(&self) -> Self {
        Self(self.0.clone_state())
    }
}

impl SearchState for BoxedNeuralState {
    fn num_players(&self) -> usize {
        self.0.num_players()
    }

    fn current_player_idx(&self) -> usize {
        self.0.current_player_idx()
    }

    fn is_over(&self) -> bool {
        self.0.is_over()
    }

    fn round_num(&self) -> u32 {
        0
    }

    fn action_dim(&self) -> usize {
        self.0.action_dim()
    }

    fn fallback_action_id(&self) -> usize {
        self.0.legal_mask().iter().position(|&ok| ok).unwrap_or(0)
    }

    fn encode_obs(&self) -> Vec<f32> {
        self.0.encode_obs()
    }

    fn legal_actions(&self) -> Vec<usize> {
        legal_actions_from_mask(&self.0.legal_mask())
    }

    fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
        self.0.step_action(action_id)
    }

    fn terminal_values(&self) -> Vec<f32> {
        self.0.terminal_values()
    }

    fn determinize(&self, viewer_idx: usize, rng: &mut StdRng) -> Self {
        Self(self.0.determinize(viewer_idx, rng))
    }
}

/// Convert a boolean legal-action mask into a sorted list of legal action IDs.
fn legal_actions_from_mask(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect()
}

/// Pick the legal action with the highest raw neural logit (0-sim greedy policy).
fn argmax_legal_logit(legal: &[usize], logits: &[f32]) -> usize {
    legal
        .iter()
        .copied()
        .max_by(|&a, &b| {
            let la = logits.get(a).copied().unwrap_or(f32::NEG_INFINITY);
            let lb = logits.get(b).copied().unwrap_or(f32::NEG_INFINITY);
            la.total_cmp(&lb)
        })
        .unwrap_or(legal[0])
}

/// Partition total simulation budget evenly across `k_worlds` determinized trees and cap each
/// world's `max_considered` (`m`) according to its per-world budget so Sequential Halving builds
/// multi-ply depth instead of 1-visit breadth noise.
fn build_world_configs(cfg: GumbelConfig, num_determinizations: usize) -> Vec<GumbelConfig> {
    let k_worlds = num_determinizations.max(1).min(cfg.num_sims.max(1));
    let base_sims = cfg.num_sims / k_worlds;
    let rem_sims = cfg.num_sims % k_worlds;
    (0..k_worlds)
        .map(|w| {
            let sims_w = base_sims + usize::from(w < rem_sims);
            let m_cap = if sims_w >= 48 {
                cfg.max_considered
            } else if sims_w >= 24 {
                cfg.max_considered.min(6)
            } else {
                cfg.max_considered.min(4)
            };
            GumbelConfig {
                num_sims: sims_w,
                max_considered: m_cap.min(sims_w.max(2)),
                ..cfg
            }
        })
        .collect()
}

/// Pre-extracted root dimensions, legal moves, and encoded observation shared by sync and async
/// determinized Gumbel MCTS entry points.
struct DeterminizedRootMeta {
    legal: Vec<usize>,
    obs_dim: usize,
    action_dim: usize,
    num_players: usize,
    root_actor: usize,
    root_obs: Vec<f32>,
}

/// Extract root metadata and observation, or short-circuit with `Err(action_id)` when `<= 1`
/// legal action exists.
fn prepare_determinized_root(root_state: &dyn NeuralState) -> Result<DeterminizedRootMeta, usize> {
    let legal = legal_actions_from_mask(&root_state.legal_mask());
    if legal.is_empty() {
        return Err(0);
    }
    if legal.len() == 1 {
        return Err(legal[0]);
    }
    Ok(DeterminizedRootMeta {
        legal,
        obs_dim: root_state.obs_dim(),
        action_dim: root_state.action_dim(),
        num_players: root_state.num_players(),
        root_actor: root_state.current_player_idx(),
        root_obs: root_state.encode_obs(),
    })
}

/// Intermediate state for `K` determinized search trees stepped together in lockstep.
struct WorldBatchState {
    trees: Vec<GumbelTree<BoxedNeuralState>>,
    active: Vec<usize>,
    pending_obs: Vec<Vec<f32>>,
    winners: Vec<Option<usize>>,
}

impl WorldBatchState {
    /// Pack every active world's pending leaf observation contiguously into `flat_obs` and return
    /// the resulting batch size (`active.len()`).
    #[inline]
    fn pack_active_obs(&self, flat_obs: &mut Vec<f32>) -> usize {
        flat_obs.clear();
        for &w in &self.active {
            flat_obs.extend_from_slice(&self.pending_obs[w]);
        }
        self.active.len()
    }

    /// Feed a batched neural evaluation `(logits_flat, vals_flat)` back into all active worlds,
    /// recording completed world finalists and retiring finished trees from `self.active`.
    fn apply_eval_batch(
        &mut self,
        logits_flat: &[f32],
        vals_flat: &[f32],
        world_cfgs: &[GumbelConfig],
        meta: &DeterminizedRootMeta,
        rng: &mut StdRng,
        next_active: &mut Vec<usize>,
    ) {
        next_active.clear();
        for (i, &w) in self.active.iter().enumerate() {
            let l_start = i * meta.action_dim;
            let v_start = i * MAX_SEATS;
            let l_slice = logits_flat
                .get(l_start..l_start + meta.action_dim)
                .unwrap_or(&[]);
            let v_slice = vals_flat
                .get(v_start..v_start + MAX_SEATS)
                .unwrap_or(&[]);
            match self.trees[w].feed_eval(l_slice, v_slice, meta.num_players, world_cfgs[w], rng) {
                Ok(next_obs) => {
                    self.pending_obs[w] = next_obs;
                    next_active.push(w);
                }
                Err(outcome) => {
                    self.winners[w] = Some(outcome.action_id);
                }
            }
        }
        std::mem::swap(&mut self.active, next_active);
    }
}

/// Create `k_worlds` determinized root trees and seed all of them with the single shared root NN eval.
///
/// Viewer-visible root observations are identical across determinizations, so evaluating the root
/// once (`batch_size = 1`) avoids `k_worlds - 1` redundant root forward passes.
fn seed_determinized_worlds(
    root_state: &dyn NeuralState,
    world_cfgs: &[GumbelConfig],
    root_logits: &[f32],
    root_vals: &[f32],
    num_players: usize,
    rng: &mut StdRng,
) -> WorldBatchState {
    let k_worlds = world_cfgs.len();
    let root_boxed = BoxedNeuralState(root_state.clone_state());
    let mut trees: Vec<GumbelTree<BoxedNeuralState>> =
        (0..k_worlds).map(|_| GumbelTree::new()).collect();
    let mut active = Vec::with_capacity(k_worlds);
    let mut pending_obs = vec![Vec::new(); k_worlds];
    let mut winners = vec![None; k_worlds];

    for (w, tree) in trees.iter_mut().enumerate() {
        let _ = tree.start_root(&root_boxed, rng);
        match tree.feed_eval(root_logits, root_vals, num_players, world_cfgs[w], rng) {
            Ok(next_obs) => {
                pending_obs[w] = next_obs;
                active.push(w);
            }
            Err(outcome) => {
                winners[w] = Some(outcome.action_id);
            }
        }
    }

    WorldBatchState {
        trees,
        active,
        pending_obs,
        winners,
    }
}

/// Advance all active determinized worlds in lockstep: packs every active world's pending leaf
/// observation into one contiguous `[active.len(), obs_dim]` batch, runs a single `eval_batch`
/// call per ply, feeds each world's slice back, and retires worlds as they complete.
fn run_lockstep_world_expansion<F>(
    batch: &mut WorldBatchState,
    world_cfgs: &[GumbelConfig],
    meta: &DeterminizedRootMeta,
    rng: &mut StdRng,
    eval_batch: &mut F,
) where
    F: FnMut(&[f32], usize) -> (Vec<f32>, Vec<f32>),
{
    let k_worlds = world_cfgs.len();
    let mut flat_obs = Vec::with_capacity(k_worlds * meta.obs_dim);
    let mut next_active = Vec::with_capacity(k_worlds);

    while !batch.active.is_empty() {
        let bsz = batch.pack_active_obs(&mut flat_obs);
        let (logits_flat, vals_flat) = eval_batch(&flat_obs, bsz);
        batch.apply_eval_batch(
            &logits_flat,
            &vals_flat,
            world_cfgs,
            meta,
            rng,
            &mut next_active,
        );
    }
}

/// Async sibling of [`run_lockstep_world_expansion`] that suspends at `.await` on each batched
/// neural evaluation and short-circuits immediately on the first inference error.
async fn run_lockstep_world_expansion_async<F, Fut, E>(
    batch: &mut WorldBatchState,
    world_cfgs: &[GumbelConfig],
    meta: &DeterminizedRootMeta,
    rng: &mut StdRng,
    eval_batch: &mut F,
) -> Result<(), E>
where
    F: FnMut(Vec<f32>, usize) -> Fut,
    Fut: Future<Output = Result<(Vec<f32>, Vec<f32>), E>>,
{
    let mut next_active = Vec::with_capacity(world_cfgs.len());

    while !batch.active.is_empty() {
        let mut flat_obs = Vec::with_capacity(batch.active.len() * meta.obs_dim);
        let bsz = batch.pack_active_obs(&mut flat_obs);
        let (logits_flat, vals_flat) = eval_batch(flat_obs, bsz).await?;
        batch.apply_eval_batch(
            &logits_flat,
            &vals_flat,
            world_cfgs,
            meta,
            rng,
            &mut next_active,
        );
    }
    Ok(())
}

/// Root search statistics aggregated across `K` determinized worlds, aligned 1:1 with `legal[0..k]`.
struct PooledWorldStats {
    centered_logits: Vec<f32>,
    visits: Vec<u32>,
    value_sum: Vec<f32>,
    finalist_votes: Vec<u32>,
    max_visits: u32,
    total_visits: u32,
}

/// Pool root centered logits, visit counts, value sums, and per-world finalist votes across all
/// determinized trees into compact slices indexed by `0..legal.len()`.
fn pool_world_root_stats(
    legal: &[usize],
    action_dim: usize,
    trees: &[GumbelTree<BoxedNeuralState>],
    world_winners: &[Option<usize>],
) -> PooledWorldStats {
    let k = legal.len();
    let mut action_to_edge = vec![usize::MAX; action_dim];
    for (edge_i, &act) in legal.iter().enumerate() {
        if act < action_dim {
            action_to_edge[act] = edge_i;
        }
    }

    let mut centered_logits = vec![0.0f32; k];
    let mut visits = vec![0u32; k];
    let mut value_sum = vec![0.0f32; k];
    let mut finalist_votes = vec![0u32; k];

    for (w, tree) in trees.iter().enumerate() {
        if let Some(act) = world_winners[w]
            && act < action_dim
        {
            let edge_i = action_to_edge[act];
            if edge_i < k {
                finalist_votes[edge_i] += 1;
            }
        }
        if let Some((t_legal, t_logits, t_visits, t_vsum)) = tree.root_stats() {
            for (((&act, &lg), &vis), &vs) in t_legal
                .iter()
                .zip(t_logits.iter())
                .zip(t_visits.iter())
                .zip(t_vsum.iter())
            {
                if act < action_dim {
                    let edge_i = action_to_edge[act];
                    if edge_i < k {
                        centered_logits[edge_i] = if lg.is_finite() { lg } else { 0.0 };
                        visits[edge_i] = visits[edge_i].saturating_add(vis);
                        value_sum[edge_i] += vs;
                    }
                }
            }
        }
    }

    let max_visits = visits.iter().copied().max().unwrap_or(0);
    let total_visits = visits.iter().copied().fold(0u32, u32::saturating_add);
    PooledWorldStats {
        centered_logits,
        visits,
        value_sum,
        finalist_votes,
        max_visits,
        total_visits,
    }
}

/// Restrict multi-world final selection to surviving Sequential Halving finalists
/// (`finalist_votes > 0` or `visits >= max_visits / 2`) so 1-visit pruned noise cannot win.
fn filter_pooled_finalists(pooled: &PooledWorldStats) -> Vec<usize> {
    let k = pooled.visits.len();
    let min_cand_vis = (pooled.max_visits / 2).max(1);
    let candidates: Vec<usize> = (0..k)
        .filter(|&i| pooled.finalist_votes[i] > 0 || pooled.visits[i] >= min_cand_vis)
        .collect();
    if candidates.is_empty() {
        (0..k).collect()
    } else {
        candidates
    }
}

/// Pick the final action across `K >= 2` determinized worlds using the exact same `v_mix` + `mctx`
/// min-max Q rescaling and `sigma_scale` formula as single-world [`GNode::completed_q_into`].
fn select_pooled_world_action(
    legal: &[usize],
    pooled: &PooledWorldStats,
    root_vals: &[f32],
    root_actor: usize,
    num_players: usize,
    k_worlds: usize,
    cfg: GumbelConfig,
) -> usize {
    let k = legal.len();
    let candidates = filter_pooled_finalists(pooled);
    let root_abs_vals = rel_to_abs_zero_mean(root_vals, root_actor, num_players);
    let root_raw_value = root_abs_vals[root_actor];

    let mut priors = vec![0.0f32; k];
    softmax_into(&pooled.centered_logits, 1.0, &mut priors);

    let avg_total_visits = (pooled.total_visits as f32) / (k_worlds as f32);
    let avg_max_visits = (pooled.max_visits as f32) / (k_worlds as f32);
    let scale = sigma_scale(cfg.c_visit, cfg.c_scale, avg_max_visits);

    let best_edge = with_action_scratch(k, |rescaled_q| {
        completed_q_rescaled_into(
            root_raw_value,
            &priors,
            &pooled.visits,
            &pooled.value_sum,
            avg_total_visits,
            rescaled_q,
        );
        pick_best_scored_edge(&candidates, &pooled.centered_logits, None, rescaled_q, scale)
    });
    legal.get(best_edge).copied().unwrap_or(legal[0])
}

/// Resolve the final action after all determinized worlds finish expanding: returns the direct
/// winner for `k_worlds == 1`, or pools root stats with `mctx` min-max Q rescaling for `k_worlds >= 2`.
fn finalize_determinized_worlds(
    meta: &DeterminizedRootMeta,
    batch: &WorldBatchState,
    root_vals: &[f32],
    k_worlds: usize,
    cfg: GumbelConfig,
) -> usize {
    if k_worlds == 1 {
        return batch.winners[0].unwrap_or(meta.legal[0]);
    }
    let pooled = pool_world_root_stats(&meta.legal, meta.action_dim, &batch.trees, &batch.winners);
    select_pooled_world_action(
        &meta.legal,
        &pooled,
        root_vals,
        meta.root_actor,
        meta.num_players,
        k_worlds,
        cfg,
    )
}

/// Run Determinized 2022 Gumbel AlphaZero search across `num_determinizations` parallel worlds,
/// batching leaf evaluations across active worlds into a single `eval_batch` call per ply.
///
/// `eval_batch(&flat_obs, batch_size)` receives a contiguous `[batch_size, obs_dim]` slice and
/// must return `(logits_flat [batch_size * action_dim], rel_values_flat [batch_size * MAX_SEATS])`.
///
/// High-level pipeline:
/// 1. Short-circuit 0/1 legal actions ([`prepare_determinized_root`]).
/// 2. Evaluate the viewer-invariant root observation once (`batch_size = 1`), handling `num_sims == 0`.
/// 3. Split simulation budget across `K` determinized worlds ([`build_world_configs`]) and seed
///    all worlds with the shared root evaluation ([`seed_determinized_worlds`]).
/// 4. Step all active worlds in lockstep with batched leaf evaluations ([`run_lockstep_world_expansion`]).
/// 5. Return the single-world finalist or pool visits/Q-values across worlds ([`finalize_determinized_worlds`]).
pub fn run_determinized_gumbel_mcts<F>(
    root_state: &dyn NeuralState,
    cfg: GumbelConfig,
    num_determinizations: usize,
    rng: &mut StdRng,
    mut eval_batch: F,
) -> usize
where
    F: FnMut(&[f32], usize) -> (Vec<f32>, Vec<f32>),
{
    let meta = match prepare_determinized_root(root_state) {
        Ok(m) => m,
        Err(action_id) => return action_id,
    };

    let (root_logits, root_vals) = eval_batch(&meta.root_obs, 1);
    if cfg.num_sims == 0 {
        return argmax_legal_logit(&meta.legal, &root_logits);
    }

    let world_cfgs = build_world_configs(cfg, num_determinizations);
    let mut batch = seed_determinized_worlds(
        root_state,
        &world_cfgs,
        &root_logits,
        &root_vals,
        meta.num_players,
        rng,
    );
    run_lockstep_world_expansion(&mut batch, &world_cfgs, &meta, rng, &mut eval_batch);
    finalize_determinized_worlds(&meta, &batch, &root_vals, world_cfgs.len(), cfg)
}

/// Async variant of [`run_determinized_gumbel_mcts`] for stateless remote GPU inference servers.
///
/// Runtime-agnostic (zero `tokio` dependency): uses only `std::future::Future`, suspends at
/// `.await` on every batched neural eval without holding CPU worker threads, and short-circuits
/// on the first `Err(E)` so callers can immediately fall back to heuristics.
pub async fn run_determinized_gumbel_mcts_async<F, Fut, E>(
    root_state: Box<dyn NeuralState>,
    cfg: GumbelConfig,
    num_determinizations: usize,
    rng: &mut StdRng,
    mut eval_batch: F,
) -> Result<usize, E>
where
    F: FnMut(Vec<f32>, usize) -> Fut,
    Fut: Future<Output = Result<(Vec<f32>, Vec<f32>), E>>,
{
    let mut meta = match prepare_determinized_root(root_state.as_ref()) {
        Ok(m) => m,
        Err(action_id) => return Ok(action_id),
    };

    let root_obs = std::mem::take(&mut meta.root_obs);
    let (root_logits, root_vals) = eval_batch(root_obs, 1).await?;
    if cfg.num_sims == 0 {
        return Ok(argmax_legal_logit(&meta.legal, &root_logits));
    }

    let world_cfgs = build_world_configs(cfg, num_determinizations);
    let mut batch = seed_determinized_worlds(
        root_state.as_ref(),
        &world_cfgs,
        &root_logits,
        &root_vals,
        meta.num_players,
        rng,
    );
    drop(root_state);
    run_lockstep_world_expansion_async(&mut batch, &world_cfgs, &meta, rng, &mut eval_batch)
        .await?;
    Ok(finalize_determinized_worlds(
        &meta,
        &batch,
        &root_vals,
        world_cfgs.len(),
        cfg,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn atomic_completed_q_blends_v_mix_and_rescales_with_floor() {
        // 3 legal actions: action 0 visited with +0.6 (unit 0.8), action 1 visited with -0.2 (unit 0.4),
        // action 2 unvisited -> imputed with v_mix; rescaled span = 0.4 -> [1.0, 0.0, mid].
        let priors = [0.5f32, 0.3, 0.2];
        let visits = [4u32, 2, 0];
        let value_sum = [2.4f32, -0.4, 0.0];
        let mut out = [0.0f32; 3];

        completed_q_rescaled_into(0.0, &priors, &visits, &value_sum, 6.0, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-5, "best visited Q must rescale to 1.0");
        assert!(out[1].abs() < 1e-5, "worst visited Q must rescale to 0.0");
        assert!(out[2] > 0.0 && out[2] < 1.0, "unvisited v_mix must lie strictly between min and max");

        // Tiny noise difference (0.02 < Q_RESCALE_MIN_SPAN=0.10) must be clamped by floor, not amplified to 1.0.
        let tight_visits = [2u32, 2];
        let tight_vsum = [0.04f32, 0.0]; // unit Q: 0.51 vs 0.50 (span 0.01)
        let mut tight_out = [0.0f32; 2];
        completed_q_rescaled_into(0.0, &[0.5, 0.5], &tight_visits, &tight_vsum, 4.0, &mut tight_out);
        assert!((tight_out[0] - 0.10).abs() < 1e-5, "span floor 0.10 must map 0.01 diff to 0.10");
        assert!(tight_out[1].abs() < 1e-5);
    }

    #[test]
    fn atomic_sequential_halving_and_world_configs_preserve_budget() {
        let cfg = GumbelConfig {
            num_sims: 65,
            max_considered: 8,
            ..GumbelConfig::default()
        };
        let worlds = build_world_configs(cfg, 2);
        assert_eq!(worlds.len(), 2);
        assert_eq!(worlds.iter().map(|c| c.num_sims).sum::<usize>(), 65);
        assert_eq!(worlds[0].num_sims, 33);
        assert_eq!(worlds[1].num_sims, 32);
        assert!(worlds.iter().all(|c| c.max_considered <= 6));

        // Phase target must leave enough budget for future halving rounds.
        let t = sequential_halving_phase_visits(8, 32, 32, 3);
        assert!(t >= 1 && t * 8 + sequential_halving_future_min_visits(8) <= 32);
    }

    #[derive(Clone)]
    struct ToyGame {
        step: u32,
        winner: Option<usize>,
    }

    impl SearchState for ToyGame {
        fn num_players(&self) -> usize { 2 }
        fn current_player_idx(&self) -> usize { (self.step % 2) as usize }
        fn is_over(&self) -> bool { self.winner.is_some() }
        fn round_num(&self) -> u32 { self.step / 2 + 1 }
        fn action_dim(&self) -> usize { 4 }
        fn fallback_action_id(&self) -> usize { 0 }
        fn encode_obs(&self) -> Vec<f32> { vec![self.step as f32] }
        fn legal_actions(&self) -> Vec<usize> {
            if self.winner.is_some() { vec![] } else { vec![0, 1, 2, 3] }
        }
        fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
            // Action 2 wins immediately for current player; others lose next ply
            let actor = (self.step % 2) as usize;
            if action_id == 2 {
                self.winner = Some(actor);
            } else if self.step >= 3 {
                self.winner = Some(1 - actor);
            }
            self.step += 1;
            Ok(())
        }
        fn terminal_values(&self) -> Vec<f32> {
            match self.winner {
                Some(0) => vec![1.0, -1.0],
                Some(1) => vec![-1.0, 1.0],
                _ => vec![0.0, 0.0],
            }
        }
        fn determinize(&self, _viewer_idx: usize, _rng: &mut StdRng) -> Self { self.clone() }
    }

    #[test]
    fn gumbel_tree_finds_winning_move_and_sharpens_improved_pi() {
        let mut rng = StdRng::seed_from_u64(42);
        let state = ToyGame { step: 0, winner: None };
        let cfg = GumbelConfig {
            num_sims: 32,
            max_considered: 4,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };
        let mut tree = GumbelTree::new();
        let _root_obs = tree.start_root(&state, &mut rng);
        let uniform_logits = [0.0f32; 4];
        let zero_vals = [0.0f32; MAX_SEATS];

        let mut res = tree.feed_eval(&uniform_logits, &zero_vals, 2, cfg, &mut rng);
        while res.is_ok() {
            res = tree.feed_eval(&uniform_logits, &zero_vals, 2, cfg, &mut rng);
        }
        let outcome = res.err().unwrap();
        assert_eq!(outcome.action_id, 2, "must pick immediate winning move");
        assert!(
            outcome.improved_pi[2] > 0.85,
            "rescaled sigma(q) must sharply concentrate improved_pi (got {:.3})",
            outcome.improved_pi[2]
        );
    }

    impl NeuralState for ToyGame {
        fn game_name(&self) -> &'static str { "ToyGame" }
        fn obs_dim(&self) -> usize { 1 }
        fn action_dim(&self) -> usize { 4 }
        fn num_players(&self) -> usize { 2 }
        fn current_player_idx(&self) -> usize { (self.step % 2) as usize }
        fn is_over(&self) -> bool { self.winner.is_some() }
        fn encode_obs(&self) -> Vec<f32> { vec![self.step as f32] }
        fn legal_mask(&self) -> Vec<bool> { vec![self.winner.is_none(); 4] }
        fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
            SearchState::step_action(self, action_id)
        }
        fn terminal_values(&self) -> Vec<f32> { SearchState::terminal_values(self) }
        fn action_to_json(&self, action_id: usize) -> serde_json::Value {
            serde_json::json!({ "id": action_id })
        }
        fn determinize(&self, _viewer_idx: usize, _rng: &mut dyn rand::RngCore) -> Box<dyn NeuralState> {
            Box::new(self.clone())
        }
        fn clone_state(&self) -> Box<dyn NeuralState> { Box::new(self.clone()) }
    }

    #[test]
    fn determinized_gumbel_batches_across_worlds_and_finds_win() {
        let mut rng = StdRng::seed_from_u64(7);
        let state = ToyGame { step: 0, winner: None };
        let cfg = GumbelConfig {
            num_sims: 32,
            max_considered: 4,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };
        let mut max_batch = 0usize;
        let chosen = run_determinized_gumbel_mcts(&state, cfg, 4, &mut rng, |_obs, bsz| {
            max_batch = max_batch.max(bsz);
            (vec![0.0; bsz * 4], vec![0.0; bsz * MAX_SEATS])
        });
        assert_eq!(chosen, 2, "must pick immediate winning move");
        assert_eq!(max_batch, 4, "must batch leaf evaluations across all 4 determinized worlds");
    }

    #[test]
    fn gumbel_scale_respects_config_decay_round() {
        let default_cfg = GumbelConfig::default();
        assert_eq!(default_cfg.gumbel_decay_round, None);
        assert_eq!(default_cfg.gumbel_scale_for_round(1), 1.0);
        assert_eq!(default_cfg.gumbel_scale_for_round(100), 1.0);

        let no_noise = GumbelConfig { add_gumbel: false, ..default_cfg };
        assert_eq!(no_noise.gumbel_scale_for_round(1), 0.0);

        let decayed = GumbelConfig {
            gumbel_decay_round: Some(12),
            gumbel_late_scale: 0.25,
            ..default_cfg
        };
        assert_eq!(decayed.gumbel_scale_for_round(1), 1.0);
        assert_eq!(decayed.gumbel_scale_for_round(12), 1.0);
        assert_eq!(decayed.gumbel_scale_for_round(13), 0.25);
    }

    #[derive(Clone)]
    struct BranchValueGame {
        depth: u32,
        first_choice: Option<usize>,
    }

    impl NeuralState for BranchValueGame {
        fn game_name(&self) -> &'static str { "BranchValueGame" }
        fn obs_dim(&self) -> usize { 2 }
        fn action_dim(&self) -> usize { 4 }
        fn num_players(&self) -> usize { 2 }
        fn current_player_idx(&self) -> usize { (self.depth % 2) as usize }
        fn is_over(&self) -> bool { self.depth >= 4 }
        fn encode_obs(&self) -> Vec<f32> {
            vec![self.depth as f32, self.first_choice.map(|c| c as f32).unwrap_or(-1.0)]
        }
        fn legal_mask(&self) -> Vec<bool> { vec![!self.is_over(); 4] }
        fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
            if self.depth == 0 {
                self.first_choice = Some(action_id);
            }
            self.depth += 1;
            Ok(())
        }
        fn terminal_values(&self) -> Vec<f32> {
            match self.first_choice {
                Some(1) => vec![0.12, -0.12],
                _ => vec![-0.12, 0.12],
            }
        }
        fn action_to_json(&self, action_id: usize) -> serde_json::Value {
            serde_json::json!({ "id": action_id })
        }
        fn determinize(&self, _viewer_idx: usize, _rng: &mut dyn rand::RngCore) -> Box<dyn NeuralState> {
            Box::new(self.clone())
        }
        fn clone_state(&self) -> Box<dyn NeuralState> { Box::new(self.clone()) }
    }

    #[test]
    fn determinized_gumbel_multiworld_rescales_q_consistently() {
        // Action 0 has a mistakenly higher prior logit (+0.8 over action 1), but search reveals
        // action 1 has +0.12 higher Q (raw Q: 0.56 vs 0.44). With `mctx` min-max rescaling,
        // both k_worlds=1 and k_worlds=2 must let search override the mistaken prior.
        let state = BranchValueGame { depth: 0, first_choice: None };
        let cfg = GumbelConfig {
            num_sims: 32,
            max_considered: 2,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };
        let eval = |obs_flat: &[f32], bsz: usize| {
            let mut logits = Vec::with_capacity(bsz * 4);
            let mut vals = Vec::with_capacity(bsz * MAX_SEATS);
            for i in 0..bsz {
                let depth = obs_flat[i * 2];
                let branch = obs_flat[i * 2 + 1];
                if depth == 0.0 {
                    logits.extend_from_slice(&[0.8, 0.0, -3.0, -3.0]);
                    vals.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
                } else {
                    // At depth 1 (opponent to move), relative value for actor is negated root value.
                    let root_v = if (branch - 1.0).abs() < 0.1 { 0.12 } else { -0.12 };
                    let sign = if (depth as u32) % 2 == 1 { -1.0 } else { 1.0 };
                    let v_actor = sign * root_v;
                    logits.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
                    vals.extend_from_slice(&[v_actor, -v_actor, 0.0, 0.0]);
                }
            }
            (logits, vals)
        };

        let mut rng1 = StdRng::seed_from_u64(11);
        let a_single = run_determinized_gumbel_mcts(&state, cfg, 1, &mut rng1, eval);
        let mut rng2 = StdRng::seed_from_u64(11);
        let a_multi = run_determinized_gumbel_mcts(&state, cfg, 2, &mut rng2, eval);

        assert_eq!(a_single, 1, "single-world Gumbel must pick higher-Q action 1");
        assert_eq!(a_multi, 1, "multi-world pooled Gumbel must rescale Q and pick action 1");

        // Verify zero-tokio async MCTS produces identical results and short-circuits on error.
        let mut rng_async = StdRng::seed_from_u64(11);
        let fut = run_determinized_gumbel_mcts_async(state.clone_state(), cfg, 2, &mut rng_async, |obs, bsz| {
            let res = eval(&obs, bsz);
            async move { Ok::<_, &'static str>(res) }
        });
        let a_async = poll_ready_once(fut).unwrap();
        assert_eq!(a_async, a_multi);

        let mut rng_err = StdRng::seed_from_u64(11);
        let mut calls = 0usize;
        let err_fut = run_determinized_gumbel_mcts_async(state.clone_state(), cfg, 2, &mut rng_err, |_obs, _bsz| {
            calls += 1;
            async move { Err::<(Vec<f32>, Vec<f32>), _>("infer offline") }
        });
        assert_eq!(poll_ready_once(err_fut), Err("infer offline"));
        assert_eq!(calls, 1, "async MCTS must short-circuit immediately on first eval error");
    }

    fn poll_ready_once<F: Future>(fut: F) -> F::Output {
        use std::task::{Context, Poll, Waker};
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("expected immediately ready future in sync test"),
        }
    }

    #[derive(Clone)]
    struct WideNonTerminalGame {
        depth: u32,
    }

    impl NeuralState for WideNonTerminalGame {
        fn game_name(&self) -> &'static str { "WideNonTerminalGame" }
        fn obs_dim(&self) -> usize { 1 }
        fn action_dim(&self) -> usize { 8 }
        fn num_players(&self) -> usize { 2 }
        fn current_player_idx(&self) -> usize { (self.depth % 2) as usize }
        fn is_over(&self) -> bool { self.depth >= 12 }
        fn encode_obs(&self) -> Vec<f32> { vec![self.depth as f32] }
        fn legal_mask(&self) -> Vec<bool> { vec![!self.is_over(); 8] }
        fn step_action(&mut self, _action_id: usize) -> Result<(), RuleError> {
            self.depth += 1;
            Ok(())
        }
        fn terminal_values(&self) -> Vec<f32> { vec![0.0, 0.0] }
        fn action_to_json(&self, action_id: usize) -> serde_json::Value {
            serde_json::json!({ "id": action_id })
        }
        fn determinize(&self, _viewer_idx: usize, _rng: &mut dyn rand::RngCore) -> Box<dyn NeuralState> {
            Box::new(self.clone())
        }
        fn clone_state(&self) -> Box<dyn NeuralState> { Box::new(self.clone()) }
    }

    #[test]
    fn sequential_halving_non_power_of_two_uses_full_sim_budget() {
        // Verify `6 -> 3 -> 2 -> 1` halving spends 100% of `num_sims` instead of stopping
        // prematurely at `3 / 2 = 1` (which previously wasted 17/32 sims per world).
        let state = WideNonTerminalGame { depth: 0 };
        let cfg = GumbelConfig {
            num_sims: 64,
            max_considered: 6,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };
        let mut total_rows = 0usize;
        let mut rng = StdRng::seed_from_u64(99);
        let _ = run_determinized_gumbel_mcts(&state, cfg, 2, &mut rng, |_obs, bsz| {
            total_rows += bsz;
            (vec![0.0; bsz * 8], vec![0.0; bsz * MAX_SEATS])
        });
        // 1 shared root eval + 2 worlds * 32 leaf evals = 65 exact rows.
        assert_eq!(total_rows, 65, "m=6 with 64 sims across 2 worlds must evaluate all 65 rows");

        // Also check odd `m = 5` (`5 -> 3 -> 2 -> 1`) single-world 24 sims -> 1 + 24 = 25 rows.
        let cfg5 = GumbelConfig { num_sims: 24, max_considered: 5, ..cfg };
        let mut rows5 = 0usize;
        let _ = run_determinized_gumbel_mcts(&state, cfg5, 1, &mut rng, |_obs, bsz| {
            rows5 += bsz;
            (vec![0.0; bsz * 8], vec![0.0; bsz * MAX_SEATS])
        });
        assert_eq!(rows5, 25, "m=5 with 24 sims must evaluate all 25 rows");
    }
}
