//! 2022 DeepMind Gumbel AlphaZero Tree Search (`mctx`, Danihelka et al., ICLR 2022).
//!
//! **Status: Active unified search engine** used by both batched self-play training
//! ([`crate::training`]) and online batched Determinized ONNX inference
//! ([`run_determinized_gumbel_mcts`]).
//!
//! Designed as a pause-and-resume state machine so batched GPU/CPU runners can step
//! multiple trees (or parallel determinized worlds) in lockstep with a single batched
//! neural network evaluation per search ply.

use rand::Rng;
use rand::rngs::StdRng;

use crate::base::{NeuralState, RuleError};
use crate::mcts::{MAX_SEATS, rel_to_abs_zero_mean, softmax_in_place, softmax_into};

const NONE_NODE: u32 = u32::MAX;
/// Stack-allocated scratch capacity for zero-allocation interior MCTS selection
/// (covers all games with <= 128 legal moves per node; transparently falls back to heap above).
const STACK_ACTION_CAP: usize = 128;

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

#[derive(Debug, Clone, Copy)]
pub struct GumbelConfig {
    pub num_sims: usize,
    pub max_considered: usize,
    pub c_visit: f32,
    pub c_scale: f32,
    pub add_gumbel: bool,
    /// Optional round threshold after which root Gumbel noise scales down to `gumbel_late_scale`.
    /// `None` keeps unattenuated (`1.0`) root noise across all rounds (game-agnostic default).
    pub gumbel_decay_round: Option<u32>,
    /// Multiplier applied to root Gumbel noise when `round_num > gumbel_decay_round`.
    pub gumbel_late_scale: f32,
}

impl GumbelConfig {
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

pub struct SearchOutcome {
    pub action_id: usize,
    pub improved_pi: Vec<f32>,
    pub root_value_self: f32,
}

#[inline]
fn term_to_fixed(tv: &[f32]) -> [f32; MAX_SEATS] {
    let mut out = [0.0f32; MAX_SEATS];
    for (i, &v) in tv.iter().take(MAX_SEATS).enumerate() {
        out[i] = v;
    }
    out
}

#[inline]
fn sample_gumbel(rng: &mut StdRng) -> f32 {
    let u: f32 = rng.random::<f32>().clamp(1e-7, 1.0 - 1e-7);
    -(-u.ln()).ln()
}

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

        self.logits.clear();
        let mut max_l = f32::NEG_INFINITY;
        for &a in &self.legal {
            let v = raw_logits.get(a).copied().unwrap_or(0.0);
            let v = if v.is_finite() { v } else { 0.0 };
            if v > max_l {
                max_l = v;
            }
            self.logits.push(v);
        }
        if max_l.is_finite() {
            for l in &mut self.logits {
                *l -= max_l;
            }
        }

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

    /// Zero-allocation Completed Q-values via `v_mix` (Danihelka et al. Eq. 33) + `mctx` min-max
    /// rescaling written directly into `out[..k]`. Returns `scale`.
    #[inline]
    fn completed_q_into(&self, c_visit: f32, c_scale: f32, out: &mut [f32]) -> f32 {
        let k = self.legal.len();
        debug_assert!(out.len() >= k);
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

        let mut min_q = v_mix;
        let mut max_q = v_mix;
        for i in 0..k {
            let n = self.visits[i];
            let q = if n > 0 {
                0.5 * ((self.value_sum[i] / (n as f32)).clamp(-1.0, 1.0) + 1.0)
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

        // DeepMind mctx `rescale_values=True` with safe floor to prevent amplifying tiny noise
        let inv_span = 1.0 / (max_q - min_q).max(0.10);
        for q in &mut out[..k] {
            *q = (*q - min_q) * inv_span;
        }
        (c_visit + max_v as f32) * c_scale
    }

    /// Zero-allocation improved policy `softmax(logits + sigma(completed_q))` written into `out[..k]`.
    #[inline]
    fn improved_policy_into(&self, c_visit: f32, c_scale: f32, out: &mut [f32]) {
        let k = self.legal.len();
        let scale = self.completed_q_into(c_visit, c_scale, &mut out[..k]);
        for i in 0..k {
            out[i] = self.logits[i] + scale * out[i];
        }
        softmax_in_place(&mut out[..k]);
    }

    /// Deterministic interior selection (`mctx` Eq. 12): `argmax_a (pi'(a) - N(a)/(1+sum N))`.
    /// Uses a stack-allocated `[f32; STACK_ACTION_CAP]` buffer (zero heap allocations for `k <= 128`).
    #[inline]
    fn select_interior_edge(&self, c_visit: f32, c_scale: f32) -> usize {
        let k = self.legal.len();
        let mut stack_buf = [0.0f32; STACK_ACTION_CAP];
        let mut heap_buf = Vec::new();
        let pi: &mut [f32] = if k <= STACK_ACTION_CAP {
            &mut stack_buf[..k]
        } else {
            heap_buf.resize(k, 0.0);
            &mut heap_buf
        };
        self.improved_policy_into(c_visit, c_scale, pi);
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

    /// Return root `(legal_actions, centered_logits, visits, value_sum)` for multi-world aggregation.
    pub fn root_stats(&self) -> Option<(&[usize], &[f32], &[u32], &[f32])> {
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

    fn ingest_eval(
        &mut self,
        raw_logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        rng: &mut StdRng,
    ) -> Result<(), SearchOutcome> {
        let prev = std::mem::replace(&mut self.state, SearchStateMachine::Idle);
        match prev {
            SearchStateMachine::AwaitRoot { det_state } => {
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
                    let mut pi = vec![0.0f32; action_dim];
                    for (&act, &p) in root.legal.iter().zip(root.priors.iter()) {
                        pi[act] = p;
                    }
                    return Err(SearchOutcome {
                        action_id: root.legal[best_i],
                        improved_pi: pi,
                        root_value_self: root_v,
                    });
                }

                let round_num = root.state.round_num();
                let g_scale = cfg.gumbel_scale_for_round(round_num);
                self.gumbel.clear();
                if g_scale > 0.0 {
                    self.gumbel.extend((0..k).map(|_| g_scale * sample_gumbel(rng)));
                } else {
                    self.gumbel.resize(k, 0.0);
                }

                self.active.clear();
                self.active.extend(0..k);
                let root_logits = &self.nodes[0].logits;
                let gumbel = &self.gumbel;
                self.active.sort_by(|&a, &b| {
                    let sa = gumbel[a] + root_logits[a];
                    let sb = gumbel[b] + root_logits[b];
                    sb.total_cmp(&sa)
                });
                let m = cfg.max_considered.max(2).min(k);
                self.active.truncate(m);

                self.num_phases = ((m as f32).log2().ceil() as usize).max(1);
                self.sims_done = 0;
                self.phase_cursor = 0;
                self.phase_visits_done = 0;
                self.phase_visits_target =
                    Self::compute_phase_target(m, cfg.num_sims, cfg.num_sims, self.num_phases);
            }
            SearchStateMachine::AwaitLeaf { pending } => {
                let actor_idx = pending.next_state.current_player_idx();
                let abs_vals = rel_to_abs_zero_mean(rel_vals, actor_idx, num_players);
                let new_idx = self.alloc_node(pending.next_state, raw_logits, &abs_vals);
                self.nodes[pending.parent_idx].children[pending.edge_i] = new_idx;
                self.backup_scratch_path(&abs_vals);
                self.sims_done += 1;
            }
            SearchStateMachine::Idle => unreachable!("feed_eval called while Idle"),
        }
        Ok(())
    }

    #[inline]
    fn backup_scratch_path(&mut self, abs_vals: &[f32; MAX_SEATS]) {
        for &(node_idx, edge_i) in &self.scratch_path {
            let node = &mut self.nodes[node_idx];
            node.total_visits += 1;
            node.visits[edge_i] += 1;
            node.value_sum[edge_i] += abs_vals[node.actor_idx];
        }
    }

    fn advance_to_pending_leaf(&mut self, cfg: GumbelConfig) -> Result<&S, SearchOutcome> {
        loop {
            if self.sims_done >= cfg.num_sims || self.active.len() <= 1 {
                return Err(self.finalize_root(cfg));
            }

            if self.phase_visits_done >= self.phase_visits_target {
                let k = self.nodes[0].legal.len();
                let mut stack_q = [0.0f32; STACK_ACTION_CAP];
                let mut heap_q = Vec::new();
                let comp_q: &mut [f32] = if k <= STACK_ACTION_CAP {
                    &mut stack_q[..k]
                } else {
                    heap_q.resize(k, 0.0);
                    &mut heap_q
                };
                let scale = self.nodes[0].completed_q_into(cfg.c_visit, cfg.c_scale, comp_q);
                let root_logits = &self.nodes[0].logits;
                let gumbel = &self.gumbel;
                self.active.sort_by(|&a, &b| {
                    let sa = gumbel[a] + root_logits[a] + scale * comp_q[a];
                    let sb = gumbel[b] + root_logits[b] + scale * comp_q[b];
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
                        break;
                    }
                    if next.is_over() {
                        let tv = term_to_fixed(&next.terminal_values());
                        self.backup_scratch_path(&tv);
                        self.sims_done += 1;
                        break;
                    }
                    self.state = SearchStateMachine::AwaitLeaf {
                        pending: PendingLeaf {
                            parent_idx: cur_node,
                            edge_i: cur_edge,
                            next_state: next,
                        },
                    };
                    if let SearchStateMachine::AwaitLeaf { pending } = &self.state {
                        return Ok(&pending.next_state);
                    }
                    unreachable!();
                } else {
                    cur_node = child_u32 as usize;
                    if self.nodes[cur_node].state.is_over() || self.nodes[cur_node].legal.is_empty()
                    {
                        let tv = term_to_fixed(&self.nodes[cur_node].state.terminal_values());
                        self.backup_scratch_path(&tv);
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
        let k = root.legal.len();
        let action_dim = root.state.action_dim();

        let mut stack_buf = [0.0f32; STACK_ACTION_CAP];
        let mut heap_buf = Vec::new();
        let buf: &mut [f32] = if k <= STACK_ACTION_CAP {
            &mut stack_buf[..k]
        } else {
            heap_buf.resize(k, 0.0);
            &mut heap_buf
        };
        let scale = root.completed_q_into(cfg.c_visit, cfg.c_scale, buf);

        let best_edge = self
            .active
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let sa = self.gumbel[a] + root.logits[a] + scale * buf[a];
                let sb = self.gumbel[b] + root.logits[b] + scale * buf[b];
                sa.total_cmp(&sb)
            })
            .unwrap_or(0);

        for i in 0..k {
            buf[i] = root.logits[i] + scale * buf[i];
        }
        softmax_in_place(buf);

        let mut improved_pi = vec![0.0f32; action_dim];
        for (&act, &p) in root.legal.iter().zip(buf.iter()) {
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
// Online Batched Determinized Gumbel MCTS over `dyn NeuralState`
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
        self.0
            .legal_mask()
            .into_iter()
            .enumerate()
            .filter_map(|(i, ok)| ok.then_some(i))
            .collect()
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

/// Run Determinized 2022 Gumbel AlphaZero search across `num_determinizations` parallel worlds,
/// batching leaf evaluations across active worlds into a single `eval_batch` call per ply.
///
/// `eval_batch(&flat_obs, batch_size)` receives a contiguous `[batch_size, obs_dim]` slice and
/// must return `(logits_flat [batch_size * action_dim], rel_values_flat [batch_size * MAX_SEATS])`.
///
/// Optimization: all determinized worlds share the exact same viewer-visible root observation,
/// so the root is evaluated once (`batch_size = 1`) and reused across all `K` worlds before
/// batched leaf expansion begins.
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
    let mask = root_state.legal_mask();
    let legal: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if legal.is_empty() {
        return 0;
    }
    if legal.len() == 1 {
        return legal[0];
    }

    let obs_dim = root_state.obs_dim();
    let action_dim = root_state.action_dim();
    let num_players = root_state.num_players();

    // Shared root evaluation: viewer's observation is invariant to hidden-state determinization.
    let root_obs = root_state.encode_obs();
    let (root_logits, root_vals) = eval_batch(&root_obs, 1);

    if cfg.num_sims == 0 {
        return legal
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let la = root_logits.get(a).copied().unwrap_or(f32::NEG_INFINITY);
                let lb = root_logits.get(b).copied().unwrap_or(f32::NEG_INFINITY);
                la.total_cmp(&lb)
            })
            .unwrap_or(legal[0]);
    }

    let k_worlds = num_determinizations.max(1).min(cfg.num_sims.max(1));
    let base_sims = cfg.num_sims / k_worlds;
    let rem_sims = cfg.num_sims % k_worlds;
    let world_cfgs: Vec<GumbelConfig> = (0..k_worlds)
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
        .collect();

    let root_boxed = BoxedNeuralState(root_state.clone_state());
    let mut trees: Vec<GumbelTree<BoxedNeuralState>> =
        (0..k_worlds).map(|_| GumbelTree::new()).collect();
    let mut active: Vec<usize> = Vec::with_capacity(k_worlds);
    let mut pending_obs: Vec<Vec<f32>> = vec![Vec::new(); k_worlds];
    let mut world_winners: Vec<Option<usize>> = vec![None; k_worlds];

    // Seed each determinized world with the shared root evaluation.
    for (w, tree) in trees.iter_mut().enumerate() {
        let _ = tree.start_root(&root_boxed, rng);
        match tree.feed_eval(&root_logits, &root_vals, num_players, world_cfgs[w], rng) {
            Ok(next_obs) => {
                pending_obs[w] = next_obs;
                active.push(w);
            }
            Err(outcome) => {
                world_winners[w] = Some(outcome.action_id);
            }
        }
    }

    // Lockstep batched leaf expansion across all active determinized worlds.
    let mut flat_obs = Vec::with_capacity(k_worlds * obs_dim);
    let mut next_active = Vec::with_capacity(k_worlds);
    while !active.is_empty() {
        let bsz = active.len();
        flat_obs.clear();
        for &w in &active {
            flat_obs.extend_from_slice(&pending_obs[w]);
        }

        let (logits_flat, vals_flat) = eval_batch(&flat_obs, bsz);

        next_active.clear();
        for (i, &w) in active.iter().enumerate() {
            let l_start = i * action_dim;
            let v_start = i * MAX_SEATS;
            let l_slice = logits_flat
                .get(l_start..l_start + action_dim)
                .unwrap_or(&[]);
            let v_slice = vals_flat
                .get(v_start..v_start + MAX_SEATS)
                .unwrap_or(&[]);
            match trees[w].feed_eval(l_slice, v_slice, num_players, world_cfgs[w], rng) {
                Ok(next_obs) => {
                    pending_obs[w] = next_obs;
                    next_active.push(w);
                }
                Err(outcome) => {
                    world_winners[w] = Some(outcome.action_id);
                }
            }
        }
        std::mem::swap(&mut active, &mut next_active);
    }

    // Single world: exact Sequential Halving finalist (identical to `training.rs` & ICLR 2022 Alg. 1).
    if k_worlds == 1 {
        return world_winners[0].unwrap_or(legal[0]);
    }

    // Multi-world: pool visits & Q-values across worlds, restricted strictly to surviving
    // multi-visited finalists (prevents 1-visit eliminated noise from overriding the winner).
    let mut pooled_visits = vec![0u32; action_dim];
    let mut pooled_val_sum = vec![0.0f32; action_dim];
    let mut centered_logits = vec![f32::NEG_INFINITY; action_dim];
    let mut finalist_votes = vec![0u32; action_dim];

    for (w, tree) in trees.iter().enumerate() {
        if let Some(act) = world_winners[w]
            && act < action_dim
        {
            finalist_votes[act] += 1;
        }
        if let Some((t_legal, t_logits, t_visits, t_vsum)) = tree.root_stats() {
            for (((&act, &lg), &vis), &vs) in t_legal
                .iter()
                .zip(t_logits.iter())
                .zip(t_visits.iter())
                .zip(t_vsum.iter())
            {
                if act < action_dim {
                    centered_logits[act] = lg;
                    pooled_visits[act] += vis;
                    pooled_val_sum[act] += vs;
                }
            }
        }
    }

    let max_vis = pooled_visits.iter().copied().max().unwrap_or(0);
    let min_cand_vis = (max_vis / 2).max(1);
    let candidates: Vec<usize> = legal
        .iter()
        .copied()
        .filter(|&a| finalist_votes[a] > 0 || pooled_visits[a] >= min_cand_vis)
        .collect();
    let cand_slice = if candidates.is_empty() { &legal } else { &candidates };

    let avg_max_v = (max_vis as f32) / (k_worlds as f32);
    let scale = (cfg.c_visit + avg_max_v) * cfg.c_scale;

    cand_slice
        .iter()
        .copied()
        .max_by(|&a, &b| {
            let qa = if pooled_visits[a] > 0 {
                0.5 * ((pooled_val_sum[a] / pooled_visits[a] as f32).clamp(-1.0, 1.0) + 1.0)
            } else {
                0.5
            };
            let qb = if pooled_visits[b] > 0 {
                0.5 * ((pooled_val_sum[b] / pooled_visits[b] as f32).clamp(-1.0, 1.0) + 1.0)
            } else {
                0.5
            };
            let sa = centered_logits[a] + scale * qa;
            let sb = centered_logits[b] + scale * qb;
            sa.total_cmp(&sb)
        })
        .unwrap_or(legal[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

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
}
