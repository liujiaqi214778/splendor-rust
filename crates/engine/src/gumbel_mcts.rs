//! Game-agnostic Gumbel AlphaZero Tree Search (Danihelka et al., ICLR 2022).
//!
//! Designed as a pause-and-resume state machine so batched GPU runners can step
//! hundreds of trees in lockstep without dynamic dispatch per node.

use rand::Rng;
use rand::rngs::StdRng;

use crate::base::RuleError;
use crate::mcts::{MAX_SEATS, rel_to_abs_zero_mean, softmax_slice};

const NONE_NODE: u32 = u32::MAX;

/// Game-agnostic search state contract for zero-vtable batched tree search.
pub trait SearchState: Clone + Send {
    fn num_players(&self) -> usize;
    fn current_player_idx(&self) -> usize;
    fn is_over(&self) -> bool;
    fn round_num(&self) -> u32;
    fn action_dim(&self) -> usize;
    fn fallback_action_id(&self) -> usize;
    fn encode_obs(&self) -> Vec<f32>;
    fn legal_actions(&self) -> Vec<usize>;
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
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            num_sims: 32,
            max_considered: 8,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: true,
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
        let actor_idx = state.current_player_idx();
        let legal = state.legal_actions();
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
        let priors = softmax_slice(&logits, 1.0);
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

    /// Completed Q-values via `v_mix` (Danihelka et al. Eq. 33) + `mctx` min-max rescaling.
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
        softmax_slice(&shifted, 1.0)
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

struct PendingLeaf<S: SearchState> {
    parent_idx: usize,
    edge_i: usize,
    next_state: S,
    path: Vec<(usize, usize)>,
}

enum SearchStateMachine<S: SearchState> {
    Idle,
    AwaitRoot { det_state: S },
    AwaitLeaf { pending: PendingLeaf<S> },
}

/// Reusable arena-backed Gumbel AlphaZero search tree for a single active game slot.
pub struct GumbelTree<S: SearchState> {
    nodes: Vec<GNode<S>>,
    gumbel: Vec<f32>,
    active: Vec<usize>,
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
            nodes: Vec::with_capacity(64),
            gumbel: Vec::new(),
            active: Vec::new(),
            num_phases: 1,
            sims_done: 0,
            phase_cursor: 0,
            phase_visits_done: 0,
            phase_visits_target: 0,
            state: SearchStateMachine::Idle,
        }
    }

    pub fn reset(&mut self) {
        self.nodes.clear();
        self.gumbel.clear();
        self.active.clear();
        self.sims_done = 0;
        self.phase_cursor = 0;
        self.phase_visits_done = 0;
        self.phase_visits_target = 0;
        self.state = SearchStateMachine::Idle;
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
        let prev = std::mem::replace(&mut self.state, SearchStateMachine::Idle);
        match prev {
            SearchStateMachine::AwaitRoot { det_state } => {
                let actor_idx = det_state.current_player_idx();
                let action_dim = det_state.action_dim();
                let fallback = det_state.fallback_action_id();
                let abs_vals = rel_to_abs_zero_mean(rel_vals, actor_idx, num_players);
                let root = GNode::from_eval(det_state, raw_logits, &abs_vals);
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

                self.gumbel = if cfg.add_gumbel {
                    let g_scale = if root.state.round_num() <= 12 { 1.0f32 } else { 0.25f32 };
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
            SearchStateMachine::AwaitLeaf { pending } => {
                let actor_idx = pending.next_state.current_player_idx();
                let abs_vals = rel_to_abs_zero_mean(rel_vals, actor_idx, num_players);
                let new_idx = self.nodes.len() as u32;
                let node = GNode::from_eval(pending.next_state, raw_logits, &abs_vals);
                self.nodes.push(node);
                self.nodes[pending.parent_idx].children[pending.edge_i] = new_idx;
                self.backup(&pending.path, &abs_vals);
                self.sims_done += 1;
            }
            SearchStateMachine::Idle => unreachable!("feed_eval called while Idle"),
        }

        self.advance_search(cfg)
    }

    fn backup(&mut self, path: &[(usize, usize)], abs_vals: &[f32; MAX_SEATS]) {
        for &(node_idx, edge_i) in path {
            let node = &mut self.nodes[node_idx];
            node.total_visits += 1;
            node.visits[edge_i] += 1;
            node.value_sum[edge_i] += abs_vals[node.actor_idx];
        }
    }

    fn advance_search(&mut self, cfg: GumbelConfig) -> Result<Vec<f32>, SearchOutcome> {
        loop {
            if self.sims_done >= cfg.num_sims || self.active.len() <= 1 {
                return Err(self.finalize_root(cfg));
            }

            if self.phase_visits_done >= self.phase_visits_target {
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

            let mut path: Vec<(usize, usize)> = Vec::with_capacity(16);
            let mut cur_node = 0usize;
            let mut cur_edge = root_edge;

            loop {
                path.push((cur_node, cur_edge));
                let child_u32 = self.nodes[cur_node].children[cur_edge];
                if child_u32 == NONE_NODE {
                    let act = self.nodes[cur_node].legal[cur_edge];
                    let mut next = self.nodes[cur_node].state.clone();
                    if next.step_action(act).is_err() {
                        self.backup(&path, &[-1.0; MAX_SEATS]);
                        self.sims_done += 1;
                        break;
                    }
                    if next.is_over() {
                        let tv = term_to_fixed(&next.terminal_values());
                        self.backup(&path, &tv);
                        self.sims_done += 1;
                        break;
                    }
                    let obs = next.encode_obs();
                    self.state = SearchStateMachine::AwaitLeaf {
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
                    if self.nodes[cur_node].state.is_over() || self.nodes[cur_node].legal.is_empty()
                    {
                        let tv = term_to_fixed(&self.nodes[cur_node].state.terminal_values());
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
        let action_dim = root.state.action_dim();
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
        let mut improved_pi = vec![0.0f32; action_dim];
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
            if self.is_over() { vec![] } else { vec![0, 1, 2, 3] }
        }
        fn step_action(&mut self, action_id: usize) -> Result<(), RuleError> {
            // Action 2 wins immediately for current player; others lose next ply
            if action_id == 2 {
                self.winner = Some(self.current_player_idx());
            } else if self.step >= 3 {
                self.winner = Some(1 - self.current_player_idx());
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
            num_sims: 16,
            max_considered: 4,
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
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
}
