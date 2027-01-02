//! Classic 2017 AlphaZero Determinized PUCT Monte Carlo Tree Search (IS-MCTS)
//! plus shared multi-player MCTS math helpers (`MAX_SEATS`, `softmax_slice`, `LeafValue`).
//!
//! **Status:** Neural serving and self-play training both use the 2022 Gumbel AlphaZero engine
//! in [`crate::gumbel_mcts`]. Legacy PUCT (`MctsConfig` / `run_determinized_mcts`) is kept
//! non-re-exported under `boardgame_engine::mcts` solely for the `HeuristicMCTS` benchmark baseline.
//!
//! Features:
//! - Root determinization: resamples hidden state across `K` independent worlds
//! - Dynamic First-Play Urgency (`parent_q - fpu_reduction`, KataGo/LeelaZero style)
//! - Softmax prior temperature smoothing (`prior_temp > 1.0` opens exploration on sharp priors)
//! - Zero-sum per-seat value-vector backpropagation (handles 2-4 players and multi-phase turns)

use rand::RngCore;
use rayon::prelude::*;

use crate::base::NeuralState;

/// Maximum seats supported by fixed-size multi-player value vectors.
pub const MAX_SEATS: usize = 4;

/// Numerically stable temperature-scaled softmax written into `out` (zero allocation).
#[inline]
pub fn softmax_into(logits: &[f32], temp: f32, out: &mut [f32]) {
    let k = logits.len();
    debug_assert!(out.len() >= k);
    if k == 0 {
        return;
    }
    let inv_t = 1.0 / temp.max(0.1);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        let s = v * inv_t;
        if s > max_l {
            max_l = s;
        }
    }
    let mut sum = 0.0f32;
    for (dst, &l) in out[..k].iter_mut().zip(logits.iter()) {
        let e = (l * inv_t - max_l).exp();
        *dst = e;
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let u = 1.0 / (k as f32);
        out[..k].fill(u);
    } else {
        let inv_sum = 1.0 / sum;
        for e in &mut out[..k] {
            *e *= inv_sum;
        }
    }
}

/// In-place numerically stable softmax (temp = 1.0, zero allocation).
#[inline]
pub fn softmax_in_place(buf: &mut [f32]) {
    let k = buf.len();
    if k == 0 {
        return;
    }
    let mut max_l = f32::NEG_INFINITY;
    for &v in buf.iter() {
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum = 0.0f32;
    for v in buf.iter_mut() {
        let e = (*v - max_l).exp();
        *v = e;
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let u = 1.0 / (k as f32);
        buf.fill(u);
    } else {
        let inv_sum = 1.0 / sum;
        for v in buf.iter_mut() {
            *v *= inv_sum;
        }
    }
}

/// Numerically stable temperature-scaled softmax over a contiguous slice of logits.
pub fn softmax_slice(logits: &[f32], temp: f32) -> Vec<f32> {
    let mut exps = vec![0.0f32; logits.len()];
    softmax_into(logits, temp, &mut exps);
    exps
}

/// Convert clockwise relative seat values `[v_actor, v_opp1, ...]` into zero-mean absolute seat values.
#[inline]
pub fn rel_to_abs_zero_mean(rel: &[f32], actor_idx: usize, num_players: usize) -> [f32; MAX_SEATS] {
    let k = num_players.min(MAX_SEATS);
    let mut clamped = [0.0f32; MAX_SEATS];
    let mut sum = 0.0f32;
    for (o, slot) in clamped.iter_mut().enumerate().take(k) {
        let v = rel.get(o).copied().unwrap_or(0.0);
        let v = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        *slot = v;
        sum += v;
    }
    let mean = if k > 0 { sum / (k as f32) } else { 0.0 };
    let mut abs = [0.0f32; MAX_SEATS];
    for o in 0..k {
        abs[(actor_idx + o) % k] = (clamped[o] - mean).clamp(-1.0, 1.0);
    }
    abs
}

/// Rotate absolute seat values into clockwise relative order `[v_actor, v_opp1, ...]`.
#[inline]
pub fn relative_seat_values<const N: usize>(abs_values: &[f32], actor_idx: usize) -> [f32; N] {
    let n = abs_values.len();
    let mut out = [0.0f32; N];
    if n == 0 {
        return out;
    }
    for offset in 0..n.min(N) {
        out[offset] = abs_values[(actor_idx + offset) % n];
    }
    out
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct MctsConfig {
    pub num_simulations: usize,
    pub num_determinizations: usize,
    pub c_puct: f32,
    pub prior_temp: f32,
    pub fpu_reduction: f32,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            num_simulations: 64,
            num_determinizations: 4,
            c_puct: 1.5,
            prior_temp: 1.1,
            fpu_reduction: 0.25,
        }
    }
}

/// Leaf value output from a neural policy+value network during MCTS expansion.
#[derive(Debug, Clone)]
pub enum LeafValue {
    /// Legacy 1-dim scalar value in `[-1, 1]` from the acting seat's perspective.
    Scalar(f32),
    /// Per-seat clockwise value vector `[v_self, v_opp1, ...]` in `[-1, 1]`.
    PerSeat(Vec<f32>),
}

impl LeafValue {
    /// Convert network output into an absolute per-seat zero-sum value vector (`len == num_players`).
    pub fn to_player_vec(&self, actor_idx: usize, num_players: usize) -> Vec<f32> {
        match self {
            Self::Scalar(v) => {
                let clamped = v.clamp(-1.0, 1.0);
                let opp = if num_players > 1 {
                    -clamped / ((num_players - 1) as f32)
                } else {
                    0.0
                };
                let mut out = vec![opp; num_players];
                if actor_idx < num_players {
                    out[actor_idx] = clamped;
                }
                out
            }
            Self::PerSeat(arr) => {
                let abs = rel_to_abs_zero_mean(arr, actor_idx, num_players);
                abs[..num_players.min(MAX_SEATS)].to_vec()
            }
        }
    }
}

struct MctsNode {
    state: Box<dyn NeuralState>,
    actor_idx: usize,
    legal_actions: Vec<usize>,
    priors: Vec<f32>,
    visits: Vec<u32>,
    value_sum: Vec<f32>,
    children: Vec<Option<Box<MctsNode>>>,
    total_visits: u32,
    init_q: f32,
}

impl MctsNode {
    fn new<F>(state: Box<dyn NeuralState>, prior_temp: f32, eval_fn: &F) -> (Self, Vec<f32>)
    where
        F: Fn(&[f32], &[bool]) -> (Vec<f32>, LeafValue) + Sync,
    {
        let n_players = state.num_players();
        let actor_idx = state.current_player_idx();
        let mask = state.legal_mask();
        let obs = state.encode_obs();
        let (logits, leaf_val) = eval_fn(&obs, &mask);

        let legal_actions: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(a, &ok)| ok.then_some(a))
            .collect();
        let priors = masked_softmax(&logits, &legal_actions, prior_temp);
        let k = legal_actions.len();

        let values = leaf_val.to_player_vec(actor_idx, n_players);
        let init_q = values.get(actor_idx).copied().unwrap_or(0.0);
        let node = Self {
            state,
            actor_idx,
            legal_actions,
            priors,
            visits: vec![0; k],
            value_sum: vec![0.0; k],
            children: (0..k).map(|_| None).collect(),
            total_visits: 0,
            init_q,
        };
        (node, values)
    }

    fn select_edge(&self, c_puct: f32, fpu_reduction: f32) -> usize {
        let sqrt_total = (self.total_visits.max(1) as f32).sqrt();
        let parent_q = if self.total_visits > 0 {
            let child_sum: f32 = self.value_sum.iter().sum();
            (self.init_q + child_sum) / ((1 + self.total_visits) as f32)
        } else {
            self.init_q
        };
        let fpu = (parent_q - fpu_reduction).clamp(-1.0, 1.0);

        let mut best_i = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..self.legal_actions.len() {
            let n = self.visits[i];
            let q = if n > 0 {
                self.value_sum[i] / (n as f32)
            } else {
                fpu
            };
            let u = c_puct * self.priors[i] * sqrt_total / (1.0 + n as f32);
            if q + u > best_score {
                best_score = q + u;
                best_i = i;
            }
        }
        best_i
    }
}

fn masked_softmax(logits: &[f32], legal: &[usize], temp: f32) -> Vec<f32> {
    let gathered: Vec<f32> = legal
        .iter()
        .map(|&a| logits.get(a).copied().unwrap_or(0.0))
        .collect();
    softmax_slice(&gathered, temp)
}

/// Run Determinized PUCT MCTS (parallel across determinized worlds via Rayon) and return chosen action ID.
#[doc(hidden)]
pub fn run_determinized_mcts<F>(
    state: &dyn NeuralState,
    config: &MctsConfig,
    rng: &mut dyn RngCore,
    eval_fn: F,
) -> usize
where
    F: Fn(&[f32], &[bool]) -> (Vec<f32>, LeafValue) + Sync,
{
    let mask = state.legal_mask();
    let legal: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(a, &ok)| ok.then_some(a))
        .collect();
    if legal.is_empty() {
        return 0;
    }
    if legal.len() == 1 {
        return legal[0];
    }

    // 0-sim fast path: pure greedy neural policy
    if config.num_simulations == 0 {
        let obs = state.encode_obs();
        let (logits, _) = eval_fn(&obs, &mask);
        return *legal
            .iter()
            .max_by(|&&a, &&b| {
                logits[a]
                    .partial_cmp(&logits[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
    }

    let action_dim = state.action_dim();
    let viewer_idx = state.current_player_idx();
    let num_dets = config.num_determinizations.max(1).min(config.num_simulations);
    let base_sims = config.num_simulations / num_dets;
    let rem_sims = config.num_simulations % num_dets;

    let worlds: Vec<(Box<dyn NeuralState>, usize)> = (0..num_dets)
        .map(|det_i| {
            let sims = base_sims + usize::from(det_i < rem_sims);
            (state.determinize(viewer_idx, rng), sims)
        })
        .collect();

    let per_world: Vec<(Vec<usize>, Vec<u32>, Vec<f32>)> = if num_dets > 1 {
        worlds
            .into_par_iter()
            .map(|(det_state, sims)| {
                let (mut root, _) = MctsNode::new(det_state, config.prior_temp, &eval_fn);
                for _ in 0..sims {
                    simulate_once(&mut root, config, &eval_fn);
                }
                (root.legal_actions, root.visits, root.value_sum)
            })
            .collect()
    } else {
        worlds
            .into_iter()
            .map(|(det_state, sims)| {
                let (mut root, _) = MctsNode::new(det_state, config.prior_temp, &eval_fn);
                for _ in 0..sims {
                    simulate_once(&mut root, config, &eval_fn);
                }
                (root.legal_actions, root.visits, root.value_sum)
            })
            .collect()
    };

    let mut root_visits = vec![0u32; action_dim];
    let mut root_values = vec![0.0f32; action_dim];
    for (acts, visits, vals) in per_world {
        for (i, &act) in acts.iter().enumerate() {
            root_visits[act] += visits[i];
            root_values[act] += vals[i];
        }
    }

    // Select legal action with highest visit count (tie-break by average Q)
    *legal
        .iter()
        .max_by(|&&a, &&b| {
            root_visits[a].cmp(&root_visits[b]).then_with(|| {
                let qa = if root_visits[a] > 0 {
                    root_values[a] / (root_visits[a] as f32)
                } else {
                    f32::NEG_INFINITY
                };
                let qb = if root_visits[b] > 0 {
                    root_values[b] / (root_visits[b] as f32)
                } else {
                    f32::NEG_INFINITY
                };
                qa.partial_cmp(&qb).unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .unwrap()
}

fn simulate_once<F>(node: &mut MctsNode, config: &MctsConfig, eval_fn: &F) -> Vec<f32>
where
    F: Fn(&[f32], &[bool]) -> (Vec<f32>, LeafValue) + Sync,
{
    if node.state.is_over() {
        return node.state.terminal_values();
    }
    if node.legal_actions.is_empty() {
        return vec![0.0; node.state.num_players()];
    }

    let edge_i = node.select_edge(config.c_puct, config.fpu_reduction);
    let values = if let Some(child) = node.children[edge_i].as_mut() {
        simulate_once(child, config, eval_fn)
    } else {
        let mut next = node.state.clone_state();
        let act = node.legal_actions[edge_i];
        if next.step_action(act).is_err() {
            vec![-1.0; node.state.num_players()]
        } else if next.is_over() {
            next.terminal_values()
        } else {
            let (child, leaf_vals) = MctsNode::new(next, config.prior_temp, eval_fn);
            node.children[edge_i] = Some(Box::new(child));
            leaf_vals
        }
    };

    node.total_visits += 1;
    node.visits[edge_i] += 1;
    if node.actor_idx < values.len() {
        node.value_sum[edge_i] += values[node.actor_idx];
    }
    values
}
