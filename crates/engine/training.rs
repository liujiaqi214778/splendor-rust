//! Game-agnostic Rayon-parallel Gumbel AlphaZero self-play & Duplicate-Deal evaluation engines.
//!
//! Pure Rust (zero PyO3 / NumPy dependency). Games plug in by implementing `TrainingGame`.

use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::gumbel_mcts::{GumbelConfig, GumbelTree, SearchState};
use crate::mcts::{MAX_SEATS, relative_seat_values};

/// Game-specific hook required to run batched Gumbel AlphaZero self-play and evaluation.
pub trait TrainingGame: Send + Sync + 'static {
    type State: SearchState;

    const OBS_DIM: usize;
    const ACTION_DIM: usize;
    const AUX_DIM: usize;
    const MAX_PLAYERS: usize;
    const MAX_STEPS_PER_GAME: u32;

    fn new_state(num_players: usize, deal_seed: u64) -> Self::State;

    /// Encode `(obs, legal_mask, permuted_improved_pi)` with optional game-symmetry augmentation.
    fn encode_augmented_sample(
        state: &Self::State,
        seat: usize,
        improved_pi: &[f32],
        augment: bool,
        rng: &mut StdRng,
    ) -> (Vec<f32>, Vec<bool>, Vec<f32>);

    /// Game-end auxiliary targets (length == `AUX_DIM`) computed once a match concludes.
    fn aux_targets(final_state: &Self::State, seat: usize, move_round: u32) -> Vec<f32>;

    /// Validate a built-in / external opponent identifier string.
    fn validate_opponent(name: &str) -> Result<(), String>;

    fn is_external_opponent(name: &str) -> bool {
        name.eq_ignore_ascii_case("external")
    }

    /// Choose an action for a non-neural built-in opponent.
    fn builtin_action(state: &Self::State, opponent: &str, rng: &mut StdRng) -> usize;
}

// ======================================================================
// 1. Batched Determinized Gumbel AlphaZero Self-Play Engine
// ======================================================================

struct RecordedMove {
    obs: Vec<f32>,
    mask: Vec<bool>,
    pi: Vec<f32>,
    seat: usize,
    round: u32,
}

struct CompletedSample {
    obs: Vec<f32>,
    mask: Vec<bool>,
    pi: Vec<f32>,
    val: [f32; MAX_SEATS],
    aux: Vec<f32>,
}

/// Flattened batch of completed trajectories returned by `GumbelSelfPlayEngine::step`.
pub struct SelfPlayBatch {
    pub num_samples: usize,
    pub obs: Vec<f32>,
    pub mask: Vec<bool>,
    pub pi: Vec<f32>,
    pub val: Vec<f32>,
    pub aux: Vec<f32>,
    pub completed_games: usize,
    pub completed_rounds_sum: u64,
}

struct SelfPlaySlot<G: TrainingGame> {
    state: G::State,
    tree: GumbelTree<G::State>,
    history: Vec<RecordedMove>,
    steps: u32,
    pending_obs: Vec<f32>,
    scratch_logits: Vec<f32>,
    scratch_legal: Vec<usize>,
    rng: StdRng,
}

impl<G: TrainingGame> SelfPlaySlot<G> {
    fn new(num_players: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let deal_seed: u64 = rng.random();
        let state = G::new_state(num_players, deal_seed);
        let mut pending_obs = vec![0.0; G::OBS_DIM];
        let mut slot = Self {
            state,
            tree: GumbelTree::new(),
            history: Vec::with_capacity(96),
            steps: 0,
            pending_obs: Vec::new(),
            scratch_logits: vec![0.0; G::ACTION_DIM],
            scratch_legal: Vec::with_capacity(32),
            rng,
        };
        slot.park_at_next_root_into(num_players, &mut Vec::new(), &mut pending_obs);
        slot.pending_obs = pending_obs;
        slot
    }

    fn reset_game(&mut self, num_players: usize) {
        let deal_seed: u64 = self.rng.random();
        self.state = G::new_state(num_players, deal_seed);
        self.tree.reset();
        self.history.clear();
        self.steps = 0;
    }

    fn park_at_next_root_into(
        &mut self,
        num_players: usize,
        completed_out: &mut Vec<CompletedSample>,
        obs_out: &mut [f32],
    ) -> (usize, u64) {
        let mut done_games = 0usize;
        let mut done_rounds = 0u64;

        loop {
            if self.state.is_over() || self.steps >= G::MAX_STEPS_PER_GAME {
                done_games += 1;
                done_rounds += self.state.round_num() as u64;
                self.flush_completed(completed_out);
                self.reset_game(num_players);
                continue;
            }

            self.state.fill_legal_actions(&mut self.scratch_legal);
            if self.scratch_legal.is_empty() {
                done_games += 1;
                done_rounds += self.state.round_num() as u64;
                self.flush_completed(completed_out);
                self.reset_game(num_players);
                continue;
            }
            if self.scratch_legal.len() == 1 {
                let only_act = self.scratch_legal[0];
                if self.state.step_action(only_act).is_err() {
                    self.reset_game(num_players);
                } else {
                    self.steps += 1;
                }
                continue;
            }

            self.tree.start_root_into(&self.state, &mut self.rng, obs_out);
            return (done_games, done_rounds);
        }
    }

    fn flush_completed(&mut self, out: &mut Vec<CompletedSample>) {
        if self.history.is_empty() {
            return;
        }
        let tv = self.state.terminal_values();
        for rec in self.history.drain(..) {
            let rel_v = relative_seat_values::<MAX_SEATS>(&tv, rec.seat);
            let aux = G::aux_targets(&self.state, rec.seat, rec.round);
            out.push(CompletedSample {
                obs: rec.obs,
                mask: rec.mask,
                pi: rec.pi,
                val: rel_v,
                aux,
            });
        }
    }

    /// Zero-allocation step writing the next pending observation directly into `obs_out`.
    fn step_eval_into(
        &mut self,
        logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        augment: bool,
        obs_out: &mut [f32],
    ) -> (Vec<CompletedSample>, usize, u64) {
        let mut completed = Vec::new();
        match self.tree.feed_eval_into(logits, rel_vals, num_players, cfg, &mut self.rng, obs_out) {
            Ok(()) => (completed, 0, 0),
            Err(outcome) => {
                let seat = self.state.current_player_idx();
                let (obs, mask, pi) = G::encode_augmented_sample(
                    &self.state,
                    seat,
                    &outcome.improved_pi,
                    augment,
                    &mut self.rng,
                );
                self.history.push(RecordedMove {
                    obs,
                    mask,
                    pi,
                    seat,
                    round: self.state.round_num(),
                });
                if self.state.step_action(outcome.action_id).is_err() {
                    self.reset_game(num_players);
                } else {
                    self.steps += 1;
                }
                let (dg, dr) = self.park_at_next_root_into(num_players, &mut completed, obs_out);
                (completed, dg, dr)
            }
        }
    }

    /// Zero-allocation FP16 step: decodes packed binary16 `[logits | rel_vals]` into reusable
    /// per-slot scratch buffers, advances MCTS, and encodes the next observation as binary16 bits.
    fn step_eval_into_f16(
        &mut self,
        eval_row_bits: &[u16],
        num_players: usize,
        cfg: GumbelConfig,
        augment: bool,
        obs_out_bits: &mut [u16],
    ) -> (Vec<CompletedSample>, usize, u64) {
        let mut logits = std::mem::take(&mut self.scratch_logits);
        logits.resize(G::ACTION_DIM, 0.0);
        for (dst, &bits) in logits.iter_mut().zip(&eval_row_bits[..G::ACTION_DIM]) {
            let v = f16::from_bits(bits).to_f32();
            *dst = if v.is_finite() { v } else { 0.0 };
        }
        let mut rel_vals = [0.0f32; MAX_SEATS];
        for (dst, &bits) in rel_vals
            .iter_mut()
            .zip(&eval_row_bits[G::ACTION_DIM..G::ACTION_DIM + MAX_SEATS])
        {
            let v = f16::from_bits(bits).to_f32();
            *dst = if v.is_finite() { v } else { 0.0 };
        }
        let mut obs_f32 = std::mem::take(&mut self.pending_obs);
        obs_f32.resize(G::OBS_DIM, 0.0);
        let res = self.step_eval_into(&logits, &rel_vals, num_players, cfg, augment, &mut obs_f32);
        for (dst, &v) in obs_out_bits.iter_mut().zip(&obs_f32) {
            *dst = f16::from_f32(v).to_bits();
        }
        self.pending_obs = obs_f32;
        self.scratch_logits = logits;
        res
    }

    fn step_eval(
        &mut self,
        logits: &[f32],
        rel_vals: &[f32],
        num_players: usize,
        cfg: GumbelConfig,
        augment: bool,
    ) -> (Vec<CompletedSample>, usize, u64) {
        let mut obs_buf = std::mem::take(&mut self.pending_obs);
        obs_buf.resize(G::OBS_DIM, 0.0);
        let res = self.step_eval_into(logits, rel_vals, num_players, cfg, augment, &mut obs_buf);
        self.pending_obs = obs_buf;
        res
    }
}

pub struct GumbelSelfPlayEngine<G: TrainingGame> {
    slots: Vec<SelfPlaySlot<G>>,
    num_players: usize,
    cfg: GumbelConfig,
    augment: bool,
}

impl<G: TrainingGame> GumbelSelfPlayEngine<G> {
    pub fn new(
        num_envs: usize,
        num_players: usize,
        cfg: GumbelConfig,
        augment: bool,
        seed: u64,
    ) -> Result<Self, String> {
        if !(2..=G::MAX_PLAYERS).contains(&num_players) {
            return Err(format!("num_players must be in 2..={}", G::MAX_PLAYERS));
        }
        let slots: Vec<SelfPlaySlot<G>> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let s = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                SelfPlaySlot::<G>::new(num_players, s)
            })
            .collect();
        Ok(Self { slots, num_players, cfg, augment })
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn current_obs_flat(&self) -> Vec<f32> {
        let mut flat = vec![0.0f32; self.slots.len() * G::OBS_DIM];
        let _ = self.write_current_obs_into(&mut flat);
        flat
    }

    /// Write all slots' pending root/leaf observations directly into a caller-owned buffer
    /// (e.g. a pre-allocated CUDA pinned-memory NumPy view), avoiding intermediate allocations.
    pub fn write_current_obs_into(&self, out_flat: &mut [f32]) -> Result<(), String> {
        let expected = self.slots.len() * G::OBS_DIM;
        if out_flat.len() != expected {
            return Err(format!(
                "expected obs buffer len {expected}, got {}",
                out_flat.len()
            ));
        }
        for (dst, slot) in out_flat.chunks_exact_mut(G::OBS_DIM).zip(&self.slots) {
            dst.copy_from_slice(&slot.pending_obs);
        }
        Ok(())
    }

    /// Write all slots' pending observations encoded as IEEE-754 binary16 (`u16` bits) directly
    /// into a caller-owned buffer (e.g. a CUDA pinned FP16 staging view) in parallel via Rayon.
    pub fn write_current_obs_into_f16(&self, out_flat_bits: &mut [u16]) -> Result<(), String> {
        let expected = self.slots.len() * G::OBS_DIM;
        if out_flat_bits.len() != expected {
            return Err(format!(
                "expected obs_f16 buffer len {expected}, got {}",
                out_flat_bits.len()
            ));
        }
        for (dst, slot) in out_flat_bits.chunks_exact_mut(G::OBS_DIM).zip(&self.slots) {
            for (d, &v) in dst.iter_mut().zip(&slot.pending_obs) {
                *d = f16::from_f32(v).to_bits();
            }
        }
        Ok(())
    }

    /// Fused step + next-obs write using a single packed `[N, ACTION_DIM + MAX_SEATS]` eval buffer.
    ///
    /// Eliminates:
    /// - separate `logits` / `values` D2H transfers (fused into one `[N, ACTION_DIM + MAX_SEATS]` copy)
    /// - the second `current_obs()` FFI call and its temporary `Vec<f32>` + host memcpy into pinned RAM.
    pub fn step_packed_into(
        &mut self,
        eval_packed: &[f32],
        next_obs_out: &mut [f32],
    ) -> Result<SelfPlayBatch, String> {
        let n = self.slots.len();
        let eval_stride = G::ACTION_DIM + MAX_SEATS;
        if eval_packed.len() != n * eval_stride {
            return Err(format!(
                "expected packed eval len {}, got {}",
                n * eval_stride,
                eval_packed.len()
            ));
        }
        if next_obs_out.len() != n * G::OBS_DIM {
            return Err(format!(
                "expected next_obs buffer len {}, got {}",
                n * G::OBS_DIM,
                next_obs_out.len()
            ));
        }

        let num_players = self.num_players;
        let cfg = self.cfg;
        let augment = self.augment;

        let per_slot: Vec<(Vec<CompletedSample>, usize, u64)> = self
            .slots
            .par_iter_mut()
            .zip(next_obs_out.par_chunks_exact_mut(G::OBS_DIM))
            .enumerate()
            .map(|(i, (slot, obs_dst))| {
                let row = &eval_packed[i * eval_stride..(i + 1) * eval_stride];
                let l = &row[..G::ACTION_DIM];
                let v = &row[G::ACTION_DIM..eval_stride];
                slot.step_eval_into(l, v, num_players, cfg, augment, obs_dst)
            })
            .collect();

        Ok(Self::pack_completed_batch(per_slot))
    }

    /// Zero-copy FP16 variant of [`Self::step_packed_into`].
    ///
    /// Reads binary16 `[N, ACTION_DIM + MAX_SEATS]` evals (`u16` bits) and writes binary16
    /// `[N, OBS_DIM]` next observations directly into caller-owned pinned FP16 memory across
    /// Rayon workers, halving both H2D and D2H PCIe payloads with zero Python-side casting.
    pub fn step_packed_into_f16(
        &mut self,
        eval_packed_bits: &[u16],
        next_obs_out_bits: &mut [u16],
    ) -> Result<SelfPlayBatch, String> {
        let n = self.slots.len();
        let eval_stride = G::ACTION_DIM + MAX_SEATS;
        if eval_packed_bits.len() != n * eval_stride {
            return Err(format!(
                "expected packed eval_f16 len {}, got {}",
                n * eval_stride,
                eval_packed_bits.len()
            ));
        }
        if next_obs_out_bits.len() != n * G::OBS_DIM {
            return Err(format!(
                "expected next_obs_f16 buffer len {}, got {}",
                n * G::OBS_DIM,
                next_obs_out_bits.len()
            ));
        }

        let num_players = self.num_players;
        let cfg = self.cfg;
        let augment = self.augment;

        let per_slot: Vec<(Vec<CompletedSample>, usize, u64)> = self
            .slots
            .par_iter_mut()
            .zip(next_obs_out_bits.par_chunks_exact_mut(G::OBS_DIM))
            .enumerate()
            .map(|(i, (slot, obs_dst_bits))| {
                let row = &eval_packed_bits[i * eval_stride..(i + 1) * eval_stride];
                slot.step_eval_into_f16(row, num_players, cfg, augment, obs_dst_bits)
            })
            .collect();

        Ok(Self::pack_completed_batch(per_slot))
    }

    pub fn step(&mut self, logits_flat: &[f32], values_flat: &[f32]) -> Result<SelfPlayBatch, String> {
        let n = self.slots.len();
        if logits_flat.len() != n * G::ACTION_DIM || values_flat.len() != n * MAX_SEATS {
            return Err(format!(
                "expected logits len {} and values len {}, got {} and {}",
                n * G::ACTION_DIM,
                n * MAX_SEATS,
                logits_flat.len(),
                values_flat.len()
            ));
        }

        let num_players = self.num_players;
        let cfg = self.cfg;
        let augment = self.augment;

        let per_slot: Vec<(Vec<CompletedSample>, usize, u64)> = self
            .slots
            .par_iter_mut()
            .enumerate()
            .map(|(i, slot)| {
                let l = &logits_flat[i * G::ACTION_DIM..(i + 1) * G::ACTION_DIM];
                let v = &values_flat[i * MAX_SEATS..(i + 1) * MAX_SEATS];
                slot.step_eval(l, v, num_players, cfg, augment)
            })
            .collect();

        Ok(Self::pack_completed_batch(per_slot))
    }

    fn pack_completed_batch(per_slot: Vec<(Vec<CompletedSample>, usize, u64)>) -> SelfPlayBatch {
        let num_samples: usize = per_slot.iter().map(|r| r.0.len()).sum();
        let mut obs = Vec::with_capacity(num_samples * G::OBS_DIM);
        let mut mask = Vec::with_capacity(num_samples * G::ACTION_DIM);
        let mut pi = Vec::with_capacity(num_samples * G::ACTION_DIM);
        let mut val = Vec::with_capacity(num_samples * MAX_SEATS);
        let mut aux = Vec::with_capacity(num_samples * G::AUX_DIM);
        let mut completed_games = 0usize;
        let mut completed_rounds_sum = 0u64;

        for (samples, g, r) in per_slot {
            completed_games += g;
            completed_rounds_sum += r;
            for s in samples {
                obs.extend_from_slice(&s.obs);
                mask.extend_from_slice(&s.mask);
                pi.extend_from_slice(&s.pi);
                val.extend_from_slice(&s.val);
                aux.extend_from_slice(&s.aux);
            }
        }

        SelfPlayBatch {
            num_samples,
            obs,
            mask,
            pi,
            val,
            aux,
            completed_games,
            completed_rounds_sum,
        }
    }
}

// ======================================================================
// 2. Duplicate-Deal Batched Evaluator (0-sim or MCTS, Neural vs Any)
// ======================================================================

pub struct EvalSummary {
    pub win_rate: f64,
    pub draw_rate: f64,
    pub avg_rounds: f64,
    pub avg_win_rounds: f64,
    pub value_mse: f64,
    pub value_brier: f64,
    pub total_games: usize,
}

struct EvalGame<G: TrainingGame> {
    state: G::State,
    hero_seat: usize,
    tree: GumbelTree<G::State>,
    steps: u32,
    finished: bool,
    pending_obs: Vec<f32>,
    pending_is_hero: bool,
    hero_root_preds: Vec<f32>,
    outcome: f32,
    final_rounds: u32,
    rng: StdRng,
}

impl<G: TrainingGame> EvalGame<G> {
    fn new(num_players: usize, deal_seed: u64, hero_seat: usize, rng_seed: u64) -> Self {
        Self {
            state: G::new_state(num_players, deal_seed),
            hero_seat,
            tree: GumbelTree::new(),
            steps: 0,
            finished: false,
            pending_obs: vec![0.0; G::OBS_DIM],
            pending_is_hero: true,
            hero_root_preds: Vec::with_capacity(48),
            outcome: 0.0,
            final_rounds: 0,
            rng: StdRng::seed_from_u64(rng_seed),
        }
    }

    fn finish_now(&mut self) {
        let tv = self.state.terminal_values();
        self.outcome = tv.get(self.hero_seat).copied().unwrap_or(0.0);
        self.final_rounds = self.state.round_num();
        self.finished = true;
    }

    fn advance_until_neural(&mut self, opponent: &str, opp_is_external: bool) {
        loop {
            if self.state.is_over() || self.steps >= G::MAX_STEPS_PER_GAME {
                self.finish_now();
                return;
            }

            let cur = self.state.current_player_idx();
            let is_hero = cur == self.hero_seat;

            if !is_hero && !opp_is_external {
                let act = G::builtin_action(&self.state, opponent, &mut self.rng);
                if self.state.step_action(act).is_err() {
                    self.finish_now();
                    return;
                }
                self.steps += 1;
                continue;
            }

            let legal = self.state.legal_actions();
            if legal.is_empty() {
                self.finish_now();
                return;
            }
            if legal.len() == 1 {
                if self.state.step_action(legal[0]).is_err() {
                    self.finish_now();
                    return;
                }
                self.steps += 1;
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
        opponent: &str,
        opp_is_external: bool,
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
                if self.state.step_action(outcome.action_id).is_err() {
                    self.finish_now();
                    return;
                }
                self.steps += 1;
                self.advance_until_neural(opponent, opp_is_external);
            }
        }
    }
}

pub struct BatchedEvalEngine<G: TrainingGame> {
    games: Vec<EvalGame<G>>,
    active_indices: Vec<usize>,
    num_players: usize,
    opponent: String,
    opp_is_external: bool,
    cfg_hero: GumbelConfig,
    cfg_opp: GumbelConfig,
}

impl<G: TrainingGame> BatchedEvalEngine<G> {
    pub fn new(
        num_deals: usize,
        num_players: usize,
        opponent: &str,
        hero_sims: usize,
        opp_sims: usize,
        seed: u64,
    ) -> Result<Self, String> {
        if !(2..=G::MAX_PLAYERS).contains(&num_players) {
            return Err(format!("num_players must be in 2..={}", G::MAX_PLAYERS));
        }
        G::validate_opponent(opponent)?;
        let opp_is_external = G::is_external_opponent(opponent);
        let opp_name = opponent.to_lowercase();
        let total = num_deals * num_players;

        let games: Vec<EvalGame<G>> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let deal_id = idx / num_players;
                let hero_seat = idx % num_players;
                let deal_seed = seed.wrapping_add((deal_id as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                let rng_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut g = EvalGame::<G>::new(num_players, deal_seed, hero_seat, rng_seed);
                g.advance_until_neural(&opp_name, opp_is_external);
                g
            })
            .collect();

        let active_indices: Vec<usize> = games
            .iter()
            .enumerate()
            .filter_map(|(i, g)| (!g.finished).then_some(i))
            .collect();

        let make_cfg = |sims: usize| GumbelConfig {
            num_sims: sims,
            max_considered: if sims >= 96 { 12 } else { 8 },
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };

        Ok(Self {
            games,
            active_indices,
            num_players,
            opponent: opp_name,
            opp_is_external,
            cfg_hero: make_cfg(hero_sims),
            cfg_opp: make_cfg(opp_sims),
        })
    }

    pub fn is_done(&self) -> bool {
        self.active_indices.is_empty()
    }

    pub fn pending_count(&self) -> usize {
        self.active_indices.len()
    }

    pub fn pending_batch(&self) -> (Vec<f32>, Vec<bool>) {
        let m = self.active_indices.len();
        let mut obs = Vec::with_capacity(m * G::OBS_DIM);
        let mut is_hero = Vec::with_capacity(m);
        for &idx in &self.active_indices {
            obs.extend_from_slice(&self.games[idx].pending_obs);
            is_hero.push(self.games[idx].pending_is_hero);
        }
        (obs, is_hero)
    }

    pub fn apply_eval(&mut self, logits_flat: &[f32], values_flat: &[f32]) -> Result<bool, String> {
        let m = self.active_indices.len();
        if m == 0 {
            return Ok(true);
        }
        if logits_flat.len() != m * G::ACTION_DIM || values_flat.len() != m * MAX_SEATS {
            return Err(format!(
                "expected logits len {} and values len {}",
                m * G::ACTION_DIM,
                m * MAX_SEATS
            ));
        }

        let num_players = self.num_players;
        let cfg_hero = self.cfg_hero;
        let cfg_opp = self.cfg_opp;
        let opponent = &self.opponent;
        let opp_is_external = self.opp_is_external;

        let mut slot_pos = vec![usize::MAX; self.games.len()];
        for (pos, &g_idx) in self.active_indices.iter().enumerate() {
            slot_pos[g_idx] = pos;
        }

        self.games.par_iter_mut().enumerate().for_each(|(g_idx, g)| {
            let pos = slot_pos[g_idx];
            if pos != usize::MAX {
                let l = &logits_flat[pos * G::ACTION_DIM..(pos + 1) * G::ACTION_DIM];
                let v = &values_flat[pos * MAX_SEATS..(pos + 1) * MAX_SEATS];
                g.feed_eval(l, v, num_players, cfg_hero, cfg_opp, opponent, opp_is_external);
            }
        });

        self.active_indices.retain(|&idx| !self.games[idx].finished);
        Ok(self.active_indices.is_empty())
    }

    /// Fused evaluation step consuming a single `[M, ACTION_DIM + MAX_SEATS]` packed array
    /// so Python evaluators perform one D2H transfer instead of two.
    pub fn apply_eval_packed(&mut self, eval_packed: &[f32]) -> Result<bool, String> {
        let m = self.active_indices.len();
        if m == 0 {
            return Ok(true);
        }
        let eval_stride = G::ACTION_DIM + MAX_SEATS;
        if eval_packed.len() != m * eval_stride {
            return Err(format!(
                "expected packed eval len {}, got {}",
                m * eval_stride,
                eval_packed.len()
            ));
        }

        let num_players = self.num_players;
        let cfg_hero = self.cfg_hero;
        let cfg_opp = self.cfg_opp;
        let opponent = &self.opponent;
        let opp_is_external = self.opp_is_external;

        let mut slot_pos = vec![usize::MAX; self.games.len()];
        for (pos, &g_idx) in self.active_indices.iter().enumerate() {
            slot_pos[g_idx] = pos;
        }

        self.games.par_iter_mut().enumerate().for_each(|(g_idx, g)| {
            let pos = slot_pos[g_idx];
            if pos != usize::MAX {
                let row = &eval_packed[pos * eval_stride..(pos + 1) * eval_stride];
                let l = &row[..G::ACTION_DIM];
                let v = &row[G::ACTION_DIM..eval_stride];
                g.feed_eval(l, v, num_players, cfg_hero, cfg_opp, opponent, opp_is_external);
            }
        });

        self.active_indices.retain(|&idx| !self.games[idx].finished);
        Ok(self.active_indices.is_empty())
    }

    pub fn summary(&self) -> EvalSummary {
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
        let avg_win_rounds = if wins > 0 { win_rounds as f64 / wins as f64 } else { 0.0 };
        let vc = v_cnt.max(1) as f64;
        EvalSummary {
            win_rate: wins as f64 / nf,
            draw_rate: draws as f64 / nf,
            avg_rounds: total_rounds as f64 / nf,
            avg_win_rounds,
            value_mse: v_sq_err / vc,
            value_brier: brier_sum / vc,
            total_games: self.games.len(),
        }
    }
}

/// Pure-Rust duplicate-deal matchup between two built-in bots for any `TrainingGame`.
pub fn benchmark_builtins<G: TrainingGame>(
    bot_a: &str,
    bot_b: &str,
    num_deals: usize,
    num_players: usize,
    seed: u64,
) -> Result<(f32, f32, f32), String> {
    if !(2..=G::MAX_PLAYERS).contains(&num_players) {
        return Err(format!("num_players must be in 2..={}", G::MAX_PLAYERS));
    }
    G::validate_opponent(bot_a)?;
    G::validate_opponent(bot_b)?;
    let ka = bot_a.to_lowercase();
    let kb = bot_b.to_lowercase();
    let total = num_deals * num_players;

    let stats: Vec<(f32, f32, u32)> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let deal_id = idx / num_players;
            let a_seat = idx % num_players;
            let deal_seed = seed.wrapping_add((deal_id as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let mut rng = StdRng::seed_from_u64(seed.wrapping_add(idx as u64));
            let mut state = G::new_state(num_players, deal_seed);
            let mut steps = 0u32;
            while !state.is_over() && steps < G::MAX_STEPS_PER_GAME {
                let kind = if state.current_player_idx() == a_seat { &ka } else { &kb };
                let act = G::builtin_action(&state, kind, &mut rng);
                if state.step_action(act).is_err() {
                    break;
                }
                steps += 1;
            }
            let tv = state.terminal_values()[a_seat];
            let win = f32::from(tv > 0.99);
            let draw = f32::from((0.0..=0.99).contains(&tv));
            (win, draw, state.round_num())
        })
        .collect();

    let n = total.max(1) as f32;
    Ok((
        stats.iter().map(|s| s.0).sum::<f32>() / n,
        stats.iter().map(|s| s.1).sum::<f32>() / n,
        stats.iter().map(|s| s.2 as f32).sum::<f32>() / n,
    ))
}
