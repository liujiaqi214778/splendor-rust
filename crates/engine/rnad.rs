//! Game-agnostic Rayon-parallel R-NaD (Regularized Nash Dynamics, Perolat et al., Science 2022)
//! self-play episode collector and Duplicate-Deal evaluator for imperfect-information games.
//!
//! Pure Rust (zero PyO3 / NumPy dependency). Any imperfect-information game plugs in by
//! implementing [`RnadGame`].

use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::base::RuleError;

/// Game-specific hook required to run vectorized R-NaD self-play and policy-sampling evaluation.
pub trait RnadGame: Send + Sync + 'static {
    type State: Clone + Send;

    const OBS_DIM: usize;
    const ACTION_DIM: usize;
    const MAX_PLAYERS: usize;
    const MAX_STEPS_PER_EPISODE: u32;

    fn new_episode(num_players: usize, deal_seed: u64) -> Self::State;
    fn num_players(state: &Self::State) -> usize;
    fn current_player_idx(state: &Self::State) -> usize;
    fn is_over(state: &Self::State) -> bool;
    fn encode_obs(state: &Self::State) -> Vec<f32>;
    fn legal_mask(state: &Self::State) -> Vec<bool>;
    fn step_action(state: &mut Self::State, action_id: usize) -> Result<(), RuleError>;

    /// Terminal scalar reward for each seat `0..num_players` (e.g., chip delta in BB for poker).
    fn terminal_rewards(state: &Self::State) -> Vec<f32>;

    fn validate_opponent(name: &str) -> Result<(), String>;
    fn is_external_opponent(name: &str) -> bool {
        name.eq_ignore_ascii_case("external")
    }
    fn builtin_action(state: &Self::State, opponent: &str, rng: &mut StdRng) -> usize;
}

// ======================================================================
// 1. Vectorized R-NaD Self-Play Episode Collector
// ======================================================================

struct PendingStep {
    obs: Vec<f32>,
    mask: Vec<bool>,
    action: u16,
    behav_prob: f32,
    seat: u8,
}

/// Completed per-decision batch emitted by [`RnadRolloutEngine::step`].
///
/// Steps from the same episode are stored contiguously and share a monotonically increasing
/// `episode_id`, allowing exact per-seat backward V-trace / R-NaD computation in Python/PyTorch.
pub struct RnadEpisodeBatch {
    pub num_steps: usize,
    pub obs: Vec<f32>,         // [M * OBS_DIM]
    pub mask: Vec<bool>,       // [M * ACTION_DIM]
    pub actions: Vec<i64>,     // [M]
    pub behav_probs: Vec<f32>, // [M]
    pub seats: Vec<i32>,       // [M]
    pub episode_ids: Vec<i64>, // [M]
    pub rewards: Vec<f32>,     // [M] terminal reward for that step's acting seat
    pub completed_episodes: usize,
}

struct RnadSlot<G: RnadGame> {
    state: G::State,
    history: Vec<PendingStep>,
    steps: u32,
    pending_obs: Vec<f32>,
    pending_mask: Vec<bool>,
    rng: StdRng,
}

impl<G: RnadGame> RnadSlot<G> {
    fn new(num_players: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let deal_seed: u64 = rng.random();
        let state = G::new_episode(num_players, deal_seed);
        let mut slot = Self {
            state,
            history: Vec::with_capacity(24),
            steps: 0,
            pending_obs: vec![0.0; G::OBS_DIM],
            pending_mask: vec![false; G::ACTION_DIM],
            rng,
        };
        slot.park_at_decision(num_players);
        slot
    }

    fn reset(&mut self, num_players: usize) {
        let deal_seed: u64 = self.rng.random();
        self.state = G::new_episode(num_players, deal_seed);
        self.history.clear();
        self.steps = 0;
    }

    /// Advance forced single-action or terminal states until a real decision is ready.
    /// Returns completed episodes `(steps, terminal_rewards)` produced along the way.
    fn park_at_decision(&mut self, num_players: usize) -> Vec<(Vec<PendingStep>, Vec<f32>)> {
        let mut done = Vec::new();
        loop {
            if G::is_over(&self.state) || self.steps >= G::MAX_STEPS_PER_EPISODE {
                if !self.history.is_empty() {
                    let rew = G::terminal_rewards(&self.state);
                    done.push((std::mem::take(&mut self.history), rew));
                }
                self.reset(num_players);
                continue;
            }
            let mask = G::legal_mask(&self.state);
            let legal_count = mask.iter().filter(|&&ok| ok).count();
            if legal_count == 0 {
                if !self.history.is_empty() {
                    let rew = G::terminal_rewards(&self.state);
                    done.push((std::mem::take(&mut self.history), rew));
                }
                self.reset(num_players);
                continue;
            }
            if legal_count == 1 {
                let act = mask.iter().position(|&ok| ok).unwrap_or(0);
                if G::step_action(&mut self.state, act).is_err() {
                    self.reset(num_players);
                } else {
                    self.steps += 1;
                }
                continue;
            }
            self.pending_obs = G::encode_obs(&self.state);
            self.pending_mask = mask;
            return done;
        }
    }

    fn apply_action(
        &mut self,
        action: usize,
        behav_prob: f32,
        num_players: usize,
    ) -> Vec<(Vec<PendingStep>, Vec<f32>)> {
        let seat = G::current_player_idx(&self.state) as u8;
        let legal_act = if self.pending_mask.get(action).copied().unwrap_or(false) {
            action
        } else {
            self.pending_mask.iter().position(|&ok| ok).unwrap_or(0)
        };
        self.history.push(PendingStep {
            obs: std::mem::take(&mut self.pending_obs),
            mask: std::mem::take(&mut self.pending_mask),
            action: legal_act as u16,
            behav_prob: behav_prob.clamp(1e-6, 1.0),
            seat,
        });
        if G::step_action(&mut self.state, legal_act).is_err() {
            self.reset(num_players);
        } else {
            self.steps += 1;
        }
        self.park_at_decision(num_players)
    }
}

pub struct RnadRolloutEngine<G: RnadGame> {
    slots: Vec<RnadSlot<G>>,
    num_players: usize,
    next_episode_id: i64,
}

impl<G: RnadGame> RnadRolloutEngine<G> {
    pub fn new(num_envs: usize, num_players: usize, seed: u64) -> Result<Self, String> {
        if !(2..=G::MAX_PLAYERS).contains(&num_players) {
            return Err(format!("num_players must be in 2..={}", G::MAX_PLAYERS));
        }
        let slots: Vec<RnadSlot<G>> = (0..num_envs.max(1))
            .into_par_iter()
            .map(|i| {
                let s = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                RnadSlot::<G>::new(num_players, s)
            })
            .collect();
        Ok(Self {
            slots,
            num_players,
            next_episode_id: 1,
        })
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn current_obs_and_mask(&self) -> (Vec<f32>, Vec<bool>) {
        let n = self.slots.len();
        let mut obs = Vec::with_capacity(n * G::OBS_DIM);
        let mut mask = Vec::with_capacity(n * G::ACTION_DIM);
        for s in &self.slots {
            obs.extend_from_slice(&s.pending_obs);
            mask.extend_from_slice(&s.pending_mask);
        }
        (obs, mask)
    }

    /// Write current observations (`f32`) and legal masks directly into caller-owned buffers.
    pub fn write_current_obs_and_mask_into(
        &self,
        obs_out: &mut [f32],
        mask_out: &mut [bool],
    ) -> Result<(), String> {
        let n = self.slots.len();
        if obs_out.len() != n * G::OBS_DIM || mask_out.len() != n * G::ACTION_DIM {
            return Err(format!(
                "expected obs len {} and mask len {}, got {} and {}",
                n * G::OBS_DIM,
                n * G::ACTION_DIM,
                obs_out.len(),
                mask_out.len()
            ));
        }
        for ((slot, o_dst), m_dst) in self
            .slots
            .iter()
            .zip(obs_out.chunks_exact_mut(G::OBS_DIM))
            .zip(mask_out.chunks_exact_mut(G::ACTION_DIM))
        {
            o_dst.copy_from_slice(&slot.pending_obs);
            m_dst.copy_from_slice(&slot.pending_mask);
        }
        Ok(())
    }

    /// Write current observations encoded as IEEE-754 binary16 (`u16` bits) and legal masks
    /// directly into caller-owned buffers (e.g. CUDA pinned FP16 staging memory).
    pub fn write_current_obs_and_mask_into_f16(
        &self,
        obs_out_bits: &mut [u16],
        mask_out: &mut [bool],
    ) -> Result<(), String> {
        let n = self.slots.len();
        if obs_out_bits.len() != n * G::OBS_DIM || mask_out.len() != n * G::ACTION_DIM {
            return Err(format!(
                "expected obs_f16 len {} and mask len {}, got {} and {}",
                n * G::OBS_DIM,
                n * G::ACTION_DIM,
                obs_out_bits.len(),
                mask_out.len()
            ));
        }
        for ((slot, o_dst), m_dst) in self
            .slots
            .iter()
            .zip(obs_out_bits.chunks_exact_mut(G::OBS_DIM))
            .zip(mask_out.chunks_exact_mut(G::ACTION_DIM))
        {
            for (dst, &v) in o_dst.iter_mut().zip(&slot.pending_obs) {
                *dst = f16::from_f32(v).to_bits();
            }
            m_dst.copy_from_slice(&slot.pending_mask);
        }
        Ok(())
    }

    pub fn step(&mut self, actions: &[i64], behav_probs: &[f32]) -> Result<RnadEpisodeBatch, String> {
        let n = self.slots.len();
        if actions.len() != n || behav_probs.len() != n {
            return Err(format!(
                "expected actions len {n} and probs len {n}, got {} and {}",
                actions.len(),
                behav_probs.len()
            ));
        }
        let num_players = self.num_players;
        let per_slot: Vec<Vec<(Vec<PendingStep>, Vec<f32>)>> = self
            .slots
            .par_iter_mut()
            .enumerate()
            .map(|(i, slot)| slot.apply_action(actions[i].max(0) as usize, behav_probs[i], num_players))
            .collect();

        Ok(self.pack_completed_episodes(per_slot))
    }

    /// Fused step + in-place next-obs (`f32`) & mask write reading a single packed `[N, 2]`
    /// `(action_id as f32, behav_prob)` buffer from one D2H transfer.
    pub fn step_packed_into(
        &mut self,
        action_prob_packed: &[f32],
        next_obs_out: &mut [f32],
        next_mask_out: &mut [bool],
    ) -> Result<RnadEpisodeBatch, String> {
        let n = self.slots.len();
        if action_prob_packed.len() != n * 2 {
            return Err(format!(
                "expected packed action_prob len {}, got {}",
                n * 2,
                action_prob_packed.len()
            ));
        }
        if next_obs_out.len() != n * G::OBS_DIM || next_mask_out.len() != n * G::ACTION_DIM {
            return Err(format!(
                "expected next_obs len {} and next_mask len {}, got {} and {}",
                n * G::OBS_DIM,
                n * G::ACTION_DIM,
                next_obs_out.len(),
                next_mask_out.len()
            ));
        }
        let num_players = self.num_players;
        let per_slot: Vec<Vec<(Vec<PendingStep>, Vec<f32>)>> = self
            .slots
            .par_iter_mut()
            .zip(next_obs_out.par_chunks_exact_mut(G::OBS_DIM))
            .zip(next_mask_out.par_chunks_exact_mut(G::ACTION_DIM))
            .enumerate()
            .map(|(i, ((slot, o_dst), m_dst))| {
                let act = action_prob_packed[i * 2].round().max(0.0) as usize;
                let prob = action_prob_packed[i * 2 + 1];
                let eps = slot.apply_action(act, prob, num_players);
                o_dst.copy_from_slice(&slot.pending_obs);
                m_dst.copy_from_slice(&slot.pending_mask);
                eps
            })
            .collect();

        Ok(self.pack_completed_episodes(per_slot))
    }

    /// Fused step + in-place next-obs (IEEE-754 binary16 `u16` bits) & mask write reading
    /// a single packed `[N, 2]` `(action_id as f32, behav_prob)` buffer.
    pub fn step_packed_into_f16(
        &mut self,
        action_prob_packed: &[f32],
        next_obs_out_bits: &mut [u16],
        next_mask_out: &mut [bool],
    ) -> Result<RnadEpisodeBatch, String> {
        let n = self.slots.len();
        if action_prob_packed.len() != n * 2 {
            return Err(format!(
                "expected packed action_prob len {}, got {}",
                n * 2,
                action_prob_packed.len()
            ));
        }
        if next_obs_out_bits.len() != n * G::OBS_DIM || next_mask_out.len() != n * G::ACTION_DIM {
            return Err(format!(
                "expected next_obs_f16 len {} and next_mask len {}, got {} and {}",
                n * G::OBS_DIM,
                n * G::ACTION_DIM,
                next_obs_out_bits.len(),
                next_mask_out.len()
            ));
        }
        let num_players = self.num_players;
        let per_slot: Vec<Vec<(Vec<PendingStep>, Vec<f32>)>> = self
            .slots
            .par_iter_mut()
            .zip(next_obs_out_bits.par_chunks_exact_mut(G::OBS_DIM))
            .zip(next_mask_out.par_chunks_exact_mut(G::ACTION_DIM))
            .enumerate()
            .map(|(i, ((slot, o_dst), m_dst))| {
                let act = action_prob_packed[i * 2].round().max(0.0) as usize;
                let prob = action_prob_packed[i * 2 + 1];
                let eps = slot.apply_action(act, prob, num_players);
                for (dst, &v) in o_dst.iter_mut().zip(&slot.pending_obs) {
                    *dst = f16::from_f32(v).to_bits();
                }
                m_dst.copy_from_slice(&slot.pending_mask);
                eps
            })
            .collect();

        Ok(self.pack_completed_episodes(per_slot))
    }

    fn pack_completed_episodes(
        &mut self,
        per_slot: Vec<Vec<(Vec<PendingStep>, Vec<f32>)>>,
    ) -> RnadEpisodeBatch {
        let completed_episodes: usize = per_slot.iter().map(Vec::len).sum();
        let num_steps: usize = per_slot
            .iter()
            .flat_map(|v| v.iter())
            .map(|(steps, _)| steps.len())
            .sum();

        let mut obs = Vec::with_capacity(num_steps * G::OBS_DIM);
        let mut mask = Vec::with_capacity(num_steps * G::ACTION_DIM);
        let mut out_actions = Vec::with_capacity(num_steps);
        let mut out_probs = Vec::with_capacity(num_steps);
        let mut seats = Vec::with_capacity(num_steps);
        let mut episode_ids = Vec::with_capacity(num_steps);
        let mut rewards = Vec::with_capacity(num_steps);

        for slot_eps in per_slot {
            for (ep_steps, term_rew) in slot_eps {
                let ep_id = self.next_episode_id;
                self.next_episode_id += 1;
                for st in ep_steps {
                    let r = term_rew.get(st.seat as usize).copied().unwrap_or(0.0);
                    obs.extend_from_slice(&st.obs);
                    mask.extend_from_slice(&st.mask);
                    out_actions.push(st.action as i64);
                    out_probs.push(st.behav_prob);
                    seats.push(st.seat as i32);
                    episode_ids.push(ep_id);
                    rewards.push(r);
                }
            }
        }

        RnadEpisodeBatch {
            num_steps,
            obs,
            mask,
            actions: out_actions,
            behav_probs: out_probs,
            seats,
            episode_ids,
            rewards,
            completed_episodes,
        }
    }
}

// ======================================================================
// 2. Duplicate-Deal Batched Policy Evaluator (mBB/hand & Win Rate)
// ======================================================================

pub struct RnadEvalSummary {
    pub mean_reward_bb: f64,
    pub mbb_per_hand: f64,
    pub win_rate: f64,
    pub total_hands: usize,
}

struct RnadEvalHand<G: RnadGame> {
    state: G::State,
    hero_seat: usize,
    steps: u32,
    finished: bool,
    pending_obs: Vec<f32>,
    pending_mask: Vec<bool>,
    pending_is_hero: bool,
    hero_reward: f32,
    rng: StdRng,
}

impl<G: RnadGame> RnadEvalHand<G> {
    fn new(num_players: usize, deal_seed: u64, hero_seat: usize, rng_seed: u64) -> Self {
        Self {
            state: G::new_episode(num_players, deal_seed),
            hero_seat,
            steps: 0,
            finished: false,
            pending_obs: vec![0.0; G::OBS_DIM],
            pending_mask: vec![false; G::ACTION_DIM],
            pending_is_hero: true,
            hero_reward: 0.0,
            rng: StdRng::seed_from_u64(rng_seed),
        }
    }

    fn finish_now(&mut self) {
        let rew = G::terminal_rewards(&self.state);
        self.hero_reward = rew.get(self.hero_seat).copied().unwrap_or(0.0);
        self.finished = true;
    }

    fn advance_until_neural(&mut self, opponent: &str, opp_is_external: bool) {
        loop {
            if G::is_over(&self.state) || self.steps >= G::MAX_STEPS_PER_EPISODE {
                self.finish_now();
                return;
            }
            let cur = G::current_player_idx(&self.state);
            let is_hero = cur == self.hero_seat;
            if !is_hero && !opp_is_external {
                let act = G::builtin_action(&self.state, opponent, &mut self.rng);
                if G::step_action(&mut self.state, act).is_err() {
                    self.finish_now();
                    return;
                }
                self.steps += 1;
                continue;
            }
            let mask = G::legal_mask(&self.state);
            let legal_count = mask.iter().filter(|&&ok| ok).count();
            if legal_count == 0 {
                self.finish_now();
                return;
            }
            if legal_count == 1 {
                let act = mask.iter().position(|&ok| ok).unwrap_or(0);
                if G::step_action(&mut self.state, act).is_err() {
                    self.finish_now();
                    return;
                }
                self.steps += 1;
                continue;
            }
            self.pending_obs = G::encode_obs(&self.state);
            self.pending_mask = mask;
            self.pending_is_hero = is_hero;
            return;
        }
    }
}

pub struct RnadEvalEngine<G: RnadGame> {
    hands: Vec<RnadEvalHand<G>>,
    active_indices: Vec<usize>,
    opponent: String,
    opp_is_external: bool,
}

impl<G: RnadGame> RnadEvalEngine<G> {
    pub fn new(
        num_deals: usize,
        num_players: usize,
        opponent: &str,
        seed: u64,
    ) -> Result<Self, String> {
        if !(2..=G::MAX_PLAYERS).contains(&num_players) {
            return Err(format!("num_players must be in 2..={}", G::MAX_PLAYERS));
        }
        G::validate_opponent(opponent)?;
        let opp_is_external = G::is_external_opponent(opponent);
        let opp_name = opponent.to_lowercase();
        let total = num_deals * num_players;

        let hands: Vec<RnadEvalHand<G>> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let deal_id = idx / num_players;
                let hero_seat = idx % num_players;
                let deal_seed = seed.wrapping_add((deal_id as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                let rng_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut h = RnadEvalHand::<G>::new(num_players, deal_seed, hero_seat, rng_seed);
                h.advance_until_neural(&opp_name, opp_is_external);
                h
            })
            .collect();

        let active_indices = hands
            .iter()
            .enumerate()
            .filter_map(|(i, h)| (!h.finished).then_some(i))
            .collect();

        Ok(Self {
            hands,
            active_indices,
            opponent: opp_name,
            opp_is_external,
        })
    }

    pub fn is_done(&self) -> bool {
        self.active_indices.is_empty()
    }

    pub fn pending_count(&self) -> usize {
        self.active_indices.len()
    }

    pub fn pending_batch(&self) -> (Vec<f32>, Vec<bool>, Vec<bool>) {
        let m = self.active_indices.len();
        let mut obs = Vec::with_capacity(m * G::OBS_DIM);
        let mut mask = Vec::with_capacity(m * G::ACTION_DIM);
        let mut is_hero = Vec::with_capacity(m);
        for &idx in &self.active_indices {
            obs.extend_from_slice(&self.hands[idx].pending_obs);
            mask.extend_from_slice(&self.hands[idx].pending_mask);
            is_hero.push(self.hands[idx].pending_is_hero);
        }
        (obs, mask, is_hero)
    }

    pub fn apply_actions(&mut self, actions: &[i64]) -> Result<bool, String> {
        let m = self.active_indices.len();
        if m == 0 {
            return Ok(true);
        }
        if actions.len() != m {
            return Err(format!("expected {m} actions, got {}", actions.len()));
        }
        let opp = &self.opponent;
        let ext = self.opp_is_external;
        let mut active_refs: Vec<(usize, &mut RnadEvalHand<G>)> = Vec::with_capacity(m);
        let mut act_pos = 0usize;
        for (i, h) in self.hands.iter_mut().enumerate() {
            if act_pos < m && self.active_indices[act_pos] == i {
                active_refs.push((act_pos, h));
                act_pos += 1;
            }
        }
        active_refs.into_par_iter().for_each(|(pos, h)| {
            let act = actions[pos].max(0) as usize;
            let legal_act = if h.pending_mask.get(act).copied().unwrap_or(false) {
                act
            } else {
                h.pending_mask.iter().position(|&ok| ok).unwrap_or(0)
            };
            if G::step_action(&mut h.state, legal_act).is_err() {
                h.finish_now();
            } else {
                h.steps += 1;
                h.advance_until_neural(opp, ext);
            }
        });

        self.active_indices.retain(|&idx| !self.hands[idx].finished);
        Ok(self.active_indices.is_empty())
    }

    pub fn summary(&self) -> RnadEvalSummary {
        let total = self.hands.len().max(1);
        let sum_bb: f64 = self.hands.iter().map(|h| h.hero_reward as f64).sum();
        let wins = self.hands.iter().filter(|h| h.hero_reward > 1e-6).count();
        let mean_bb = sum_bb / (total as f64);
        RnadEvalSummary {
            mean_reward_bb: mean_bb,
            mbb_per_hand: mean_bb * 1000.0,
            win_rate: wins as f64 / (total as f64),
            total_hands: self.hands.len(),
        }
    }
}
