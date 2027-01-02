//! Game-agnostic pure-Rust `tract-onnx` neural bot (`OnnxMctsBot`) supporting both
//! batched Determinized Gumbel AlphaZero MCTS and direct temperature-softmax `policy_sample`.

use std::path::Path;
use std::sync::Arc;

use boardgame_engine::mcts::softmax_slice;
use boardgame_engine::{
    GumbelConfig, LeafValue, MAX_SEATS, NeuralState, run_determinized_gumbel_mcts,
};
use futures::future::BoxFuture;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::Factoid;
use tract_onnx::tract_hir::internal::DimLike;

use crate::compute::ComputePool;
use crate::model_zoo::OnnxModelMeta;

use super::{BotAgent, BotDecision, BotTurnContext, HeuristicBot};

pub(super) type RunnableOnnxModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

fn build_runnable_onnx_plan(
    path: &Path,
    batch_size: usize,
    obs_dim: Option<usize>,
) -> Result<RunnableOnnxModel, String> {
    let mut model = tract_onnx::onnx()
        .model_for_path(path)
        .map_err(|e| format!("failed to load ONNX '{}': {e}", path.display()))?;
    let inferred_dim = obs_dim.or_else(|| {
        model.input_fact(0).ok().and_then(|f| {
            let dims = f.shape.dims().collect::<Vec<_>>();
            dims.last()
                .and_then(|d| d.concretize()?.to_usize().ok())
        })
    });
    if let Some(dim) = inferred_dim {
        model = model
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(batch_size, dim)))
            .map_err(|e| format!("failed to set ONNX input shape [{batch_size}, {dim}]: {e}"))?;
    }
    model
        .into_optimized()
        .map_err(|e| format!("failed to optimize ONNX graph: {e}"))?
        .into_runnable()
        .map_err(|e| format!("failed to build runnable ONNX plan: {e}"))
}

/// Game-agnostic Neural Policy+Value Bot with online Batched Determinized Gumbel AlphaZero MCTS.
///
/// Works with any game whose `GameMatch::neural_state()` returns `Some(Box<dyn NeuralState>)`.
/// Offloads pure-Rust `tract-onnx` + tree search onto `ComputePool` so Tokio IO never blocks.
pub struct OnnxMctsBot {
    model_name: String,
    game_name: Option<String>,
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
    pub(super) plan: Arc<RunnableOnnxModel>,
    /// Optional static `batch_size = K` plan (`K = num_determinizations > 1`) cached alongside
    /// the `batch_size = 1` plan so lockstep MCTS leaf batches execute as one fused GEMM instead
    /// of `K` separate single-row GEMV passes.
    pub(super) batch_plan: Option<(usize, Arc<RunnableOnnxModel>)>,
    gumbel_config: GumbelConfig,
    pub(super) num_determinizations: usize,
    pub(super) policy_sample: bool,
    sample_temp: f32,
}

impl OnnxMctsBot {
    pub fn load(
        model_name: impl Into<String>,
        path: &Path,
        mcts_sims: usize,
    ) -> Result<Self, String> {
        let meta = read_onnx_meta(path);
        Self::load_with_meta(model_name, path, meta, mcts_sims)
    }

    pub fn load_with_meta(
        model_name: impl Into<String>,
        path: &Path,
        meta: OnnxModelMeta,
        mcts_sims: usize,
    ) -> Result<Self, String> {
        let plan = build_runnable_onnx_plan(path, 1, meta.obs_dim)?;

        let obs_dim = plan
            .model()
            .input_fact(0)
            .ok()
            .and_then(|f| f.shape.as_concrete().and_then(|d| d.last().copied()))
            .or(meta.obs_dim)
            .ok_or_else(|| format!("cannot determine obs_dim for '{}'", path.display()))?;
        let action_dim = plan
            .model()
            .output_fact(0)
            .ok()
            .and_then(|f| f.shape.as_concrete().and_then(|d| d.last().copied()))
            .ok_or_else(|| format!("cannot determine action_dim for '{}'", path.display()))?;

        // Ensure every determinized world gets >= 32 deep simulations so Gumbel Sequential
        // Halving builds real multi-ply lookahead rather than shallow 1-visit noise.
        let num_determinizations = if mcts_sims >= 128 {
            4
        } else if mcts_sims >= 64 {
            2
        } else {
            1
        };

        let gumbel_config = GumbelConfig {
            num_sims: mcts_sims,
            max_considered: if mcts_sims >= 128 {
                8
            } else if mcts_sims >= 32 {
                6
            } else {
                4
            },
            c_visit: 50.0,
            c_scale: 0.1,
            add_gumbel: false,
            ..GumbelConfig::default()
        };

        let policy_sample = meta
            .inference_mode
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case("policy_sample"));
        let sample_temp = meta.temperature.unwrap_or(1.0).clamp(0.05, 5.0);

        let batch_plan = if !policy_sample && num_determinizations > 1 {
            match build_runnable_onnx_plan(path, num_determinizations, Some(obs_dim)) {
                Ok(bp) => Some((num_determinizations, Arc::new(bp))),
                Err(err) => {
                    tracing::debug!(
                        "ONNX model '{}' does not support static batch_size={}: {}; falling back to batch=1 plan",
                        path.display(),
                        num_determinizations,
                        err
                    );
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            model_name: model_name.into(),
            game_name: meta.game,
            obs_dim,
            action_dim,
            plan: Arc::new(plan),
            batch_plan,
            gumbel_config,
            num_determinizations,
            policy_sample,
            sample_temp,
        })
    }

    pub fn eval_single(
        plan: &RunnableOnnxModel,
        obs: &[f32],
        action_dim: usize,
    ) -> Result<(Vec<f32>, LeafValue), String> {
        let input = Tensor::from_shape(&[1, obs.len()], obs)
            .map_err(|e| format!("tensor build failed: {e}"))?;
        let outputs = plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let logits = outputs[0]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid logits output: {e}"))?;
        let values = outputs[1]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid value output: {e}"))?;

        if logits.len() < action_dim || values.is_empty() {
            return Err(format!(
                "unexpected ONNX output sizes: logits={}, value={}",
                logits.len(),
                values.len()
            ));
        }

        let leaf_value = if values.len() > 1 {
            LeafValue::PerSeat(values.iter().map(|v| v.clamp(-1.0, 1.0)).collect())
        } else {
            LeafValue::Scalar(values[0].clamp(-1.0, 1.0))
        };
        Ok((logits[..action_dim].to_vec(), leaf_value))
    }

    fn run_plan_batch(
        plan: &RunnableOnnxModel,
        obs_flat: &[f32],
        batch_size: usize,
        obs_dim: usize,
        action_dim: usize,
        num_players: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let input = Tensor::from_shape(&[batch_size, obs_dim], obs_flat)
            .map_err(|e| format!("tensor build failed: {e}"))?;
        let outputs = plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let logits = outputs[0]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid logits output: {e}"))?;
        let values = outputs[1]
            .as_slice::<f32>()
            .map_err(|e| format!("invalid value output: {e}"))?;

        if logits.len() < batch_size * action_dim || values.len() < batch_size {
            return Err(format!(
                "unexpected ONNX output sizes (batch={batch_size}): logits={}, value={}",
                logits.len(),
                values.len()
            ));
        }

        let val_dim = values.len() / batch_size;
        let mut vals_out = vec![0.0f32; batch_size * MAX_SEATS];
        let k_players = num_players.clamp(2, MAX_SEATS);
        for i in 0..batch_size {
            let src = &values[i * val_dim..(i + 1) * val_dim];
            let dst = &mut vals_out[i * MAX_SEATS..(i + 1) * MAX_SEATS];
            if val_dim == 1 {
                let v = src[0].clamp(-1.0, 1.0);
                dst[0] = v;
                let opp = -v / ((k_players - 1) as f32);
                for slot in dst.iter_mut().take(k_players).skip(1) {
                    *slot = opp;
                }
            } else {
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.clamp(-1.0, 1.0);
                }
            }
        }
        Ok((logits[..batch_size * action_dim].to_vec(), vals_out))
    }

    /// Evaluate a batch of `batch_size` leaf observations:
    /// - When `allow_parallel` is true (spare CPU cores available), fans out `batch=1` across Rayon
    ///   for minimum wall-clock latency (`~3.4x` faster than single-core batched GEMM at `K=4`).
    /// - When `allow_parallel` is false (pool saturated by concurrent rooms), prefers the cached
    ///   static `batch_size = K` plan (`+5–10%` single-core throughput over `K` sequential `batch=1`
    ///   calls) and otherwise falls back to sequential `batch=1`.
    pub fn eval_batch(
        plan_single: &RunnableOnnxModel,
        obs_flat: &[f32],
        batch_size: usize,
        obs_dim: usize,
        action_dim: usize,
        num_players: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        Self::eval_batch_mode(
            plan_single,
            None,
            obs_flat,
            batch_size,
            obs_dim,
            action_dim,
            num_players,
            true,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn eval_batch_mode(
        plan_single: &RunnableOnnxModel,
        batch_plan: Option<(usize, &RunnableOnnxModel)>,
        obs_flat: &[f32],
        batch_size: usize,
        obs_dim: usize,
        action_dim: usize,
        num_players: usize,
        allow_parallel: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if batch_size == 1 {
            return Self::run_plan_batch(plan_single, obs_flat, 1, obs_dim, action_dim, num_players);
        }
        if !allow_parallel
            && let Some((k, plan_k)) = batch_plan
            && batch_size == k
        {
            return Self::run_plan_batch(plan_k, obs_flat, batch_size, obs_dim, action_dim, num_players);
        }

        let pairs: Vec<(Vec<f32>, Vec<f32>)> = if allow_parallel {
            let results: Result<Vec<(Vec<f32>, Vec<f32>)>, String> = (0..batch_size)
                .into_par_iter()
                .map(|i| {
                    let row = &obs_flat[i * obs_dim..(i + 1) * obs_dim];
                    Self::run_plan_batch(plan_single, row, 1, obs_dim, action_dim, num_players)
                })
                .collect();
            results?
        } else {
            let mut out = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                let row = &obs_flat[i * obs_dim..(i + 1) * obs_dim];
                out.push(Self::run_plan_batch(
                    plan_single,
                    row,
                    1,
                    obs_dim,
                    action_dim,
                    num_players,
                )?);
            }
            out
        };

        let mut logits_all = Vec::with_capacity(batch_size * action_dim);
        let mut vals_all = Vec::with_capacity(batch_size * MAX_SEATS);
        for (l, v) in pairs {
            logits_all.extend_from_slice(&l);
            vals_all.extend_from_slice(&v);
        }
        Ok((logits_all, vals_all))
    }

    /// Sample a legal action directly from the softmax policy distribution (for R-NaD / mixed-strategy games).
    fn sample_policy_action(
        plan: &RunnableOnnxModel,
        state: &dyn NeuralState,
        action_dim: usize,
        temp: f32,
        rng: &mut StdRng,
    ) -> Result<usize, String> {
        let mask = state.legal_mask();
        let legal: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        if legal.is_empty() {
            return Ok(0);
        }
        if legal.len() == 1 {
            return Ok(legal[0]);
        }
        let obs = state.encode_obs();
        let (logits, _) = Self::eval_single(plan, &obs, action_dim)?;
        let legal_logits: Vec<f32> = legal
            .iter()
            .map(|&a| logits.get(a).copied().unwrap_or(0.0))
            .collect();
        let probs = softmax_slice(&legal_logits, temp);
        let u: f32 = rng.random();
        let mut cdf = 0.0f32;
        for (&act, &p) in legal.iter().zip(probs.iter()) {
            cdf += p;
            if u <= cdf {
                return Ok(act);
            }
        }
        Ok(*legal.last().unwrap_or(&0))
    }

    /// Run either direct policy sampling (`policy_sample`) or Batched Determinized Gumbel MCTS.
    pub fn pick_action_id(&self, state: &dyn NeuralState) -> usize {
        self.pick_action_id_mode(state, true)
    }

    /// Like [`Self::pick_action_id`], but lets callers control nested Rayon world-parallelism.
    /// Pass `allow_parallel = false` when outer game threads already saturate CPU cores to avoid
    /// Rayon fork-join oversubscription and unlock the cached static `batch_size = K` plan.
    pub fn pick_action_id_mode(&self, state: &dyn NeuralState, allow_parallel: bool) -> usize {
        let mut rng = StdRng::from_os_rng();
        if self.policy_sample {
            return Self::sample_policy_action(
                &self.plan,
                state,
                self.action_dim,
                self.sample_temp,
                &mut rng,
            )
            .unwrap_or(0);
        }
        let plan = &self.plan;
        let batch_plan_ref = self.batch_plan.as_ref().map(|(k, p)| (*k, p.as_ref()));
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let num_players = state.num_players();
        run_determinized_gumbel_mcts(
            state,
            self.gumbel_config,
            self.num_determinizations,
            &mut rng,
            |obs_flat, bsz| {
                Self::eval_batch_mode(
                    plan,
                    batch_plan_ref,
                    obs_flat,
                    bsz,
                    obs_dim,
                    action_dim,
                    num_players,
                    allow_parallel,
                )
                .unwrap_or_else(|_| (vec![0.0; bsz * action_dim], vec![0.0; bsz * MAX_SEATS]))
            },
        )
    }
}

impl BotAgent for OnnxMctsBot {
    fn model_label(&self) -> String {
        self.model_name.clone()
    }

    fn needs_neural_state(&self) -> bool {
        true
    }

    fn decide<'a>(
        &'a self,
        mut ctx: BotTurnContext,
        compute: &'a ComputePool,
    ) -> BoxFuture<'a, BotDecision> {
        Box::pin(async move {
            if ctx.legal_actions.len() <= 1 {
                return BotDecision::plain(HeuristicBot::pick_best(&ctx));
            }
            let Some(state) = ctx.neural_state.take() else {
                return BotDecision::fallback(
                    &ctx,
                    None,
                    format!(
                        "ONNX bot '{}' has no NeuralState for game '{}'; falling back to HeuristicBot",
                        self.model_name, ctx.game_name
                    ),
                );
            };
            if let Some(expected_game) = &self.game_name
                && !expected_game.eq_ignore_ascii_case(state.game_name())
            {
                return BotDecision::fallback(
                    &ctx,
                    None,
                    format!(
                        "ONNX bot '{}' targets '{}' (got '{}'); falling back to HeuristicBot",
                        self.model_name,
                        expected_game,
                        state.game_name()
                    ),
                );
            }
            if state.obs_dim() != self.obs_dim || state.action_dim() != self.action_dim {
                return BotDecision::fallback(
                    &ctx,
                    None,
                    format!(
                        "ONNX bot '{}' shape mismatch (model {}x{}, game {}x{}); falling back to HeuristicBot",
                        self.model_name,
                        self.obs_dim,
                        self.action_dim,
                        state.obs_dim(),
                        state.action_dim()
                    ),
                );
            }

            let plan = self.plan.clone();
            let batch_plan = self.batch_plan.clone();
            let cfg = self.gumbel_config;
            let num_det = self.num_determinizations;
            let obs_dim = self.obs_dim;
            let action_dim = self.action_dim;
            let policy_sample = self.policy_sample;
            let sample_temp = self.sample_temp;

            let pool_probe = compute.clone();
            let res = compute
                .spawn_cpu(move || {
                    let mut rng = StdRng::from_os_rng();
                    if policy_sample {
                        let chosen = Self::sample_policy_action(
                            &plan,
                            state.as_ref(),
                            action_dim,
                            sample_temp,
                            &mut rng,
                        )?;
                        return Ok(state.action_to_json(chosen));
                    }
                    let num_players = state.num_players();
                    let batch_plan_ref = batch_plan.as_ref().map(|(k, p)| (*k, p.as_ref()));
                    let mut infer_err: Option<String> = None;
                    let chosen = run_determinized_gumbel_mcts(
                        state.as_ref(),
                        cfg,
                        num_det,
                        &mut rng,
                        |obs_flat, bsz| {
                            let allow_par = pool_probe.has_spare_capacity();
                            match Self::eval_batch_mode(
                                &plan,
                                batch_plan_ref,
                                obs_flat,
                                bsz,
                                obs_dim,
                                action_dim,
                                num_players,
                                allow_par,
                            ) {
                                Ok(pair) => pair,
                                Err(e) => {
                                    infer_err.get_or_insert(e);
                                    (vec![0.0; bsz * action_dim], vec![0.0; bsz * MAX_SEATS])
                                }
                            }
                        },
                    );
                    match infer_err {
                        Some(err) => Err(err),
                        None => Ok(state.action_to_json(chosen)),
                    }
                })
                .await;

            match res {
                Ok(Ok(action_json)) => BotDecision::plain(action_json),
                Ok(Err(err)) => BotDecision::fallback(
                    &ctx,
                    Some(format!("{} encountered inference error; used fallback move.", ctx.bot_name)),
                    format!("ONNX bot '{}' inference failed ({err}); falling back to HeuristicBot", self.model_name),
                ),
                Err(err) => BotDecision::fallback(
                    &ctx,
                    Some(format!("{} compute task failed; used fallback move.", ctx.bot_name)),
                    format!("ONNX bot '{}' compute error ({err}); falling back to HeuristicBot", self.model_name),
                ),
            }
        })
    }
}

pub(super) fn read_onnx_meta(onnx_path: &Path) -> OnnxModelMeta {
    // Sibling `<stem>.meta.json` alongside `<stem>.onnx` inside `models/<game>/`.
    std::fs::read_to_string(onnx_path.with_extension("meta.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}
