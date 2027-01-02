//! Game-agnostic PyO3 + NumPy adapters for `boardgame-engine`'s Gumbel AlphaZero runners
//! (`GumbelSelfPlayEngine<G>` and `BatchedEvalEngine<G>`).

use boardgame_engine::{
    BatchedEvalEngine, FloatElem, GumbelSelfPlayEngine, MAX_SEATS, SelfPlayBatch, TrainingGame,
};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{FloatArray2Mut, FloatArray2Ro};

pub(crate) type SelfPlayStepTuple<'py> = (
    Bound<'py, PyArray2<f32>>,  // obs [M, OBS_DIM]
    Bound<'py, PyArray2<bool>>, // mask [M, ACTION_DIM]
    Bound<'py, PyArray2<f32>>,  // pi [M, ACTION_DIM]
    Bound<'py, PyArray2<f32>>,  // val [M, MAX_SEATS]
    Bound<'py, PyArray2<f32>>,  // aux [M, AUX_DIM]
    usize,                      // completed_games
    u64,                        // completed_rounds_sum
);

pub(crate) type EvalPendingBatchTuple<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<bool>>,
);

pub(crate) type EvalSummaryTuple = (f64, f64, f64, f64, f64, f64, usize);

fn batch_to_py<'py, G: TrainingGame>(
    py: Python<'py>,
    batch: SelfPlayBatch,
) -> SelfPlayStepTuple<'py> {
    let m = batch.num_samples;
    (
        Array2::from_shape_vec((m, G::OBS_DIM), batch.obs).unwrap().into_pyarray(py),
        Array2::from_shape_vec((m, G::ACTION_DIM), batch.mask).unwrap().into_pyarray(py),
        Array2::from_shape_vec((m, G::ACTION_DIM), batch.pi).unwrap().into_pyarray(py),
        Array2::from_shape_vec((m, MAX_SEATS), batch.val).unwrap().into_pyarray(py),
        Array2::from_shape_vec((m, G::AUX_DIM), batch.aux).unwrap().into_pyarray(py),
        batch.completed_games,
        batch.completed_rounds_sum,
    )
}

fn write_obs_typed<G: TrainingGame, T: FloatElem + Element>(
    inner: &GumbelSelfPlayEngine<G>,
    py: Python<'_>,
    mut out_obs: PyReadwriteArray2<'_, T>,
) -> PyResult<()>
where
    G::State: Sync,
{
    let expected = [inner.num_envs(), G::OBS_DIM];
    if out_obs.shape() != expected {
        return Err(PyValueError::new_err(format!(
            "expected out_obs {expected:?}, got {:?}",
            out_obs.shape()
        )));
    }
    let dst = out_obs.as_slice_mut()?;
    py.allow_threads(|| inner.write_current_obs_into(dst))
        .map_err(PyValueError::new_err)
}

pub(crate) fn write_current_obs_into<G: TrainingGame>(
    inner: &GumbelSelfPlayEngine<G>,
    py: Python<'_>,
    out_obs: FloatArray2Mut<'_>,
) -> PyResult<()>
where
    G::State: Sync,
{
    match out_obs {
        FloatArray2Mut::F32(arr) => write_obs_typed(inner, py, arr),
        FloatArray2Mut::F16(arr) => write_obs_typed(inner, py, arr),
    }
}

fn step_packed_typed<'py, G: TrainingGame, T: FloatElem + Element>(
    inner: &mut GumbelSelfPlayEngine<G>,
    py: Python<'py>,
    eval_packed: PyReadonlyArray2<'py, T>,
    mut next_obs_out: PyReadwriteArray2<'py, T>,
) -> PyResult<SelfPlayBatch> {
    let n = inner.num_envs();
    let exp_eval = [n, G::ACTION_DIM + MAX_SEATS];
    let exp_obs = [n, G::OBS_DIM];
    if eval_packed.shape() != exp_eval || next_obs_out.shape() != exp_obs {
        return Err(PyValueError::new_err(format!(
            "expected eval_packed {exp_eval:?} and next_obs_out {exp_obs:?}, got {:?} and {:?}",
            eval_packed.shape(),
            next_obs_out.shape()
        )));
    }
    let eval_slice = eval_packed.as_slice()?;
    let obs_dst = next_obs_out.as_slice_mut()?;
    py.allow_threads(|| inner.step_packed_into(eval_slice, obs_dst))
        .map_err(PyValueError::new_err)
}

pub(crate) fn step_packed_into<'py, G: TrainingGame>(
    inner: &mut GumbelSelfPlayEngine<G>,
    py: Python<'py>,
    eval_packed: FloatArray2Ro<'py>,
    next_obs_out: FloatArray2Mut<'py>,
) -> PyResult<SelfPlayStepTuple<'py>> {
    let batch = match (eval_packed, next_obs_out) {
        (FloatArray2Ro::F32(ev), FloatArray2Mut::F32(obs)) => {
            step_packed_typed(inner, py, ev, obs)?
        }
        (FloatArray2Ro::F16(ev), FloatArray2Mut::F16(obs)) => {
            step_packed_typed(inner, py, ev, obs)?
        }
        _ => {
            return Err(PyValueError::new_err(
                "eval_packed and next_obs_out must share the same dtype (both float32 or both float16)",
            ));
        }
    };
    Ok(batch_to_py::<G>(py, batch))
}

pub(crate) fn step<'py, G: TrainingGame>(
    inner: &mut GumbelSelfPlayEngine<G>,
    py: Python<'py>,
    logits: PyReadonlyArray2<'py, f32>,
    values: PyReadonlyArray2<'py, f32>,
) -> PyResult<SelfPlayStepTuple<'py>> {
    let n = inner.num_envs();
    if logits.shape() != [n, G::ACTION_DIM] || values.shape() != [n, MAX_SEATS] {
        return Err(PyValueError::new_err(format!(
            "expected logits [{n}, {}] and values [{n}, {MAX_SEATS}], got {:?} and {:?}",
            G::ACTION_DIM,
            logits.shape(),
            values.shape()
        )));
    }
    let (l_slice, v_slice) = (logits.as_slice()?, values.as_slice()?);
    let batch = py
        .allow_threads(|| inner.step(l_slice, v_slice))
        .map_err(PyValueError::new_err)?;
    Ok(batch_to_py::<G>(py, batch))
}

pub(crate) fn apply_eval<'py, G: TrainingGame>(
    inner: &mut BatchedEvalEngine<G>,
    py: Python<'py>,
    logits: PyReadonlyArray2<'py, f32>,
    values: PyReadonlyArray2<'py, f32>,
) -> PyResult<bool> {
    let m = inner.pending_count();
    if m == 0 {
        return Ok(true);
    }
    if logits.shape() != [m, G::ACTION_DIM] || values.shape() != [m, MAX_SEATS] {
        return Err(PyValueError::new_err(format!(
            "expected logits [{m}, {}] and values [{m}, {MAX_SEATS}]",
            G::ACTION_DIM
        )));
    }
    let (l_slice, v_slice) = (logits.as_slice()?, values.as_slice()?);
    py.allow_threads(|| inner.apply_eval(l_slice, v_slice))
        .map_err(PyValueError::new_err)
}

pub(crate) fn apply_eval_packed<'py, G: TrainingGame>(
    inner: &mut BatchedEvalEngine<G>,
    py: Python<'py>,
    eval_packed: PyReadonlyArray2<'py, f32>,
) -> PyResult<bool> {
    let m = inner.pending_count();
    if m == 0 {
        return Ok(true);
    }
    let eval_cols = G::ACTION_DIM + MAX_SEATS;
    if eval_packed.shape() != [m, eval_cols] {
        return Err(PyValueError::new_err(format!(
            "expected eval_packed [{m}, {eval_cols}], got {:?}",
            eval_packed.shape()
        )));
    }
    let slice = eval_packed.as_slice()?;
    py.allow_threads(|| inner.apply_eval_packed(slice))
        .map_err(PyValueError::new_err)
}

pub(crate) fn eval_pending_batch<'py, G: TrainingGame>(
    inner: &BatchedEvalEngine<G>,
    py: Python<'py>,
) -> EvalPendingBatchTuple<'py> {
    let m = inner.pending_count();
    let (obs, is_hero) = inner.pending_batch();
    (
        Array2::from_shape_vec((m, G::OBS_DIM), obs).unwrap().into_pyarray(py),
        Array1::from_vec(is_hero).into_pyarray(py),
    )
}

/// Bind a concrete [`TrainingGame`] to Python Gumbel self-play, eval, and builtin benchmark APIs.
macro_rules! define_gumbel_pools {
    (
        game = $game:ty,
        selfplay = $selfplay:ident,
        eval = $eval:ident,
        benchmark = $bench:ident $(,)?
    ) => {
        #[::pyo3::pyclass]
        pub struct $selfplay {
            inner: ::boardgame_engine::GumbelSelfPlayEngine<$game>,
        }

        #[::pyo3::pymethods]
        impl $selfplay {
            #[new]
            #[pyo3(signature = (num_envs=128, num_players=2, num_sims=16, max_considered=8, c_visit=50.0, c_scale=0.1, color_augment=true, seed=42, gumbel_decay_round=None, gumbel_late_scale=1.0))]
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
                gumbel_decay_round: Option<u32>,
                gumbel_late_scale: f32,
            ) -> ::pyo3::PyResult<Self> {
                let cfg = ::boardgame_engine::GumbelConfig {
                    num_sims,
                    max_considered,
                    c_visit,
                    c_scale,
                    add_gumbel: true,
                    gumbel_decay_round,
                    gumbel_late_scale,
                };
                let inner = ::boardgame_engine::GumbelSelfPlayEngine::<$game>::new(
                    num_envs,
                    num_players,
                    cfg,
                    color_augment,
                    seed,
                )
                .map_err(::pyo3::exceptions::PyValueError::new_err)?;
                Ok(Self { inner })
            }

            fn current_obs<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::Bound<'py, ::numpy::PyArray2<f32>> {
                use ::boardgame_engine::TrainingGame as _;
                use ::numpy::IntoPyArray as _;
                let flat = py.allow_threads(|| self.inner.current_obs_flat());
                ::numpy::ndarray::Array2::from_shape_vec(
                    (self.inner.num_envs(), <$game>::OBS_DIM),
                    flat,
                )
                .unwrap()
                .into_pyarray(py)
            }

            fn write_current_obs_into(
                &self,
                py: ::pyo3::Python<'_>,
                out_obs: $crate::FloatArray2Mut<'_>,
            ) -> ::pyo3::PyResult<()> {
                $crate::gumbel_pool::write_current_obs_into(&self.inner, py, out_obs)
            }

            fn step_packed_into<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                eval_packed: $crate::FloatArray2Ro<'py>,
                next_obs_out: $crate::FloatArray2Mut<'py>,
            ) -> ::pyo3::PyResult<$crate::gumbel_pool::SelfPlayStepTuple<'py>> {
                $crate::gumbel_pool::step_packed_into(&mut self.inner, py, eval_packed, next_obs_out)
            }

            fn step<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                logits: ::numpy::PyReadonlyArray2<'py, f32>,
                values: ::numpy::PyReadonlyArray2<'py, f32>,
            ) -> ::pyo3::PyResult<$crate::gumbel_pool::SelfPlayStepTuple<'py>> {
                $crate::gumbel_pool::step(&mut self.inner, py, logits, values)
            }
        }

        #[::pyo3::pyclass]
        pub struct $eval {
            inner: ::boardgame_engine::BatchedEvalEngine<$game>,
        }

        #[::pyo3::pymethods]
        impl $eval {
            #[new]
            #[pyo3(signature = (num_deals=50, num_players=2, opponent="strong", hero_sims=0, opp_sims=0, seed=10000))]
            fn new(
                num_deals: usize,
                num_players: usize,
                opponent: &str,
                hero_sims: usize,
                opp_sims: usize,
                seed: u64,
            ) -> ::pyo3::PyResult<Self> {
                let inner = ::boardgame_engine::BatchedEvalEngine::<$game>::new(
                    num_deals,
                    num_players,
                    opponent,
                    hero_sims,
                    opp_sims,
                    seed,
                )
                .map_err(::pyo3::exceptions::PyValueError::new_err)?;
                Ok(Self { inner })
            }

            fn is_done(&self) -> bool {
                self.inner.is_done()
            }

            fn pending_batch<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> $crate::gumbel_pool::EvalPendingBatchTuple<'py> {
                $crate::gumbel_pool::eval_pending_batch(&self.inner, py)
            }

            fn apply_eval<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                logits: ::numpy::PyReadonlyArray2<'py, f32>,
                values: ::numpy::PyReadonlyArray2<'py, f32>,
            ) -> ::pyo3::PyResult<bool> {
                $crate::gumbel_pool::apply_eval(&mut self.inner, py, logits, values)
            }

            fn apply_eval_packed<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                eval_packed: ::numpy::PyReadonlyArray2<'py, f32>,
            ) -> ::pyo3::PyResult<bool> {
                $crate::gumbel_pool::apply_eval_packed(&mut self.inner, py, eval_packed)
            }

            fn summary(&self) -> $crate::gumbel_pool::EvalSummaryTuple {
                let s = self.inner.summary();
                (
                    s.win_rate,
                    s.draw_rate,
                    s.avg_rounds,
                    s.avg_win_rounds,
                    s.value_mse,
                    s.value_brier,
                    s.total_games,
                )
            }
        }

        #[::pyo3::pyfunction]
        #[pyo3(signature = (bot_a="heuristic_mcts", bot_b="strong", num_deals=40, num_players=2, seed=7))]
        pub fn $bench(
            py: ::pyo3::Python<'_>,
            bot_a: &str,
            bot_b: &str,
            num_deals: usize,
            num_players: usize,
            seed: u64,
        ) -> ::pyo3::PyResult<(f32, f32, f32)> {
            py.allow_threads(|| {
                ::boardgame_engine::benchmark_builtins::<$game>(
                    bot_a,
                    bot_b,
                    num_deals,
                    num_players,
                    seed,
                )
            })
            .map_err(::pyo3::exceptions::PyValueError::new_err)
        }
    };
}

pub(crate) use define_gumbel_pools;
