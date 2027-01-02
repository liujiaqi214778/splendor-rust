//! Game-agnostic PyO3 + NumPy adapters for `boardgame-engine`'s DeepMind R-NaD runners
//! (`RnadRolloutEngine<H>` and `RnadEvalEngine<H>`).

use boardgame_engine::{FloatElem, RnadEpisodeBatch, RnadEvalEngine, RnadGame, RnadRolloutEngine};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::FloatArray2Mut;

pub(crate) type RnadStepTuple<'py> = (
    Bound<'py, PyArray2<f32>>,  // obs [M, OBS_DIM]
    Bound<'py, PyArray2<bool>>, // mask [M, ACTION_DIM]
    Bound<'py, PyArray1<i64>>,  // actions [M]
    Bound<'py, PyArray1<f32>>,  // behav_probs [M]
    Bound<'py, PyArray1<i32>>,  // seats [M]
    Bound<'py, PyArray1<i64>>,  // episode_ids [M]
    Bound<'py, PyArray1<f32>>,  // rewards [M]
    usize,                      // completed_episodes
);

pub(crate) type RnadObsMaskTuple<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
);

pub(crate) type RnadPendingBatchTuple<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<bool>>,
);

pub(crate) type RnadEvalSummaryTuple = (f64, f64, f64, usize);

fn batch_to_py<'py, H: RnadGame>(py: Python<'py>, batch: RnadEpisodeBatch) -> RnadStepTuple<'py> {
    let m = batch.num_steps;
    (
        Array2::from_shape_vec((m, H::OBS_DIM), batch.obs).unwrap().into_pyarray(py),
        Array2::from_shape_vec((m, H::ACTION_DIM), batch.mask).unwrap().into_pyarray(py),
        Array1::from_vec(batch.actions).into_pyarray(py),
        Array1::from_vec(batch.behav_probs).into_pyarray(py),
        Array1::from_vec(batch.seats).into_pyarray(py),
        Array1::from_vec(batch.episode_ids).into_pyarray(py),
        Array1::from_vec(batch.rewards).into_pyarray(py),
        batch.completed_episodes,
    )
}

fn write_obs_mask_typed<H: RnadGame, T: FloatElem + Element>(
    inner: &RnadRolloutEngine<H>,
    py: Python<'_>,
    mut out_obs: PyReadwriteArray2<'_, T>,
    mask_dst: &mut [bool],
) -> PyResult<()>
where
    H::State: Sync,
{
    let exp_obs = [inner.num_envs(), H::OBS_DIM];
    if out_obs.shape() != exp_obs {
        return Err(PyValueError::new_err(format!(
            "expected out_obs {exp_obs:?}, got {:?}",
            out_obs.shape()
        )));
    }
    let obs_dst = out_obs.as_slice_mut()?;
    py.allow_threads(|| inner.write_current_obs_and_mask_into(obs_dst, mask_dst))
        .map_err(PyValueError::new_err)
}

pub(crate) fn write_current_obs_and_mask_into<H: RnadGame>(
    inner: &RnadRolloutEngine<H>,
    py: Python<'_>,
    out_obs: FloatArray2Mut<'_>,
    mut out_mask: PyReadwriteArray2<'_, bool>,
) -> PyResult<()>
where
    H::State: Sync,
{
    let exp_mask = [inner.num_envs(), H::ACTION_DIM];
    if out_mask.shape() != exp_mask {
        return Err(PyValueError::new_err(format!(
            "expected out_mask {exp_mask:?}, got {:?}",
            out_mask.shape()
        )));
    }
    let mask_dst = out_mask.as_slice_mut()?;
    match out_obs {
        FloatArray2Mut::F32(arr) => write_obs_mask_typed(inner, py, arr, mask_dst),
        FloatArray2Mut::F16(arr) => write_obs_mask_typed(inner, py, arr, mask_dst),
    }
}

fn step_packed_typed<'py, H: RnadGame, T: FloatElem + Element>(
    inner: &mut RnadRolloutEngine<H>,
    py: Python<'py>,
    ap_slice: &[f32],
    mut next_obs: PyReadwriteArray2<'py, T>,
    mask_dst: &mut [bool],
) -> PyResult<RnadEpisodeBatch> {
    let exp_obs = [inner.num_envs(), H::OBS_DIM];
    if next_obs.shape() != exp_obs {
        return Err(PyValueError::new_err(format!(
            "expected next_obs {exp_obs:?}, got {:?}",
            next_obs.shape()
        )));
    }
    let obs_dst = next_obs.as_slice_mut()?;
    py.allow_threads(|| inner.step_packed_into(ap_slice, obs_dst, mask_dst))
        .map_err(PyValueError::new_err)
}

pub(crate) fn step_packed_into<'py, H: RnadGame>(
    inner: &mut RnadRolloutEngine<H>,
    py: Python<'py>,
    action_prob_packed: PyReadonlyArray2<'py, f32>,
    next_obs_out: FloatArray2Mut<'py>,
    mut next_mask_out: PyReadwriteArray2<'py, bool>,
) -> PyResult<RnadStepTuple<'py>> {
    let n = inner.num_envs();
    let exp_mask = [n, H::ACTION_DIM];
    if action_prob_packed.shape() != [n, 2] || next_mask_out.shape() != exp_mask {
        return Err(PyValueError::new_err(format!(
            "expected action_prob [{n}, 2] and next_mask {exp_mask:?}, got {:?} and {:?}",
            action_prob_packed.shape(),
            next_mask_out.shape()
        )));
    }
    let ap_slice = action_prob_packed.as_slice()?;
    let mask_dst = next_mask_out.as_slice_mut()?;
    let batch = match next_obs_out {
        FloatArray2Mut::F32(arr) => step_packed_typed(inner, py, ap_slice, arr, mask_dst)?,
        FloatArray2Mut::F16(arr) => step_packed_typed(inner, py, ap_slice, arr, mask_dst)?,
    };
    Ok(batch_to_py::<H>(py, batch))
}

pub(crate) fn step<'py, H: RnadGame>(
    inner: &mut RnadRolloutEngine<H>,
    py: Python<'py>,
    actions: PyReadonlyArray1<'py, i64>,
    behav_probs: PyReadonlyArray1<'py, f32>,
) -> PyResult<RnadStepTuple<'py>> {
    let (a_slice, p_slice) = (actions.as_slice()?, behav_probs.as_slice()?);
    let batch = py
        .allow_threads(|| inner.step(a_slice, p_slice))
        .map_err(PyValueError::new_err)?;
    Ok(batch_to_py::<H>(py, batch))
}

pub(crate) fn current_obs_and_mask<'py, H: RnadGame>(
    inner: &RnadRolloutEngine<H>,
    py: Python<'py>,
) -> RnadObsMaskTuple<'py>
where
    H::State: Sync,
{
    let n = inner.num_envs();
    let (obs, mask) = py.allow_threads(|| inner.current_obs_and_mask());
    (
        Array2::from_shape_vec((n, H::OBS_DIM), obs).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, H::ACTION_DIM), mask).unwrap().into_pyarray(py),
    )
}

pub(crate) fn eval_pending_batch<'py, H: RnadGame>(
    inner: &RnadEvalEngine<H>,
    py: Python<'py>,
) -> RnadPendingBatchTuple<'py>
where
    H::State: Sync,
{
    let m = inner.pending_count();
    let (obs, mask, is_hero) = py.allow_threads(|| inner.pending_batch());
    (
        Array2::from_shape_vec((m, H::OBS_DIM), obs).unwrap().into_pyarray(py),
        Array2::from_shape_vec((m, H::ACTION_DIM), mask).unwrap().into_pyarray(py),
        Array1::from_vec(is_hero).into_pyarray(py),
    )
}

/// Bind a concrete [`RnadGame`] to Python R-NaD rollout and Duplicate-Deal eval classes.
macro_rules! define_rnad_pools {
    (
        game = $game:ty,
        rollout = $rollout:ident,
        eval = $eval:ident $(,)?
    ) => {
        #[::pyo3::pyclass]
        pub struct $rollout {
            inner: ::boardgame_engine::RnadRolloutEngine<$game>,
        }

        #[::pyo3::pymethods]
        impl $rollout {
            #[new]
            #[pyo3(signature = (num_envs=512, num_players=2, seed=42))]
            fn new(num_envs: usize, num_players: usize, seed: u64) -> ::pyo3::PyResult<Self> {
                let inner = ::boardgame_engine::RnadRolloutEngine::<$game>::new(
                    num_envs,
                    num_players,
                    seed,
                )
                .map_err(::pyo3::exceptions::PyValueError::new_err)?;
                Ok(Self { inner })
            }

            fn current_obs_and_mask<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> $crate::rnad_pool::RnadObsMaskTuple<'py> {
                $crate::rnad_pool::current_obs_and_mask(&self.inner, py)
            }

            fn write_current_obs_and_mask_into(
                &self,
                py: ::pyo3::Python<'_>,
                out_obs: $crate::FloatArray2Mut<'_>,
                out_mask: ::numpy::PyReadwriteArray2<'_, bool>,
            ) -> ::pyo3::PyResult<()> {
                $crate::rnad_pool::write_current_obs_and_mask_into(
                    &self.inner,
                    py,
                    out_obs,
                    out_mask,
                )
            }

            fn step_packed_into<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                action_prob_packed: ::numpy::PyReadonlyArray2<'py, f32>,
                next_obs_out: $crate::FloatArray2Mut<'py>,
                next_mask_out: ::numpy::PyReadwriteArray2<'py, bool>,
            ) -> ::pyo3::PyResult<$crate::rnad_pool::RnadStepTuple<'py>> {
                $crate::rnad_pool::step_packed_into(
                    &mut self.inner,
                    py,
                    action_prob_packed,
                    next_obs_out,
                    next_mask_out,
                )
            }

            fn step<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                actions: ::numpy::PyReadonlyArray1<'py, i64>,
                behav_probs: ::numpy::PyReadonlyArray1<'py, f32>,
            ) -> ::pyo3::PyResult<$crate::rnad_pool::RnadStepTuple<'py>> {
                $crate::rnad_pool::step(&mut self.inner, py, actions, behav_probs)
            }
        }

        #[::pyo3::pyclass]
        pub struct $eval {
            inner: ::boardgame_engine::RnadEvalEngine<$game>,
        }

        #[::pyo3::pymethods]
        impl $eval {
            #[new]
            #[pyo3(signature = (num_deals=200, num_players=2, opponent="heuristic", seed=10000))]
            fn new(
                num_deals: usize,
                num_players: usize,
                opponent: &str,
                seed: u64,
            ) -> ::pyo3::PyResult<Self> {
                let inner = ::boardgame_engine::RnadEvalEngine::<$game>::new(
                    num_deals,
                    num_players,
                    opponent,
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
            ) -> $crate::rnad_pool::RnadPendingBatchTuple<'py> {
                $crate::rnad_pool::eval_pending_batch(&self.inner, py)
            }

            fn apply_actions<'py>(
                &mut self,
                py: ::pyo3::Python<'py>,
                actions: ::numpy::PyReadonlyArray1<'py, i64>,
            ) -> ::pyo3::PyResult<bool> {
                let a_slice = actions.as_slice()?;
                py.allow_threads(|| self.inner.apply_actions(a_slice))
                    .map_err(::pyo3::exceptions::PyValueError::new_err)
            }

            fn summary(&self) -> $crate::rnad_pool::RnadEvalSummaryTuple {
                let s = self.inner.summary();
                (s.mean_reward_bb, s.mbb_per_hand, s.win_rate, s.total_hands)
            }
        }
    };
}

pub(crate) use define_rnad_pools;
