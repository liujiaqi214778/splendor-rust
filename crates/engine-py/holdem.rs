//! Thin PyO3 + NumPy glue exposing `boardgame-engine`'s generic R-NaD rollout and
//! Duplicate-Deal evaluator bound to `HoldemRnadGame` (2–10 players).

use boardgame_engine::{FloatElem, RnadEpisodeBatch, RnadEvalEngine, RnadGame, RnadRolloutEngine};
use boardgame_holdem::training::HoldemRnadGame;
use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::FloatArray2Mut;

type H = HoldemRnadGame;

fn rnad_batch_to_py<'py>(py: Python<'py>, batch: RnadEpisodeBatch) -> RnadStepTuple<'py> {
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

type RnadStepTuple<'py> = (
    Bound<'py, PyArray2<f32>>,  // obs [M, OBS_DIM]
    Bound<'py, PyArray2<bool>>, // mask [M, ACTION_DIM]
    Bound<'py, PyArray1<i64>>,  // actions [M]
    Bound<'py, PyArray1<f32>>,  // behav_probs [M]
    Bound<'py, PyArray1<i32>>,  // seats [M]
    Bound<'py, PyArray1<i64>>,  // episode_ids [M]
    Bound<'py, PyArray1<f32>>,  // rewards [M] (in BB)
    usize,                      // completed_episodes
);

/// Generic over the obs buffer dtype (`f32` or `f16`): validates the obs shape, then writes
/// the current observations and legal masks into the caller's buffers.
fn write_obs_and_mask_into_typed<T: FloatElem + numpy::Element>(
    py: Python<'_>,
    inner: &RnadRolloutEngine<H>,
    mut obs: PyReadwriteArray2<'_, T>,
    mask_dst: &mut [bool],
) -> PyResult<()> {
    let exp_obs = [inner.num_envs(), H::OBS_DIM];
    if obs.shape() != exp_obs {
        return Err(PyValueError::new_err(format!(
            "expected out_obs {exp_obs:?}, got {:?}",
            obs.shape()
        )));
    }
    let obs_dst = obs.as_slice_mut()?;
    py.allow_threads(|| inner.write_current_obs_and_mask_into(obs_dst, mask_dst))
        .map_err(PyValueError::new_err)
}

/// Generic over the next-obs buffer dtype (`f32` or `f16`): validates the obs shape, then runs
/// the fused step + next-obs/mask write.
fn step_packed_into_typed<T: FloatElem + numpy::Element>(
    py: Python<'_>,
    inner: &mut RnadRolloutEngine<H>,
    ap_slice: &[f32],
    mut obs: PyReadwriteArray2<'_, T>,
    mask_dst: &mut [bool],
) -> PyResult<RnadEpisodeBatch> {
    let exp_obs = [inner.num_envs(), H::OBS_DIM];
    if obs.shape() != exp_obs {
        return Err(PyValueError::new_err(format!(
            "expected next_obs {exp_obs:?}, got {:?}",
            obs.shape()
        )));
    }
    let obs_dst = obs.as_slice_mut()?;
    py.allow_threads(|| inner.step_packed_into(ap_slice, obs_dst, mask_dst))
        .map_err(PyValueError::new_err)
}

#[pyclass]
pub struct HoldemRnadPool {
    inner: RnadRolloutEngine<H>,
}

#[pymethods]
impl HoldemRnadPool {
    #[new]
    #[pyo3(signature = (num_envs=512, num_players=2, seed=42))]
    fn new(num_envs: usize, num_players: usize, seed: u64) -> PyResult<Self> {
        let inner =
            RnadRolloutEngine::<H>::new(num_envs, num_players, seed).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn current_obs_and_mask<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<bool>>) {
        let n = self.inner.num_envs();
        let (obs, mask) = py.allow_threads(|| self.inner.current_obs_and_mask());
        (
            Array2::from_shape_vec((n, H::OBS_DIM), obs).unwrap().into_pyarray(py),
            Array2::from_shape_vec((n, H::ACTION_DIM), mask).unwrap().into_pyarray(py),
        )
    }

    /// Write current observations (`float32` or native `float16`) and legal masks into caller buffers.
    fn write_current_obs_and_mask_into(
        &self,
        py: Python<'_>,
        out_obs: FloatArray2Mut<'_>,
        mut out_mask: PyReadwriteArray2<'_, bool>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        let exp_mask = [n, H::ACTION_DIM];
        if out_mask.shape() != exp_mask {
            return Err(PyValueError::new_err(format!(
                "expected out_mask {exp_mask:?}, got {:?}",
                out_mask.shape()
            )));
        }
        let mask_dst = out_mask.as_slice_mut()?;
        match out_obs {
            FloatArray2Mut::F32(arr) => {
                write_obs_and_mask_into_typed(py, &self.inner, arr, mask_dst)
            }
            FloatArray2Mut::F16(arr) => {
                write_obs_and_mask_into_typed(py, &self.inner, arr, mask_dst)
            }
        }
    }

    /// Fused step + in-place next-obs (`float32` or native `float16`) & mask write.
    fn step_packed_into<'py>(
        &mut self,
        py: Python<'py>,
        action_prob_packed: PyReadonlyArray2<'py, f32>,
        next_obs_out: FloatArray2Mut<'py>,
        mut next_mask_out: PyReadwriteArray2<'py, bool>,
    ) -> PyResult<RnadStepTuple<'py>> {
        let n = self.inner.num_envs();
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
            FloatArray2Mut::F32(arr) => {
                step_packed_into_typed(py, &mut self.inner, ap_slice, arr, mask_dst)?
            }
            FloatArray2Mut::F16(arr) => {
                step_packed_into_typed(py, &mut self.inner, ap_slice, arr, mask_dst)?
            }
        };
        Ok(rnad_batch_to_py(py, batch))
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
        behav_probs: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<RnadStepTuple<'py>> {
        let a_slice = actions.as_slice()?;
        let p_slice = behav_probs.as_slice()?;
        let batch = py
            .allow_threads(|| self.inner.step(a_slice, p_slice))
            .map_err(PyValueError::new_err)?;

        let m = batch.num_steps;
        Ok((
            Array2::from_shape_vec((m, H::OBS_DIM), batch.obs).unwrap().into_pyarray(py),
            Array2::from_shape_vec((m, H::ACTION_DIM), batch.mask).unwrap().into_pyarray(py),
            Array1::from_vec(batch.actions).into_pyarray(py),
            Array1::from_vec(batch.behav_probs).into_pyarray(py),
            Array1::from_vec(batch.seats).into_pyarray(py),
            Array1::from_vec(batch.episode_ids).into_pyarray(py),
            Array1::from_vec(batch.rewards).into_pyarray(py),
            batch.completed_episodes,
        ))
    }
}

#[pyclass]
pub struct HoldemEvalPool {
    inner: RnadEvalEngine<H>,
}

#[pymethods]
impl HoldemEvalPool {
    #[new]
    #[pyo3(signature = (num_deals=200, num_players=2, opponent="heuristic", seed=10000))]
    fn new(num_deals: usize, num_players: usize, opponent: &str, seed: u64) -> PyResult<Self> {
        let inner = RnadEvalEngine::<H>::new(num_deals, num_players, opponent, seed)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn pending_batch<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<bool>>,
    ) {
        let m = self.inner.pending_count();
        let (obs, mask, is_hero) = py.allow_threads(|| self.inner.pending_batch());
        (
            Array2::from_shape_vec((m, H::OBS_DIM), obs).unwrap().into_pyarray(py),
            Array2::from_shape_vec((m, H::ACTION_DIM), mask).unwrap().into_pyarray(py),
            Array1::from_vec(is_hero).into_pyarray(py),
        )
    }

    fn apply_actions<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<bool> {
        let a_slice = actions.as_slice()?;
        py.allow_threads(|| self.inner.apply_actions(a_slice))
            .map_err(PyValueError::new_err)
    }

    fn summary(&self) -> (f64, f64, f64, usize) {
        let s = self.inner.summary();
        (s.mean_reward_bb, s.mbb_per_hand, s.win_rate, s.total_hands)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HOLDEM_OBS_DIM", H::OBS_DIM)?;
    m.add("HOLDEM_ACTION_DIM", H::ACTION_DIM)?;
    m.add("HOLDEM_MAX_PLAYERS", H::MAX_PLAYERS)?;
    m.add_class::<HoldemRnadPool>()?;
    m.add_class::<HoldemEvalPool>()?;
    Ok(())
}
