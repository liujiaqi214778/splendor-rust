//! Thin PyO3 + NumPy glue exposing `boardgame-engine`'s generic R-NaD rollout and
//! Duplicate-Deal evaluator bound to `HoldemRnadGame` (2–10 players).

use boardgame_engine::{RnadEvalEngine, RnadGame, RnadRolloutEngine};
use boardgame_holdem::training::HoldemRnadGame;
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type H = HoldemRnadGame;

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
