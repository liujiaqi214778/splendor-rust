//! Thin PyO3 + NumPy glue exposing `boardgame-engine`'s generic Gumbel AlphaZero and
//! R-NaD self-play/eval runners bound to registered games (Splendor & Texas Hold'em).
//!
//! All game rules, encoders, MCTS/R-NaD algorithms, and Rayon parallelism live in `crates/engine`
//! and `crates/games/*`.

mod holdem;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use boardgame_splendor::training::SplendorTrainingGame;
use boardgame_splendor::{SPLENDOR_SPEC, SplendorSpec as RustSplendorSpec};
use boardgame_engine::{
    BatchedEvalEngine, FloatElem, GumbelConfig, GumbelSelfPlayEngine, MAX_SEATS, SelfPlayBatch,
    TrainingGame,
    benchmark_builtins as engine_benchmark_builtins,
};
use half::f16;
use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type G = SplendorTrainingGame;

/// Dynamic-dtype read-only 2D NumPy view (`float32` or native `float16`) for zero-copy FFI dispatch.
#[derive(FromPyObject)]
pub(crate) enum FloatArray2Ro<'py> {
    F32(PyReadonlyArray2<'py, f32>),
    F16(PyReadonlyArray2<'py, f16>),
}

/// Dynamic-dtype read-write 2D NumPy view (`float32` or native `float16`) for zero-copy FFI writes.
#[derive(FromPyObject)]
pub(crate) enum FloatArray2Mut<'py> {
    F32(PyReadwriteArray2<'py, f32>),
    F16(PyReadwriteArray2<'py, f16>),
}

fn selfplay_batch_to_py<'py>(py: Python<'py>, batch: SelfPlayBatch) -> SelfPlayStepTuple<'py> {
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

type SelfPlayStepTuple<'py> = (
    Bound<'py, PyArray2<f32>>,  // obs [M, OBS_DIM]
    Bound<'py, PyArray2<bool>>, // mask [M, ACTION_DIM]
    Bound<'py, PyArray2<f32>>,  // pi [M, ACTION_DIM]
    Bound<'py, PyArray2<f32>>,  // val [M, MAX_SEATS]
    Bound<'py, PyArray2<f32>>,  // aux [M, AUX_DIM]
    usize,                      // completed_games
    u64,                        // completed_rounds_sum
);

/// Generic over the buffer dtype (`f32` or `f16`): validates the shape, then writes the current
/// observations into the caller's buffer. Shared by both `FloatArray2Mut` variants.
fn write_current_obs_into_typed<T: FloatElem + numpy::Element>(
    py: Python<'_>,
    inner: &GumbelSelfPlayEngine<G>,
    mut arr: PyReadwriteArray2<'_, T>,
) -> PyResult<()> {
    let expected = [inner.num_envs(), G::OBS_DIM];
    if arr.shape() != expected {
        return Err(PyValueError::new_err(format!(
            "expected out_obs {expected:?}, got {:?}",
            arr.shape()
        )));
    }
    let dst = arr.as_slice_mut()?;
    py.allow_threads(|| inner.write_current_obs_into(dst))
        .map_err(PyValueError::new_err)
}

/// Generic over the buffer dtype (`f32` or `f16`): validates both shapes, then runs the fused
/// step + next-obs write. Shared by both matching-dtype (`FloatArray2Ro`, `FloatArray2Mut`) arms.
fn step_packed_into_typed<T: FloatElem + numpy::Element>(
    py: Python<'_>,
    inner: &mut GumbelSelfPlayEngine<G>,
    ev: PyReadonlyArray2<'_, T>,
    mut obs: PyReadwriteArray2<'_, T>,
) -> PyResult<SelfPlayBatch> {
    let n = inner.num_envs();
    let exp_eval = [n, G::ACTION_DIM + MAX_SEATS];
    let exp_obs = [n, G::OBS_DIM];
    if ev.shape() != exp_eval || obs.shape() != exp_obs {
        return Err(PyValueError::new_err(format!(
            "expected eval_packed {exp_eval:?} and next_obs_out {exp_obs:?}, got {:?} and {:?}",
            ev.shape(),
            obs.shape()
        )));
    }
    let eval_slice = ev.as_slice()?;
    let obs_dst = obs.as_slice_mut()?;
    py.allow_threads(|| inner.step_packed_into(eval_slice, obs_dst))
        .map_err(PyValueError::new_err)
}

#[pyclass]
struct GumbelSelfPlayPool {
    inner: GumbelSelfPlayEngine<G>,
}

#[pymethods]
impl GumbelSelfPlayPool {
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
    ) -> PyResult<Self> {
        let cfg = GumbelConfig {
            num_sims,
            max_considered,
            c_visit,
            c_scale,
            add_gumbel: true,
            gumbel_decay_round,
            gumbel_late_scale,
        };
        let inner = GumbelSelfPlayEngine::<G>::new(num_envs, num_players, cfg, color_augment, seed)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn current_obs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let n = self.inner.num_envs();
        let flat = py.allow_threads(|| self.inner.current_obs_flat());
        Array2::from_shape_vec((n, G::OBS_DIM), flat).unwrap().into_pyarray(py)
    }

    /// Write current observations directly into a caller-allocated `[N, OBS_DIM]` buffer
    /// (`float32` or native `float16` NumPy/Torch view, zero intermediate copies).
    fn write_current_obs_into(
        &self,
        py: Python<'_>,
        out_obs: FloatArray2Mut<'_>,
    ) -> PyResult<()> {
        match out_obs {
            FloatArray2Mut::F32(arr) => {
                write_current_obs_into_typed(py, &self.inner, arr)
            }
            FloatArray2Mut::F16(arr) => {
                write_current_obs_into_typed(py, &self.inner, arr)
            }
        }
    }

    /// Fused step using a single packed `[N, ACTION_DIM + MAX_SEATS]` eval array and writing
    /// the next `[N, OBS_DIM]` observations directly into `next_obs_out` (`float32` or `float16`).
    fn step_packed_into<'py>(
        &mut self,
        py: Python<'py>,
        eval_packed: FloatArray2Ro<'py>,
        next_obs_out: FloatArray2Mut<'py>,
    ) -> PyResult<SelfPlayStepTuple<'py>> {
        let batch = match (eval_packed, next_obs_out) {
            (FloatArray2Ro::F32(ev), FloatArray2Mut::F32(obs)) => {
                step_packed_into_typed(py, &mut self.inner, ev, obs)?
            }
            (FloatArray2Ro::F16(ev), FloatArray2Mut::F16(obs)) => {
                step_packed_into_typed(py, &mut self.inner, ev, obs)?
            }
            _ => {
                return Err(PyValueError::new_err(
                    "eval_packed and next_obs_out must share the same dtype (both float32 or both float16)",
                ));
            }
        };
        Ok(selfplay_batch_to_py(py, batch))
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        logits: PyReadonlyArray2<'py, f32>,
        values: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<SelfPlayStepTuple<'py>> {
        let n = self.inner.num_envs();
        if logits.shape() != [n, G::ACTION_DIM] || values.shape() != [n, MAX_SEATS] {
            return Err(PyValueError::new_err(format!(
                "expected logits [{n}, {}] and values [{n}, {MAX_SEATS}], got {:?} and {:?}",
                G::ACTION_DIM,
                logits.shape(),
                values.shape()
            )));
        }
        let l_slice = logits.as_slice()?;
        let v_slice = values.as_slice()?;
        let batch = py
            .allow_threads(|| self.inner.step(l_slice, v_slice))
            .map_err(PyValueError::new_err)?;

        let m = batch.num_samples;
        Ok((
            Array2::from_shape_vec((m, G::OBS_DIM), batch.obs).unwrap().into_pyarray(py),
            Array2::from_shape_vec((m, G::ACTION_DIM), batch.mask).unwrap().into_pyarray(py),
            Array2::from_shape_vec((m, G::ACTION_DIM), batch.pi).unwrap().into_pyarray(py),
            Array2::from_shape_vec((m, MAX_SEATS), batch.val).unwrap().into_pyarray(py),
            Array2::from_shape_vec((m, G::AUX_DIM), batch.aux).unwrap().into_pyarray(py),
            batch.completed_games,
            batch.completed_rounds_sum,
        ))
    }
}

#[pyclass]
struct BatchedEvalPool {
    inner: BatchedEvalEngine<G>,
}

#[pymethods]
impl BatchedEvalPool {
    #[new]
    #[pyo3(signature = (num_deals=50, num_players=2, opponent="strong", hero_sims=0, opp_sims=0, seed=10000))]
    fn new(
        num_deals: usize,
        num_players: usize,
        opponent: &str,
        hero_sims: usize,
        opp_sims: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = BatchedEvalEngine::<G>::new(num_deals, num_players, opponent, hero_sims, opp_sims, seed)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn pending_batch<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>) {
        let m = self.inner.pending_count();
        let (obs, is_hero) = self.inner.pending_batch();
        (
            Array2::from_shape_vec((m, G::OBS_DIM), obs).unwrap().into_pyarray(py),
            Array1::from_vec(is_hero).into_pyarray(py),
        )
    }

    fn apply_eval<'py>(
        &mut self,
        py: Python<'py>,
        logits: PyReadonlyArray2<'py, f32>,
        values: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<bool> {
        let m = self.inner.pending_count();
        if m == 0 {
            return Ok(true);
        }
        if logits.shape() != [m, G::ACTION_DIM] || values.shape() != [m, MAX_SEATS] {
            return Err(PyValueError::new_err(format!(
                "expected logits [{m}, {}] and values [{m}, {MAX_SEATS}]",
                G::ACTION_DIM
            )));
        }
        let l_slice = logits.as_slice()?;
        let v_slice = values.as_slice()?;
        py.allow_threads(|| self.inner.apply_eval(l_slice, v_slice))
            .map_err(PyValueError::new_err)
    }

    /// Fused evaluation step consuming a single `[M, ACTION_DIM + MAX_SEATS]` packed array.
    fn apply_eval_packed<'py>(
        &mut self,
        py: Python<'py>,
        eval_packed: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<bool> {
        let m = self.inner.pending_count();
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
        py.allow_threads(|| self.inner.apply_eval_packed(slice))
            .map_err(PyValueError::new_err)
    }

    fn summary(&self) -> (f64, f64, f64, f64, f64, f64, usize) {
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

#[pyfunction]
#[pyo3(signature = (bot_a="heuristic_mcts", bot_b="strong", num_deals=40, num_players=2, seed=7))]
fn benchmark_builtins(
    py: Python<'_>,
    bot_a: &str,
    bot_b: &str,
    num_deals: usize,
    num_players: usize,
    seed: u64,
) -> PyResult<(f32, f32, f32)> {
    py.allow_threads(|| engine_benchmark_builtins::<G>(bot_a, bot_b, num_deals, num_players, seed))
        .map_err(PyValueError::new_err)
}

#[pyclass(name = "SplendorSpec", frozen, get_all)]
#[derive(Debug, Clone)]
struct PySplendorSpec {
    obs_dim: usize,
    action_dim: usize,
    value_dim: usize,
    aux_dim: usize,
    num_colors: usize,
    num_tiers: usize,
    board_slots_per_tier: usize,
    max_reserved: usize,
    max_nobles_board: usize,
    max_players: usize,
    global_dim: usize,
    card_dim: usize,
    noble_dim: usize,
    self_summary_dim: usize,
    opp_summary_dim: usize,
    opp_reserved_dim: usize,
    color_feature_starts: Vec<usize>,
    triples: Vec<(usize, usize, usize)>,
    pairs: Vec<(usize, usize)>,
}

impl From<RustSplendorSpec> for PySplendorSpec {
    fn from(s: RustSplendorSpec) -> Self {
        Self {
            obs_dim: s.obs_dim,
            action_dim: s.action_dim,
            value_dim: s.value_dim,
            aux_dim: s.aux_dim,
            num_colors: s.num_colors,
            num_tiers: s.num_tiers,
            board_slots_per_tier: s.board_slots_per_tier,
            max_reserved: s.max_reserved,
            max_nobles_board: s.max_nobles_board,
            max_players: s.max_players,
            global_dim: s.global_dim,
            card_dim: s.card_dim,
            noble_dim: s.noble_dim,
            self_summary_dim: s.self_summary_dim,
            opp_summary_dim: s.opp_summary_dim,
            opp_reserved_dim: s.opp_reserved_dim,
            color_feature_starts: s.color_feature_starts.to_vec(),
            triples: s.triples.to_vec(),
            pairs: s.pairs.to_vec(),
        }
    }
}

#[pymethods]
impl PySplendorSpec {
    fn __repr__(&self) -> String {
        format!(
            "SplendorSpec(obs_dim={}, action_dim={}, value_dim={}, aux_dim={}, colors={}, tiers={})",
            self.obs_dim, self.action_dim, self.value_dim, self.aux_dim, self.num_colors, self.num_tiers,
        )
    }
}

#[pyfunction]
fn splendor_spec() -> PySplendorSpec {
    PySplendorSpec::from(SPLENDOR_SPEC)
}

#[pymodule]
fn boardgame_engine_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySplendorSpec>()?;
    m.add("SPLENDOR_SPEC", PySplendorSpec::from(SPLENDOR_SPEC))?;
    m.add_function(wrap_pyfunction!(splendor_spec, m)?)?;
    m.add("OBS_DIM", G::OBS_DIM)?;
    m.add("ACTION_DIM", G::ACTION_DIM)?;
    m.add("AUX_DIM", G::AUX_DIM)?;
    m.add("MAX_PLAYERS", G::MAX_PLAYERS)?;
    m.add_class::<GumbelSelfPlayPool>()?;
    m.add_class::<BatchedEvalPool>()?;
    m.add_function(wrap_pyfunction!(benchmark_builtins, m)?)?;
    holdem::register(m)?;
    Ok(())
}
