//! Thin PyO3 + NumPy glue exposing `boardgame-engine`'s generic Gumbel AlphaZero and
//! R-NaD self-play/eval runners bound to registered games (`splendor`, `holdem`).
//!
//! Layout mirrors `crates/engine` and `crates/games`:
//! - `gumbel_pool.rs`: generic Gumbel AlphaZero self-play / eval PyO3 pool bindings.
//! - `rnad_pool.rs`: generic DeepMind R-NaD rollout / eval PyO3 pool bindings.
//! - `splendor.rs` / `holdem.rs`: per-game specs, constants, and `register(m)` hooks.

mod gumbel_pool;
mod holdem;
mod rnad_pool;
mod splendor;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use half::f16;
use numpy::{PyReadonlyArray2, PyReadwriteArray2};
use pyo3::prelude::*;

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

#[pymodule]
fn boardgame_engine_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    splendor::register(m)?;
    holdem::register(m)?;
    Ok(())
}
