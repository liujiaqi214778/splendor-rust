//! Texas Hold'em-specific PyO3 bindings (R-NaD rollout/eval pools and constants).

use boardgame_engine::RnadGame;
use boardgame_holdem::training::HoldemRnadGame;
use pyo3::prelude::*;

type H = HoldemRnadGame;

crate::rnad_pool::define_rnad_pools!(
    game = HoldemRnadGame,
    rollout = HoldemRnadPool,
    eval = HoldemEvalPool,
);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HOLDEM_OBS_DIM", H::OBS_DIM)?;
    m.add("HOLDEM_ACTION_DIM", H::ACTION_DIM)?;
    m.add("HOLDEM_MAX_PLAYERS", H::MAX_PLAYERS)?;
    m.add_class::<HoldemRnadPool>()?;
    m.add_class::<HoldemEvalPool>()?;
    Ok(())
}
