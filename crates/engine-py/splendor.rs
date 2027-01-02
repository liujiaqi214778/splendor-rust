//! Splendor-specific PyO3 bindings (`SplendorSpec`, Gumbel self-play/eval pools, and constants).

use boardgame_engine::TrainingGame;
use boardgame_splendor::training::SplendorTrainingGame;
use boardgame_splendor::{SPLENDOR_SPEC, SplendorSpec as RustSplendorSpec};
use pyo3::prelude::*;

type G = SplendorTrainingGame;

crate::gumbel_pool::define_gumbel_pools!(
    game = SplendorTrainingGame,
    selfplay = GumbelSelfPlayPool,
    eval = BatchedEvalPool,
    benchmark = benchmark_builtins,
);

#[pyclass(name = "SplendorSpec", frozen, get_all)]
#[derive(Debug, Clone)]
pub struct PySplendorSpec {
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
            self.obs_dim,
            self.action_dim,
            self.value_dim,
            self.aux_dim,
            self.num_colors,
            self.num_tiers,
        )
    }
}

#[pyfunction]
fn splendor_spec() -> PySplendorSpec {
    PySplendorSpec::from(SPLENDOR_SPEC)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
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
    Ok(())
}
