//! Pure, IO-free board game rules engine, generic Determinized PUCT MCTS,
//! and dedicated Rayon CPU offload pool.

pub mod base;
pub mod compute;
pub mod mcts;
pub mod registry;
pub mod splendor;

pub use base::{DomainEvent, GameFactory, GameMatch, LegalAction, NeuralState, RuleError};
pub use compute::{ComputeError, ComputePool};
pub use mcts::{LeafValue, MctsConfig, run_determinized_mcts};
pub use registry::GameRegistry;
