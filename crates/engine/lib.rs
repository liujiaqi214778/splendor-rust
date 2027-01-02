//! Pure, synchronous, IO-free board game rules engine, generic Gumbel AlphaZero MCTS,
//! DeepMind R-NaD, and Rayon-parallel batched self-play/eval runners.

pub mod base;
pub mod gumbel_mcts;
pub mod mcts;
pub mod registry;
pub mod rnad;
pub mod training;

pub use base::{DomainEvent, GameFactory, GameMatch, LegalAction, NeuralState, RuleError};
pub use gumbel_mcts::{
    GumbelConfig, GumbelTree, SearchOutcome, SearchState, run_determinized_gumbel_mcts,
    run_determinized_gumbel_mcts_async,
};
pub use mcts::{LeafValue, MAX_SEATS, relative_seat_values};
pub use registry::GameRegistry;
pub use rnad::{RnadEpisodeBatch, RnadEvalEngine, RnadEvalSummary, RnadGame, RnadRolloutEngine};
pub use training::{
    BatchedEvalEngine, EvalSummary, FloatElem, GumbelSelfPlayEngine, SelfPlayBatch, TrainingGame,
    benchmark_builtins,
};
