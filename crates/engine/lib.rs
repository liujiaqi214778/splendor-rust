//! Pure, IO-free board game rules engine, generic Determinized PUCT & Gumbel MCTS,
//! batched self-play/eval runners, and dedicated Rayon CPU offload pool.

pub mod base;
pub mod compute;
pub mod gumbel_mcts;
pub mod mcts;
pub mod registry;
pub mod rnad;
pub mod training;

pub use base::{DomainEvent, GameFactory, GameMatch, LegalAction, NeuralState, RuleError};
pub use compute::{ComputeError, ComputePool, default_thread_partition};
pub use gumbel_mcts::{
    GumbelConfig, GumbelTree, SearchOutcome, SearchState, run_determinized_gumbel_mcts,
};
pub use mcts::{LeafValue, MAX_SEATS, MctsConfig, relative_seat_values, run_determinized_mcts};
pub use registry::GameRegistry;
pub use rnad::{RnadEpisodeBatch, RnadEvalEngine, RnadEvalSummary, RnadGame, RnadRolloutEngine};
pub use training::{
    BatchedEvalEngine, EvalSummary, GumbelSelfPlayEngine, SelfPlayBatch, TrainingGame,
    benchmark_builtins,
};
