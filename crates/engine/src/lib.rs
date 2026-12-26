//! Pure, IO-free board game rules engine with dedicated CPU offload pool.

pub mod base;
pub mod compute;
pub mod registry;
pub mod splendor;

pub use base::{DomainEvent, GameFactory, GameMatch, LegalAction, RuleError};
pub use compute::{ComputeError, ComputePool};
pub use registry::GameRegistry;
