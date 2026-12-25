//! Dedicated CPU thread pool API for offloading heavy game computations
//! (e.g. MCTS / Alpha-Beta AI search, simulations) off the Tokio IO runtime.

use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;
use tokio::sync::oneshot;

#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("Failed to initialize compute thread pool: {0}")]
    PoolInit(String),
    #[error("Compute job was cancelled before completion")]
    Cancelled,
    #[error("Compute job timed out after {0:?}")]
    Timeout(Duration),
}

/// Shared, cheaply cloneable handle to an isolated Rayon CPU thread pool.
///
/// Game engines that need heavy CPU work should call `compute.spawn_cpu(...)`
/// or `compute.spawn_cpu_timeout(...)` inside `GameMatch::apply_action`.
/// Fast turn-based games (like Splendor) incur zero overhead when not calling it.
#[derive(Clone)]
pub struct ComputePool {
    pool: Arc<rayon::ThreadPool>,
    num_threads: usize,
}

impl ComputePool {
    /// Build a dedicated compute pool with a fixed number of worker threads.
    pub fn new(num_threads: usize) -> Result<Self, ComputeError> {
        let count = num_threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .thread_name(|idx| format!("game-cpu-{idx}"))
            .build()
            .map_err(|e| ComputeError::PoolInit(e.to_string()))?;
        Ok(Self {
            pool: Arc::new(pool),
            num_threads: count,
        })
    }

    /// Build a compute pool sized to available CPU parallelism (minimum 2).
    pub fn default_sized() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(2);
        Self::new(cpus).expect("failed to build default ComputePool")
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Run a CPU-heavy closure on the dedicated thread pool without blocking Tokio IO.
    pub async fn spawn_cpu<F, R>(&self, job: F) -> Result<R, ComputeError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (tx, rx) = oneshot::channel();
        self.pool.spawn(move || {
            let result = job();
            let _ = tx.send(result);
        });
        rx.await.map_err(|_| ComputeError::Cancelled)
    }

    /// Run a CPU-heavy closure on the dedicated thread pool with a timeout bound.
    pub async fn spawn_cpu_timeout<F, R>(
        &self,
        timeout: Duration,
        job: F,
    ) -> Result<R, ComputeError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        tokio::time::timeout(timeout, self.spawn_cpu(job))
            .await
            .map_err(|_| ComputeError::Timeout(timeout))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_spawn_cpu_offloads_work() {
        let pool = ComputePool::new(2).unwrap();
        let sum: u64 = pool
            .spawn_cpu(|| (1u64..=10_000).sum())
            .await
            .unwrap();
        assert_eq!(sum, 50_005_000);
    }

    #[tokio::test]
    async fn test_spawn_cpu_timeout_triggers() {
        let pool = ComputePool::new(1).unwrap();
        let res = pool
            .spawn_cpu_timeout(Duration::from_millis(20), || {
                std::thread::sleep(Duration::from_millis(120));
                42
            })
            .await;
        assert!(matches!(res, Err(ComputeError::Timeout(_))));
    }
}
