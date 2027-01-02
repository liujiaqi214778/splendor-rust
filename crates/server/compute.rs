//! Dedicated CPU thread pool API for offloading heavy game computations
//! (e.g. MCTS / Alpha-Beta AI search, simulations) off the Tokio IO runtime.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use thiserror::Error;
use tokio::sync::{Semaphore, oneshot};

#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("Failed to initialize compute thread pool: {0}")]
    PoolInit(String),
    #[error("Compute job was cancelled before completion")]
    Cancelled,
    #[error("Compute job timed out after {0:?}")]
    Timeout(Duration),
}

/// Partition total CPU cores between Tokio IO workers and Rayon compute workers so
/// `io_threads + cpu_threads <= total_cpus`, avoiding 2xN thread oversubscription.
pub fn default_thread_partition(total_cpus: usize) -> (usize, usize) {
    let total = total_cpus.max(2);
    let io_threads = (total / 4).clamp(1, 4);
    let cpu_threads = total.saturating_sub(io_threads).max(1);
    (io_threads, cpu_threads)
}

struct CounterGuard(Arc<AtomicUsize>);

impl Drop for CounterGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Shared, cheaply cloneable handle to an isolated Rayon CPU thread pool with
/// bounded admission control and cancellation-aware queueing.
///
/// Heavy bot inference / MCTS search calls `compute.spawn_cpu(...)` so Tokio IO
/// workers remain responsive while concurrent bot bursts queue cleanly in an async
/// FIFO semaphore rather than oversubscribing CPU cores.
#[derive(Clone)]
pub struct ComputePool {
    pool: Arc<rayon::ThreadPool>,
    num_threads: usize,
    permits: Arc<Semaphore>,
    active_jobs: Arc<AtomicUsize>,
    queued_jobs: Arc<AtomicUsize>,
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
            permits: Arc::new(Semaphore::new(count)),
            active_jobs: Arc::new(AtomicUsize::new(0)),
            queued_jobs: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Build a compute pool sized to the CPU share of `default_thread_partition`,
    /// leaving dedicated headroom for Tokio IO workers.
    pub fn default_sized() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let (_io, cpu) = default_thread_partition(cpus);
        Self::new(cpu).expect("failed to build default ComputePool")
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Number of compute jobs currently executing on Rayon worker threads.
    pub fn active_jobs(&self) -> usize {
        self.active_jobs.load(Ordering::Acquire)
    }

    /// Number of compute jobs waiting in the async admission queue.
    pub fn queued_jobs(&self) -> usize {
        self.queued_jobs.load(Ordering::Acquire)
    }

    /// Returns `true` when idle worker threads exist for nested Rayon data-parallelism.
    /// Under full saturation (`active_jobs >= num_threads`), callers should run inner loops
    /// sequentially to avoid nested fork-join contention and cache thrashing.
    #[inline]
    pub fn has_spare_capacity(&self) -> bool {
        self.active_jobs.load(Ordering::Acquire) < self.num_threads
    }

    /// Run a CPU-heavy closure on the dedicated thread pool without blocking Tokio IO.
    ///
    /// Admission is bounded to `num_threads` concurrent top-level jobs; excess callers
    /// wait in an async FIFO semaphore and cancel cleanly without consuming CPU if aborted.
    pub async fn spawn_cpu<F, R>(&self, job: F) -> Result<R, ComputeError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.queued_jobs.fetch_add(1, Ordering::AcqRel);
        let queued_guard = CounterGuard(self.queued_jobs.clone());

        let permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ComputeError::Cancelled)?;
        drop(queued_guard);

        let (tx, rx) = oneshot::channel();
        let active = self.active_jobs.clone();
        self.pool.spawn(move || {
            if tx.is_closed() {
                drop(permit);
                return;
            }
            active.fetch_add(1, Ordering::AcqRel);
            let active_guard = CounterGuard(active);
            let result = job();
            // Release counter & permit BEFORE waking the caller so `active_jobs()` and
            // semaphore capacity are strictly consistent as soon as `spawn_cpu().await` returns.
            drop(active_guard);
            drop(permit);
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
    use std::sync::Barrier;

    #[test]
    fn test_default_thread_partition_avoids_oversubscription() {
        for cpus in [2usize, 4, 6, 8, 10, 12, 16, 32] {
            let (io, cpu) = default_thread_partition(cpus);
            assert!((1..=4).contains(&io));
            assert!(cpu >= 1);
            assert_eq!(io + cpu, cpus);
        }
    }

    #[tokio::test]
    async fn test_spawn_cpu_offloads_work() {
        let pool = ComputePool::new(2).unwrap();
        for _ in 0..200 {
            let sum: u64 = pool
                .spawn_cpu(|| (1u64..=10_000).sum())
                .await
                .unwrap();
            assert_eq!(sum, 50_005_000);
            assert_eq!(pool.active_jobs(), 0);
            assert_eq!(pool.queued_jobs(), 0);
        }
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

    #[tokio::test]
    async fn test_admission_bounds_concurrency_and_aborted_waiters_never_run() {
        let pool = ComputePool::new(2).unwrap();
        let release = Arc::new(Barrier::new(3));
        let ran_aborted = Arc::new(AtomicUsize::new(0));

        // Occupy both permits
        let mut holders = Vec::new();
        for _ in 0..2 {
            let p = pool.clone();
            let b = release.clone();
            holders.push(tokio::spawn(async move {
                p.spawn_cpu(move || {
                    b.wait();
                })
                .await
                .unwrap();
            }));
        }

        // Wait until both jobs are actively executing
        for _ in 0..50 {
            if pool.active_jobs() == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(pool.active_jobs(), 2);
        assert!(!pool.has_spare_capacity());

        // Enqueue a 3rd job and abort it while queued -> must never run on Rayon
        let p3 = pool.clone();
        let ran_c = ran_aborted.clone();
        let queued_task = tokio::spawn(async move {
            let _ = p3
                .spawn_cpu(move || {
                    ran_c.fetch_add(1, Ordering::SeqCst);
                })
                .await;
        });
        for _ in 0..50 {
            if pool.queued_jobs() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(pool.queued_jobs(), 1);
        queued_task.abort();
        let _ = queued_task.await;
        assert_eq!(pool.queued_jobs(), 0);

        // Release the 2 running jobs and verify the aborted waiter never ran
        release.wait();
        for h in holders {
            h.await.unwrap();
        }
        assert_eq!(ran_aborted.load(Ordering::SeqCst), 0);
        assert_eq!(pool.active_jobs(), 0);
        assert!(pool.has_spare_capacity());
    }
}
