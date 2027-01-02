"""Double-buffered Gumbel MCTS self-play runner for Splendor AlphaZero training.

Overlaps Rust Rayon CPU tree expansion with GPU neural forward passes using pre-allocated
CUDA pinned-memory staging buffers and a single fused `[logits | values]` D2H transfer.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.utils import infer_autocast as _infer_autocast
from model import SplendorTransformer
from replay_buffer import ReplayBuffer


@dataclass(frozen=True)
class SelfPlayStats:
    collected: int
    games: int
    rounds: int
    nn_evals: int
    oos_val_mse: float
    elapsed_sec: float


def mark_cudagraph_step(use_cuda_compile: bool) -> None:
    if (
        use_cuda_compile
        and hasattr(torch, "compiler")
        and hasattr(torch.compiler, "cudagraph_mark_step_begin")
    ):
        torch.compiler.cudagraph_mark_step_begin()


class SelfPlayRunner:
    """Double-buffered Gumbel MCTS self-play runner with zero-copy pinned H2D & fused D2H."""

    def __init__(
        self,
        engine_mod,
        *,
        num_envs: int,
        num_players: int,
        num_sims: int,
        max_considered: int,
        seed: int,
        device: torch.device,
        spec=None,
        gumbel_decay_round: int | None = 12,
        gumbel_late_scale: float = 0.25,
    ) -> None:
        spec = spec if spec is not None else engine_mod.SPLENDOR_SPEC
        self.obs_dim = spec.obs_dim
        self.action_dim = spec.action_dim
        self.value_dim = spec.value_dim

        self.num_players = num_players
        self.device = device
        self.use_pinned = device.type == "cuda"
        self.use_dev_buf = device.type != "cpu"

        use_double_buf = num_envs >= 2
        if use_double_buf:
            self.pool_envs = max(1, num_envs // 2)
            total_envs = self.pool_envs * 2
            self.sp_pools = [
                engine_mod.GumbelSelfPlayPool(
                    num_envs=self.pool_envs,
                    num_players=num_players,
                    num_sims=num_sims,
                    max_considered=max_considered,
                    c_visit=50.0,
                    c_scale=0.1,
                    color_augment=True,
                    seed=seed + p_idx * 100_003,
                    gumbel_decay_round=gumbel_decay_round,
                    gumbel_late_scale=gumbel_late_scale,
                )
                for p_idx in range(2)
            ]
            self.envs_tag = f"{total_envs} (2x{self.pool_envs} double-buf)"
        else:
            self.pool_envs = num_envs
            self.sp_pools = [
                engine_mod.GumbelSelfPlayPool(
                    num_envs=num_envs,
                    num_players=num_players,
                    num_sims=num_sims,
                    max_considered=max_considered,
                    c_visit=50.0,
                    c_scale=0.1,
                    color_augment=True,
                    seed=seed,
                    gumbel_decay_round=gumbel_decay_round,
                    gumbel_late_scale=gumbel_late_scale,
                )
            ]
            self.envs_tag = f"{num_envs}"

        # Pre-allocated ping-pong host staging buffers (CUDA pinned RAM; contiguous CPU RAM on MPS/CPU).
        # Rust writes next-step observations directly into `obs_np_views[i]` (zero extra host copies),
        # and GPU writes fused `[logits | values]` into `eval_host[i]` in a single D2H transfer.
        eval_cols = self.action_dim + self.value_dim
        self.obs_host = [
            torch.empty((self.pool_envs, self.obs_dim), dtype=torch.float32, pin_memory=self.use_pinned)
            for _ in self.sp_pools
        ]
        self.obs_np_views = [t.numpy() for t in self.obs_host]
        self.eval_host = [
            torch.empty((self.pool_envs, eval_cols), dtype=torch.float32, pin_memory=self.use_pinned)
            for _ in self.sp_pools
        ]
        self.eval_np_views = [t.numpy() for t in self.eval_host]
        self.obs_dev = (
            torch.empty((self.pool_envs, self.obs_dim), dtype=torch.float32, device=device)
            if self.use_dev_buf
            else None
        )
        self.eval_dev = (
            torch.empty((self.pool_envs, eval_cols), dtype=torch.float32, device=device)
            if self.use_dev_buf
            else None
        )
        self.d2h_events = [torch.cuda.Event() for _ in self.sp_pools] if self.use_pinned else None

        for p_idx, pool in enumerate(self.sp_pools):
            pool.write_current_obs_into(self.obs_np_views[p_idx])

        self._executor = ThreadPoolExecutor(max_workers=1) if use_double_buf else None

    def __enter__(self) -> "SelfPlayRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _step_pool_in_place(self, pool_idx: int):
        return self.sp_pools[pool_idx].step_packed_into(
            self.eval_np_views[pool_idx], self.obs_np_views[pool_idx]
        )

    def _launch_nn_forward_batch(
        self,
        pool_idx: int,
        infer_model: nn.Module,
        use_cuda_compile: bool,
    ) -> None:
        """Zero-copy H2D from pinned `obs_host[pool_idx]` -> GPU forward -> fused single D2H."""
        if self.obs_dev is not None:
            self.obs_dev.copy_(self.obs_host[pool_idx], non_blocking=self.use_pinned)
            obs_t = self.obs_dev
        else:
            obs_t = self.obs_host[pool_idx]

        mark_cudagraph_step(use_cuda_compile)
        with _infer_autocast(self.device):
            logits_t, val_t, _ = infer_model(obs_t)

        if self.eval_dev is not None:
            self.eval_dev[:, : self.action_dim].copy_(logits_t)
            self.eval_dev[:, self.action_dim :].copy_(val_t)
            self.eval_host[pool_idx].copy_(self.eval_dev, non_blocking=self.use_pinned)
            if self.d2h_events is not None:
                self.d2h_events[pool_idx].record()
        else:
            self.eval_host[pool_idx][:, : self.action_dim].copy_(logits_t)
            self.eval_host[pool_idx][:, self.action_dim :].copy_(val_t)

    def _compute_oos_val_mse(
        self,
        model: SplendorTransformer,
        oos_obs_chunks: list[np.ndarray],
        oos_val_chunks: list[np.ndarray],
    ) -> float:
        if not oos_obs_chunks:
            return 0.0
        o_x = torch.from_numpy(np.concatenate(oos_obs_chunks)[:2048]).to(self.device)
        o_y = torch.from_numpy(np.concatenate(oos_val_chunks)[:2048]).to(self.device)
        with _infer_autocast(self.device):
            _, o_pv, _ = model(o_x)
        return F.mse_loss(o_pv.float()[:, : self.num_players], o_y[:, : self.num_players]).item()

    def collect_iteration(
        self,
        model: SplendorTransformer,
        infer_model: nn.Module,
        use_cuda_compile: bool,
        buf: ReplayBuffer,
        target_samples: int,
    ) -> SelfPlayStats:
        """Run batched Gumbel MCTS self-play until at least `target_samples` are pushed to `buf`."""
        t0 = time.perf_counter()
        model.eval()
        collected = 0
        iter_games = 0
        iter_rounds = 0
        iter_nn_evals = 0
        oos_obs_chunks: list[np.ndarray] = []
        oos_val_chunks: list[np.ndarray] = []
        oos_count = 0

        def _ingest(step_res) -> None:
            nonlocal collected, iter_games, iter_rounds, oos_count
            s_obs, s_mask, s_pi, s_val, s_aux, dg, dr = step_res
            if len(s_obs) > 0:
                if oos_count < 2048:
                    oos_obs_chunks.append(s_obs)
                    oos_val_chunks.append(s_val)
                    oos_count += len(s_obs)
                buf.push(s_obs, s_mask, s_pi, s_val, s_aux)
                collected += len(s_obs)
            iter_games += dg
            iter_rounds += dr

        with torch.no_grad():
            if self._executor is not None:
                cur = 0
                in_flight: Future | None = None
                while collected < target_samples:
                    # 1. Enqueue GPU H2D + forward + fused async D2H for pool[cur]
                    self._launch_nn_forward_batch(cur, infer_model, use_cuda_compile)
                    iter_nn_evals += self.pool_envs
                    # 2. While GPU executes pool[cur], collect Rust step + ingest ReplayBuffer for pool[1 - cur]
                    if in_flight is not None:
                        _ingest(in_flight.result())
                    # 3. Single synchronization point before Rust reads `eval_host[cur]`
                    if self.d2h_events is not None:
                        self.d2h_events[cur].synchronize()
                    # 4. Step pool[cur] in Rust on background thread, writing next obs directly into `obs_host[cur]`
                    in_flight = self._executor.submit(self._step_pool_in_place, cur)
                    cur = 1 - cur
                if in_flight is not None:
                    _ingest(in_flight.result())
            else:
                while collected < target_samples:
                    self._launch_nn_forward_batch(0, infer_model, use_cuda_compile)
                    iter_nn_evals += self.pool_envs
                    if self.d2h_events is not None:
                        self.d2h_events[0].synchronize()
                    _ingest(self._step_pool_in_place(0))

            oos_v_mse = self._compute_oos_val_mse(model, oos_obs_chunks, oos_val_chunks)

        return SelfPlayStats(
            collected=collected,
            games=iter_games,
            rounds=iter_rounds,
            nn_evals=iter_nn_evals,
            oos_val_mse=oos_v_mse,
            elapsed_sec=time.perf_counter() - t0,
        )
