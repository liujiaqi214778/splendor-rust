"""Double-buffered 3-stream Gumbel MCTS self-play runner for Splendor AlphaZero training.

Eliminates GPU/CPU synchronization bubbles via:
- 3 concurrent CUDA streams (`h2d_stream`, default `compute_stream`, `d2h_stream`) with per-pool
  persistent device buffers and static-address `obs_compute` for CUDA Graph compatibility
- Adaptive enqueue-before-sync scheduling (keeps GPU Tensor Cores fed back-to-back when GPU-bound,
  and restarts Rust CPU workers immediately when CPU-bound)
- Zero-copy FP16 pinned H2D & fused `[logits | values]` FP16 D2H encoded/decoded in Rust Rayon
- End-of-iteration batched `ReplayBuffer.push(...)` (zero mid-loop synchronous H2D stalls)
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

_FP16_LOGIT_CLAMP = 60_000.0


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
    """Double-buffered 3-stream Gumbel MCTS runner with zero-copy FP16 pinned H2D & fused D2H."""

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
        self.use_cuda = device.type == "cuda"
        self.use_pinned = self.use_cuda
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
        else:
            self.pool_envs = num_envs
            total_envs = num_envs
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

        self.use_fp16_xfer = (
            device.type in ("cuda", "mps")
            and hasattr(self.sp_pools[0], "step_packed_into_f16")
            and hasattr(self.sp_pools[0], "write_current_obs_into_f16")
        )
        xfer_dtype = torch.float16 if self.use_fp16_xfer else torch.float32
        xfer_tag = "fp16" if self.use_fp16_xfer else "fp32"
        stream_tag = "+3stream" if self.use_cuda else ""
        if use_double_buf:
            self.envs_tag = f"{total_envs} (2x{self.pool_envs} double-buf, {xfer_tag}{stream_tag})"
        else:
            self.envs_tag = f"{total_envs} ({xfer_tag}{stream_tag})"

        # Pre-allocated ping-pong host staging buffers (CUDA pinned RAM; contiguous CPU RAM on MPS/CPU).
        # Rust writes next-step observations directly into `obs_np_views[i]` (zero extra host copies),
        # and GPU writes fused `[logits | values]` into `eval_host[i]` in a single transfer.
        eval_cols = self.action_dim + self.value_dim
        self.obs_host = [
            torch.empty((self.pool_envs, self.obs_dim), dtype=xfer_dtype, pin_memory=self.use_pinned)
            for _ in self.sp_pools
        ]
        self.eval_host = [
            torch.empty((self.pool_envs, eval_cols), dtype=xfer_dtype, pin_memory=self.use_pinned)
            for _ in self.sp_pools
        ]
        if self.use_fp16_xfer:
            self.obs_np_views = [t.numpy().view(np.uint16) for t in self.obs_host]
            self.eval_np_views = [t.numpy().view(np.uint16) for t in self.eval_host]
        else:
            self.obs_np_views = [t.numpy() for t in self.obs_host]
            self.eval_np_views = [t.numpy() for t in self.eval_host]

        # Per-pool persistent device staging buffers prevent cross-pool hazards when H2D(cur),
        # Forward(other), and D2H(other) overlap on separate CUDA streams. `obs_compute` keeps a
        # fixed float32 device address on the compute stream for static CUDA Graph replay.
        if self.use_dev_buf:
            self.obs_dev: list[torch.Tensor] | None = [
                torch.empty((self.pool_envs, self.obs_dim), dtype=xfer_dtype, device=device)
                for _ in self.sp_pools
            ]
            self.eval_dev: list[torch.Tensor] | None = [
                torch.empty((self.pool_envs, eval_cols), dtype=xfer_dtype, device=device)
                for _ in self.sp_pools
            ]
            self.obs_compute: torch.Tensor | None = torch.empty(
                (self.pool_envs, self.obs_dim), dtype=torch.float32, device=device
            )
        else:
            self.obs_dev = None
            self.eval_dev = None
            self.obs_compute = None

        if self.use_cuda:
            self.h2d_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.d2h_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.h2d_events: list[torch.cuda.Event] | None = [torch.cuda.Event() for _ in self.sp_pools]
            self.fwd_events: list[torch.cuda.Event] | None = [torch.cuda.Event() for _ in self.sp_pools]
            self.d2h_events: list[torch.cuda.Event] | None = [torch.cuda.Event() for _ in self.sp_pools]
        else:
            self.h2d_stream = None
            self.d2h_stream = None
            self.h2d_events = None
            self.fwd_events = None
            self.d2h_events = None

        for p_idx, pool in enumerate(self.sp_pools):
            if self.use_fp16_xfer:
                pool.write_current_obs_into_f16(self.obs_np_views[p_idx])
            else:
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
        if self.use_fp16_xfer:
            return self.sp_pools[pool_idx].step_packed_into_f16(
                self.eval_np_views[pool_idx], self.obs_np_views[pool_idx]
            )
        return self.sp_pools[pool_idx].step_packed_into(
            self.eval_np_views[pool_idx], self.obs_np_views[pool_idx]
        )

    def _is_d2h_ready(self, pool_idx: int) -> bool:
        if self.d2h_events is None:
            return True
        return bool(self.d2h_events[pool_idx].query())

    def _sync_d2h(self, pool_idx: int) -> None:
        if self.d2h_events is not None:
            self.d2h_events[pool_idx].synchronize()

    def _pack_eval_into(self, dst: torch.Tensor, logits_t: torch.Tensor, val_t: torch.Tensor) -> None:
        if self.use_fp16_xfer:
            dst[:, : self.action_dim].copy_(logits_t.clamp(-_FP16_LOGIT_CLAMP, _FP16_LOGIT_CLAMP))
        else:
            dst[:, : self.action_dim].copy_(logits_t)
        dst[:, self.action_dim :].copy_(val_t)

    def _launch_nn_forward_batch(
        self,
        pool_idx: int,
        infer_model: nn.Module,
        use_cuda_compile: bool,
    ) -> None:
        """Enqueue H2D (`h2d_stream`) -> Forward (`compute_stream`) -> Fused D2H (`d2h_stream`)."""
        if self.use_cuda:
            assert self.obs_dev is not None and self.eval_dev is not None and self.obs_compute is not None
            assert self.h2d_stream is not None and self.d2h_stream is not None
            assert self.h2d_events is not None and self.fwd_events is not None and self.d2h_events is not None

            compute_stream = torch.cuda.current_stream(self.device)
            with torch.cuda.stream(self.h2d_stream):
                self.obs_dev[pool_idx].copy_(self.obs_host[pool_idx], non_blocking=True)
                self.h2d_events[pool_idx].record(self.h2d_stream)

            compute_stream.wait_event(self.h2d_events[pool_idx])
            self.obs_compute.copy_(self.obs_dev[pool_idx])
            mark_cudagraph_step(use_cuda_compile)
            with _infer_autocast(self.device):
                logits_t, val_t, _ = infer_model(self.obs_compute)
            self._pack_eval_into(self.eval_dev[pool_idx], logits_t, val_t)
            self.fwd_events[pool_idx].record(compute_stream)

            with torch.cuda.stream(self.d2h_stream):
                self.d2h_stream.wait_event(self.fwd_events[pool_idx])
                self.eval_host[pool_idx].copy_(self.eval_dev[pool_idx], non_blocking=True)
                self.d2h_events[pool_idx].record(self.d2h_stream)
            return

        if self.obs_dev is not None and self.eval_dev is not None and self.obs_compute is not None:
            self.obs_dev[pool_idx].copy_(self.obs_host[pool_idx])
            self.obs_compute.copy_(self.obs_dev[pool_idx])
            with _infer_autocast(self.device):
                logits_t, val_t, _ = infer_model(self.obs_compute)
            self._pack_eval_into(self.eval_dev[pool_idx], logits_t, val_t)
            self.eval_host[pool_idx].copy_(self.eval_dev[pool_idx])
            return

        with _infer_autocast(self.device):
            logits_t, val_t, _ = infer_model(self.obs_host[pool_idx])
        self._pack_eval_into(self.eval_host[pool_idx], logits_t, val_t)

    def _compute_oos_val_mse(
        self,
        model: SplendorTransformer,
        oos_obs: np.ndarray,
        oos_val: np.ndarray,
    ) -> float:
        if len(oos_obs) == 0:
            return 0.0
        o_x = torch.from_numpy(oos_obs).to(self.device)
        o_y = torch.from_numpy(oos_val).to(self.device)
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
        """Run pipelined Gumbel MCTS self-play until at least `target_samples` are collected.

        Completed transitions are buffered in lightweight host lists during the loop and flushed
        into `buf` in a single batched `buf.push(...)` at the end, avoiding per-step VRAM H2D stalls.
        """
        t0 = time.perf_counter()
        if target_samples <= 0:
            return SelfPlayStats(0, 0, 0, 0, 0.0, 0.0)

        model.eval()
        collected = 0
        iter_games = 0
        iter_rounds = 0
        iter_nn_evals = 0
        batch_obs: list[np.ndarray] = []
        batch_mask: list[np.ndarray] = []
        batch_pi: list[np.ndarray] = []
        batch_val: list[np.ndarray] = []
        batch_aux: list[np.ndarray] = []

        def _buffer_step(step_res) -> None:
            nonlocal collected, iter_games, iter_rounds
            s_obs, s_mask, s_pi, s_val, s_aux, dg, dr = step_res
            if len(s_obs) > 0:
                batch_obs.append(s_obs)
                batch_mask.append(s_mask)
                batch_pi.append(s_pi)
                batch_val.append(s_val)
                batch_aux.append(s_aux)
                collected += len(s_obs)
            iter_games += dg
            iter_rounds += dr

        with torch.no_grad():
            if self._executor is not None:
                if self.use_cuda:
                    # Prime both pools immediately so H2D(1) overlaps with Fwd(0) and Fwd(1)
                    # runs back-to-back with D2H(0) right from step 0.
                    self._launch_nn_forward_batch(0, infer_model, use_cuda_compile)
                    self._launch_nn_forward_batch(1, infer_model, use_cuda_compile)
                    iter_nn_evals += self.pool_envs * 2
                    self._sync_d2h(0)
                    stepping_idx = 0
                    in_flight: Future = self._executor.submit(self._step_pool_in_place, 0)
                else:
                    # Synchronous backends (MPS/CPU): finish pool 0, immediately start Rust(0),
                    # then overlap GPU(1) with Rust(0).
                    self._launch_nn_forward_batch(0, infer_model, use_cuda_compile)
                    iter_nn_evals += self.pool_envs
                    stepping_idx = 0
                    in_flight = self._executor.submit(self._step_pool_in_place, 0)
                    self._launch_nn_forward_batch(1, infer_model, use_cuda_compile)
                    iter_nn_evals += self.pool_envs

                while True:
                    _buffer_step(in_flight.result())
                    gpu_idx = 1 - stepping_idx
                    if collected >= target_samples:
                        # Consume the already-launched GPU eval so zero compute is wasted and
                        # both `obs_host` buffers remain fresh and idle for the next iteration.
                        self._sync_d2h(gpu_idx)
                        _buffer_step(self._step_pool_in_place(gpu_idx))
                        break

                    if self._is_d2h_ready(gpu_idx):
                        # GPU already finished `gpu_idx` (CPU-bound or synchronous backend):
                        # dispatch Rust(gpu_idx) first so CPU has zero launch bubble, then launch GPU.
                        in_flight = self._executor.submit(self._step_pool_in_place, gpu_idx)
                        self._launch_nn_forward_batch(stepping_idx, infer_model, use_cuda_compile)
                        iter_nn_evals += self.pool_envs
                    else:
                        # GPU still executing `gpu_idx` (GPU-bound on CUDA):
                        # enqueue H2D+Fwd+D2H for `stepping_idx` BEFORE syncing D2H(gpu_idx) so
                        # GPU Tensor Cores transition directly from Fwd(gpu_idx) -> Fwd(stepping_idx).
                        self._launch_nn_forward_batch(stepping_idx, infer_model, use_cuda_compile)
                        iter_nn_evals += self.pool_envs
                        self._sync_d2h(gpu_idx)
                        in_flight = self._executor.submit(self._step_pool_in_place, gpu_idx)
                    stepping_idx = gpu_idx
            else:
                while collected < target_samples:
                    self._launch_nn_forward_batch(0, infer_model, use_cuda_compile)
                    iter_nn_evals += self.pool_envs
                    self._sync_d2h(0)
                    _buffer_step(self._step_pool_in_place(0))

            if batch_obs:
                all_obs = np.concatenate(batch_obs, axis=0) if len(batch_obs) > 1 else batch_obs[0]
                all_mask = np.concatenate(batch_mask, axis=0) if len(batch_mask) > 1 else batch_mask[0]
                all_pi = np.concatenate(batch_pi, axis=0) if len(batch_pi) > 1 else batch_pi[0]
                all_val = np.concatenate(batch_val, axis=0) if len(batch_val) > 1 else batch_val[0]
                all_aux = np.concatenate(batch_aux, axis=0) if len(batch_aux) > 1 else batch_aux[0]
                buf.push(all_obs, all_mask, all_pi, all_val, all_aux)
                oos_v_mse = self._compute_oos_val_mse(model, all_obs[:2048], all_val[:2048])
            else:
                oos_v_mse = 0.0

        return SelfPlayStats(
            collected=collected,
            games=iter_games,
            rounds=iter_rounds,
            nn_evals=iter_nn_evals,
            oos_val_mse=oos_v_mse,
            elapsed_sec=time.perf_counter() - t0,
        )
