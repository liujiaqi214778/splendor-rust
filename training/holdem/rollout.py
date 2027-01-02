"""Double-buffered 3-stream R-NaD rollout runner for 2–10P Texas Hold'em training.

Eliminates GPU/CPU synchronization bubbles via:
- 3 concurrent CUDA streams (`h2d_stream`, default `compute_stream`, `d2h_stream`) with per-pool
  persistent device buffers and static-address `obs_compute` for CUDA Graph compatibility
- Adaptive enqueue-before-sync scheduling (zero GPU compute gap when GPU-bound; zero CPU launch
  gap when CPU-bound)
- Zero-copy FP16 pinned H2D observations (`uint16` view written directly by Rust Rayon) and a
  single fused `[N, 2]` `(action_id, behav_prob)` async D2H transfer per step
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
from model import ACTION_DIM, OBS_DIM, HoldemNet


@dataclass(frozen=True)
class RnadRolloutBatch:
    obs: np.ndarray
    mask: np.ndarray
    actions: np.ndarray
    behav_probs: np.ndarray
    seats: np.ndarray
    episode_ids: np.ndarray
    rewards: np.ndarray
    collected: int
    hands: int
    elapsed_sec: float


def mark_cudagraph_step(use_cuda_compile: bool) -> None:
    if (
        use_cuda_compile
        and hasattr(torch, "compiler")
        and hasattr(torch.compiler, "cudagraph_mark_step_begin")
    ):
        torch.compiler.cudagraph_mark_step_begin()


class RnadRolloutRunner:
    """Double-buffered 3-stream Hold'em R-NaD rollout runner with pinned FP16 H2D & fused D2H."""

    def __init__(
        self,
        engine_mod,
        *,
        num_envs: int,
        num_players: int,
        seed: int,
        device: torch.device,
    ) -> None:
        self.obs_dim = int(getattr(engine_mod, "HOLDEM_OBS_DIM", OBS_DIM))
        self.action_dim = int(getattr(engine_mod, "HOLDEM_ACTION_DIM", ACTION_DIM))
        self.num_players = num_players
        self.device = device
        self.use_cuda = device.type == "cuda"
        self.use_pinned = self.use_cuda
        self.use_dev_buf = device.type != "cpu"

        use_double_buf = num_envs >= 2
        if use_double_buf:
            self.pool_envs = max(1, num_envs // 2)
            total_envs = self.pool_envs * 2
            self.pools = [
                engine_mod.HoldemRnadPool(
                    num_envs=self.pool_envs,
                    num_players=num_players,
                    seed=seed + p_idx * 100_003,
                )
                for p_idx in range(2)
            ]
        else:
            self.pool_envs = num_envs
            total_envs = num_envs
            self.pools = [
                engine_mod.HoldemRnadPool(
                    num_envs=num_envs,
                    num_players=num_players,
                    seed=seed,
                )
            ]

        self.use_fp16_xfer = (
            device.type in ("cuda", "mps")
            and hasattr(self.pools[0], "step_packed_into_f16")
            and hasattr(self.pools[0], "write_current_obs_and_mask_into_f16")
        )
        self.use_packed_f32 = (
            hasattr(self.pools[0], "step_packed_into")
            and hasattr(self.pools[0], "write_current_obs_and_mask_into")
        )
        xfer_dtype = torch.float16 if self.use_fp16_xfer else torch.float32
        xfer_tag = "fp16" if self.use_fp16_xfer else "fp32"
        stream_tag = "+3stream" if self.use_cuda else ""
        if use_double_buf:
            self.envs_tag = f"{total_envs} (2x{self.pool_envs} double-buf, {xfer_tag}{stream_tag})"
        else:
            self.envs_tag = f"{total_envs} ({xfer_tag}{stream_tag})"

        # Ping-pong host staging buffers (pinned on CUDA). `action_prob_host` packs
        # `(action_id as float32, behav_prob)` into a single 8KB `[N, 2]` D2H transfer.
        self.obs_host = [
            torch.empty((self.pool_envs, self.obs_dim), dtype=xfer_dtype, pin_memory=self.use_pinned)
            for _ in self.pools
        ]
        self.mask_host = [
            torch.empty((self.pool_envs, self.action_dim), dtype=torch.bool, pin_memory=self.use_pinned)
            for _ in self.pools
        ]
        self.action_prob_host = [
            torch.empty((self.pool_envs, 2), dtype=torch.float32, pin_memory=self.use_pinned)
            for _ in self.pools
        ]
        if self.use_fp16_xfer:
            self.obs_np_views = [t.numpy().view(np.uint16) for t in self.obs_host]
        else:
            self.obs_np_views = [t.numpy() for t in self.obs_host]
        self.mask_np_views = [t.numpy() for t in self.mask_host]
        self.action_prob_np_views = [t.numpy() for t in self.action_prob_host]

        if self.use_dev_buf:
            self.obs_dev: list[torch.Tensor] | None = [
                torch.empty((self.pool_envs, self.obs_dim), dtype=xfer_dtype, device=device)
                for _ in self.pools
            ]
            self.mask_dev: list[torch.Tensor] | None = [
                torch.empty((self.pool_envs, self.action_dim), dtype=torch.bool, device=device)
                for _ in self.pools
            ]
            self.action_prob_dev: list[torch.Tensor] | None = [
                torch.empty((self.pool_envs, 2), dtype=torch.float32, device=device)
                for _ in self.pools
            ]
            self.obs_compute: torch.Tensor | None = torch.empty(
                (self.pool_envs, self.obs_dim), dtype=torch.float32, device=device
            )
        else:
            self.obs_dev = None
            self.mask_dev = None
            self.action_prob_dev = None
            self.obs_compute = None

        if self.use_cuda:
            self.h2d_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.d2h_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.h2d_events: list[torch.cuda.Event] | None = [torch.cuda.Event() for _ in self.pools]
            self.fwd_events: list[torch.cuda.Event] | None = [torch.cuda.Event() for _ in self.pools]
            self.d2h_events: list[torch.cuda.Event] | None = [torch.cuda.Event() for _ in self.pools]
        else:
            self.h2d_stream = None
            self.d2h_stream = None
            self.h2d_events = None
            self.fwd_events = None
            self.d2h_events = None

        for p_idx, pool in enumerate(self.pools):
            if self.use_fp16_xfer:
                pool.write_current_obs_and_mask_into_f16(self.obs_np_views[p_idx], self.mask_np_views[p_idx])
            elif self.use_packed_f32:
                pool.write_current_obs_and_mask_into(self.obs_np_views[p_idx], self.mask_np_views[p_idx])
            else:
                obs_np, mask_np = pool.current_obs_and_mask()
                self.obs_np_views[p_idx][:] = obs_np
                self.mask_np_views[p_idx][:] = mask_np

        self._executor = ThreadPoolExecutor(max_workers=1) if use_double_buf else None

    def __enter__(self) -> "RnadRolloutRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _step_pool_in_place(self, pool_idx: int):
        if self.use_fp16_xfer:
            return self.pools[pool_idx].step_packed_into_f16(
                self.action_prob_np_views[pool_idx],
                self.obs_np_views[pool_idx],
                self.mask_np_views[pool_idx],
            )
        if self.use_packed_f32:
            return self.pools[pool_idx].step_packed_into(
                self.action_prob_np_views[pool_idx],
                self.obs_np_views[pool_idx],
                self.mask_np_views[pool_idx],
            )
        ap = self.action_prob_np_views[pool_idx]
        acts = np.rint(ap[:, 0]).astype(np.int64)
        probs = np.ascontiguousarray(ap[:, 1], dtype=np.float32)
        res = self.pools[pool_idx].step(acts, probs)
        obs_np, mask_np = self.pools[pool_idx].current_obs_and_mask()
        self.obs_np_views[pool_idx][:] = obs_np
        self.mask_np_views[pool_idx][:] = mask_np
        return res

    def _is_d2h_ready(self, pool_idx: int) -> bool:
        if self.d2h_events is None:
            return True
        return bool(self.d2h_events[pool_idx].query())

    def _sync_d2h(self, pool_idx: int) -> None:
        if self.d2h_events is not None:
            self.d2h_events[pool_idx].synchronize()

    def _sample_into(
        self,
        obs_t: torch.Tensor,
        mask_t: torch.Tensor,
        dst_action_prob: torch.Tensor,
        infer_model: nn.Module,
        use_cuda_compile: bool,
    ) -> None:
        mark_cudagraph_step(use_cuda_compile)
        with _infer_autocast(self.device):
            logits, _ = infer_model(obs_t)
        masked = HoldemNet.mask_logits(logits.float(), mask_t)
        probs = F.softmax(masked, dim=-1)
        # 2% legal-uniform exploration floor keeps V-trace importance ratios well-conditioned.
        legal_f = mask_t.float()
        unif = legal_f / legal_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        behav = 0.98 * probs + 0.02 * unif
        acts = torch.multinomial(behav, num_samples=1).squeeze(-1)
        picked_p = behav.gather(1, acts.unsqueeze(1)).squeeze(1)
        dst_action_prob[:, 0].copy_(acts)
        dst_action_prob[:, 1].copy_(picked_p)

    def _launch_sample_batch(
        self,
        pool_idx: int,
        infer_model: nn.Module,
        use_cuda_compile: bool,
    ) -> None:
        """Enqueue H2D (`h2d_stream`) -> Forward+Sample (`compute_stream`) -> Fused D2H (`d2h_stream`)."""
        if self.use_cuda:
            assert self.obs_dev is not None and self.mask_dev is not None
            assert self.action_prob_dev is not None and self.obs_compute is not None
            assert self.h2d_stream is not None and self.d2h_stream is not None
            assert self.h2d_events is not None and self.fwd_events is not None and self.d2h_events is not None

            compute_stream = torch.cuda.current_stream(self.device)
            with torch.cuda.stream(self.h2d_stream):
                self.obs_dev[pool_idx].copy_(self.obs_host[pool_idx], non_blocking=True)
                self.mask_dev[pool_idx].copy_(self.mask_host[pool_idx], non_blocking=True)
                self.h2d_events[pool_idx].record(self.h2d_stream)

            compute_stream.wait_event(self.h2d_events[pool_idx])
            self.obs_compute.copy_(self.obs_dev[pool_idx])
            self._sample_into(
                self.obs_compute,
                self.mask_dev[pool_idx],
                self.action_prob_dev[pool_idx],
                infer_model,
                use_cuda_compile,
            )
            self.fwd_events[pool_idx].record(compute_stream)

            with torch.cuda.stream(self.d2h_stream):
                self.d2h_stream.wait_event(self.fwd_events[pool_idx])
                self.action_prob_host[pool_idx].copy_(self.action_prob_dev[pool_idx], non_blocking=True)
                self.d2h_events[pool_idx].record(self.d2h_stream)
            return

        if (
            self.obs_dev is not None
            and self.mask_dev is not None
            and self.action_prob_dev is not None
            and self.obs_compute is not None
        ):
            self.obs_dev[pool_idx].copy_(self.obs_host[pool_idx])
            self.mask_dev[pool_idx].copy_(self.mask_host[pool_idx])
            self.obs_compute.copy_(self.obs_dev[pool_idx])
            self._sample_into(
                self.obs_compute,
                self.mask_dev[pool_idx],
                self.action_prob_dev[pool_idx],
                infer_model,
                use_cuda_compile,
            )
            self.action_prob_host[pool_idx].copy_(self.action_prob_dev[pool_idx])
            return

        self._sample_into(
            self.obs_host[pool_idx],
            self.mask_host[pool_idx],
            self.action_prob_host[pool_idx],
            infer_model,
            use_cuda_compile,
        )

    def collect_iteration(
        self,
        model: HoldemNet,
        infer_model: nn.Module,
        use_cuda_compile: bool,
        target_steps: int,
    ) -> RnadRolloutBatch:
        """Collect at least `target_steps` completed decision transitions via pipelined self-play."""
        t0 = time.perf_counter()
        model.eval()
        c_obs: list[np.ndarray] = []
        c_mask: list[np.ndarray] = []
        c_act: list[np.ndarray] = []
        c_prob: list[np.ndarray] = []
        c_seat: list[np.ndarray] = []
        c_ep: list[np.ndarray] = []
        c_rew: list[np.ndarray] = []
        collected = 0
        iter_hands = 0

        def _ingest(res) -> None:
            nonlocal collected, iter_hands
            s_obs, s_mask, s_act, s_prob, s_seat, s_ep, s_rew, eps = res
            if len(s_obs) > 0:
                c_obs.append(s_obs)
                c_mask.append(s_mask)
                c_act.append(s_act)
                c_prob.append(s_prob)
                c_seat.append(s_seat)
                c_ep.append(s_ep)
                c_rew.append(s_rew)
                collected += len(s_obs)
            iter_hands += eps

        with torch.no_grad():
            if target_steps > 0:
                if self._executor is not None:
                    if self.use_cuda:
                        self._launch_sample_batch(0, infer_model, use_cuda_compile)
                        self._launch_sample_batch(1, infer_model, use_cuda_compile)
                        self._sync_d2h(0)
                        stepping_idx = 0
                        in_flight: Future = self._executor.submit(self._step_pool_in_place, 0)
                    else:
                        self._launch_sample_batch(0, infer_model, use_cuda_compile)
                        stepping_idx = 0
                        in_flight = self._executor.submit(self._step_pool_in_place, 0)
                        self._launch_sample_batch(1, infer_model, use_cuda_compile)

                    while True:
                        _ingest(in_flight.result())
                        gpu_idx = 1 - stepping_idx
                        if collected >= target_steps:
                            self._sync_d2h(gpu_idx)
                            _ingest(self._step_pool_in_place(gpu_idx))
                            break
                        if self._is_d2h_ready(gpu_idx):
                            in_flight = self._executor.submit(self._step_pool_in_place, gpu_idx)
                            self._launch_sample_batch(stepping_idx, infer_model, use_cuda_compile)
                        else:
                            self._launch_sample_batch(stepping_idx, infer_model, use_cuda_compile)
                            self._sync_d2h(gpu_idx)
                            in_flight = self._executor.submit(self._step_pool_in_place, gpu_idx)
                        stepping_idx = gpu_idx
                else:
                    while collected < target_steps:
                        self._launch_sample_batch(0, infer_model, use_cuda_compile)
                        self._sync_d2h(0)
                        _ingest(self._step_pool_in_place(0))

        empty_f32 = np.empty((0,), dtype=np.float32)
        if collected == 0:
            return RnadRolloutBatch(
                obs=np.empty((0, self.obs_dim), dtype=np.float32),
                mask=np.empty((0, self.action_dim), dtype=np.bool_),
                actions=np.empty((0,), dtype=np.int64),
                behav_probs=empty_f32,
                seats=np.empty((0,), dtype=np.int32),
                episode_ids=np.empty((0,), dtype=np.int64),
                rewards=empty_f32,
                collected=0,
                hands=iter_hands,
                elapsed_sec=time.perf_counter() - t0,
            )

        return RnadRolloutBatch(
            obs=np.concatenate(c_obs, axis=0) if len(c_obs) > 1 else c_obs[0],
            mask=np.concatenate(c_mask, axis=0) if len(c_mask) > 1 else c_mask[0],
            actions=np.concatenate(c_act, axis=0) if len(c_act) > 1 else c_act[0],
            behav_probs=np.concatenate(c_prob, axis=0) if len(c_prob) > 1 else c_prob[0],
            seats=np.concatenate(c_seat, axis=0) if len(c_seat) > 1 else c_seat[0],
            episode_ids=np.concatenate(c_ep, axis=0) if len(c_ep) > 1 else c_ep[0],
            rewards=np.concatenate(c_rew, axis=0) if len(c_rew) > 1 else c_rew[0],
            collected=collected,
            hands=iter_hands,
            elapsed_sec=time.perf_counter() - t0,
        )
