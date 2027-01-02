"""Memory-efficient circular ReplayBuffer for Splendor Gumbel AlphaZero training.

Supports automatic CUDA VRAM residency (fp16 `obs` for zero-H2D on-device sampling),
low-VRAM CUDA ping-pong pinned staging, and compact MPS/CPU host buffers plus atomic
checkpoint snapshot persistence for seamless `--resume`.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from common.utils import atomic_torch_save
from model import get_splendor_spec


class ReplayBuffer:
    """Memory-efficient circular replay buffer with automatic CUDA VRAM residency.

    Storage strategy:
    - **CUDA with sufficient VRAM** (e.g., 16 GB RTX 5070 Ti; 1.5M samples with `obs` in fp16
      takes ~2.1 GiB): resides directly in GPU VRAM for zero-H2D on-device sampling.
    - **Low-VRAM CUDA fallback**: stores `obs` as fp16 in host RAM and gathers into a ping-pong
      pair of CUDA pinned staging buffers synchronized via `cuda.Event` for true async DMA H2D.
    - **MPS / CPU**: stores compact host arrays (`obs` in fp16 on MPS, fp32 on CPU) and gathers
      into reusable staging buffers without per-step temporary allocations.

    Override VRAM residency via env var `REPLAY_ON_GPU=1|0|auto`.
    """

    _VRAM_HEADROOM_BYTES = int(2.5 * (1024**3))

    def __init__(self, capacity: int, device: torch.device | None = None, spec=None) -> None:
        spec = spec if spec is not None else get_splendor_spec()
        self.obs_dim = spec.obs_dim
        self.action_dim = spec.action_dim
        self.value_dim = spec.value_dim
        self.aux_dim = spec.aux_dim

        self.capacity = capacity
        self.device = device if device is not None else torch.device("cpu")
        self.ptr = 0
        self.size = 0

        # Per-sample bytes when `obs` is fp16 (obs_dim*2 + action_dim*1 + (action_dim + value_dim + aux_dim)*4)
        bytes_per_sample = (
            self.obs_dim * 2 + self.action_dim * 1 + (self.action_dim + self.value_dim + self.aux_dim) * 4
        )
        est_bytes = capacity * bytes_per_sample
        self.on_device = self._should_reside_on_device(est_bytes)

        if self.on_device:
            self.obs_t = torch.empty((capacity, self.obs_dim), dtype=torch.float16, device=self.device)
            self.mask_t = torch.empty((capacity, self.action_dim), dtype=torch.bool, device=self.device)
            self.pi_t = torch.empty((capacity, self.action_dim), dtype=torch.float32, device=self.device)
            self.val_t = torch.empty((capacity, self.value_dim), dtype=torch.float32, device=self.device)
            self.aux_t = torch.empty((capacity, self.aux_dim), dtype=torch.float32, device=self.device)
            self.storage_tag = f"vram-fp16, {est_bytes / (1024**3):.2f}GB"
        else:
            use_fp16_obs = self.device.type != "cpu"
            self._obs_np_dtype = np.float16 if use_fp16_obs else np.float32
            self._obs_torch_dtype = torch.float16 if use_fp16_obs else torch.float32
            self.obs = np.empty((capacity, self.obs_dim), dtype=self._obs_np_dtype)
            self.mask = np.empty((capacity, self.action_dim), dtype=np.bool_)
            self.pi = np.empty((capacity, self.action_dim), dtype=np.float32)
            self.val = np.empty((capacity, self.value_dim), dtype=np.float32)
            self.aux = np.empty((capacity, self.aux_dim), dtype=np.float32)

            self._use_pinned = self.device.type == "cuda"
            self._stage_batch_size = 0
            self._stage_slots: list[dict] = []
            self._stage_events: list[torch.cuda.Event] | None = None
            self._stage_cursor = 0
            if self._use_pinned:
                self.storage_tag = "host-fp16+pinned"
            elif use_fp16_obs:
                self.storage_tag = "host-fp16"
            else:
                self.storage_tag = "host-fp32"

    def _should_reside_on_device(self, est_bytes: int) -> bool:
        if self.device.type != "cuda":
            return False
        override = os.environ.get("REPLAY_ON_GPU", "auto").strip().lower()
        if override in ("0", "false", "no", "off"):
            return False
        if override in ("1", "true", "yes", "on"):
            return True
        try:
            free_vram, _total_vram = torch.cuda.mem_get_info(self.device)
            return free_vram >= est_bytes + self._VRAM_HEADROOM_BYTES
        except Exception:
            return False

    def _ensure_host_staging(self, batch_size: int) -> None:
        if self._stage_batch_size == batch_size and self._stage_slots:
            return
        num_slots = 2 if self._use_pinned else 1
        self._stage_slots = []
        for _ in range(num_slots):
            obs_t = torch.empty((batch_size, self.obs_dim), dtype=self._obs_torch_dtype, pin_memory=self._use_pinned)
            mask_t = torch.empty((batch_size, self.action_dim), dtype=torch.bool, pin_memory=self._use_pinned)
            pi_t = torch.empty((batch_size, self.action_dim), dtype=torch.float32, pin_memory=self._use_pinned)
            val_t = torch.empty((batch_size, self.value_dim), dtype=torch.float32, pin_memory=self._use_pinned)
            aux_t = torch.empty((batch_size, self.aux_dim), dtype=torch.float32, pin_memory=self._use_pinned)
            self._stage_slots.append({
                "obs_t": obs_t, "obs_np": obs_t.numpy(),
                "mask_t": mask_t, "mask_np": mask_t.numpy(),
                "pi_t": pi_t, "pi_np": pi_t.numpy(),
                "val_t": val_t, "val_np": val_t.numpy(),
                "aux_t": aux_t, "aux_np": aux_t.numpy(),
            })
        self._stage_events = [torch.cuda.Event() for _ in range(num_slots)] if self._use_pinned else None
        self._stage_batch_size = batch_size
        self._stage_cursor = 0

    def push(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        pi: np.ndarray,
        val: np.ndarray,
        aux: np.ndarray,
    ) -> None:
        n = len(obs)
        if n == 0:
            return
        if n >= self.capacity:
            obs, mask, pi, val, aux = (
                obs[-self.capacity :],
                mask[-self.capacity :],
                pi[-self.capacity :],
                val[-self.capacity :],
                aux[-self.capacity :],
            )
            n = self.capacity

        if self.on_device:
            # Push in bounded chunks and cast `obs` to fp16 ON GPU (avoids slow single-threaded
            # CPU `.half()` conversion and keeps peak temporary VRAM bounded during large restores).
            chunk_size = 65_536
            for start in range(0, n, chunk_size):
                stop = min(start + chunk_size, n)
                cnt = stop - start
                obs_src = torch.from_numpy(obs[start:stop]).to(self.device)
                obs_g = obs_src if obs_src.dtype == torch.float16 else obs_src.half()
                mask_g = torch.from_numpy(mask[start:stop]).to(self.device)
                pi_g = torch.from_numpy(pi[start:stop]).to(self.device)
                val_g = torch.from_numpy(val[start:stop]).to(self.device)
                aux_g = torch.from_numpy(aux[start:stop]).to(self.device)

                end = self.ptr + cnt
                if end <= self.capacity:
                    sl = slice(self.ptr, end)
                    self.obs_t[sl].copy_(obs_g)
                    self.mask_t[sl].copy_(mask_g)
                    self.pi_t[sl].copy_(pi_g)
                    self.val_t[sl].copy_(val_g)
                    self.aux_t[sl].copy_(aux_g)
                else:
                    first = self.capacity - self.ptr
                    second = cnt - first
                    self.obs_t[self.ptr :].copy_(obs_g[:first])
                    self.mask_t[self.ptr :].copy_(mask_g[:first])
                    self.pi_t[self.ptr :].copy_(pi_g[:first])
                    self.val_t[self.ptr :].copy_(val_g[:first])
                    self.aux_t[self.ptr :].copy_(aux_g[:first])
                    self.obs_t[:second].copy_(obs_g[first:])
                    self.mask_t[:second].copy_(mask_g[first:])
                    self.pi_t[:second].copy_(pi_g[first:])
                    self.val_t[:second].copy_(val_g[first:])
                    self.aux_t[:second].copy_(aux_g[first:])

                self.ptr = (self.ptr + cnt) % self.capacity
                self.size = min(self.capacity, self.size + cnt)
            return

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl] = obs
            self.mask[sl] = mask
            self.pi[sl] = pi
            self.val[sl] = val
            self.aux[sl] = aux
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.obs[self.ptr :] = obs[:first]
            self.mask[self.ptr :] = mask[:first]
            self.pi[self.ptr :] = pi[:first]
            self.val[self.ptr :] = val[:first]
            self.aux[self.ptr :] = aux[:first]
            self.obs[:second] = obs[first:]
            self.mask[:second] = mask[first:]
            self.pi[:second] = pi[first:]
            self.val[:second] = val[first:]
            self.aux[:second] = aux[first:]

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.on_device:
            idx = torch.randint(0, self.size, (batch_size,), device=self.device)
            return (
                self.obs_t[idx].float(),
                self.mask_t[idx],
                self.pi_t[idx],
                self.val_t[idx],
                self.aux_t[idx],
            )

        self._ensure_host_staging(batch_size)
        slot_i = self._stage_cursor
        if self._stage_events is not None:
            self._stage_events[slot_i].synchronize()
        slot = self._stage_slots[slot_i]

        idx = rng.integers(0, self.size, size=batch_size)
        np.take(self.obs, idx, axis=0, out=slot["obs_np"])
        np.take(self.mask, idx, axis=0, out=slot["mask_np"])
        np.take(self.pi, idx, axis=0, out=slot["pi_np"])
        np.take(self.val, idx, axis=0, out=slot["val_np"])
        np.take(self.aux, idx, axis=0, out=slot["aux_np"])

        if device.type == "cpu":
            return (
                slot["obs_t"].float(),
                slot["mask_t"],
                slot["pi_t"],
                slot["val_t"],
                slot["aux_t"],
            )

        nb = self._use_pinned
        b_obs = slot["obs_t"].to(device, non_blocking=nb).float()
        b_mask = slot["mask_t"].to(device, non_blocking=nb)
        b_pi = slot["pi_t"].to(device, non_blocking=nb)
        b_val = slot["val_t"].to(device, non_blocking=nb)
        b_aux = slot["aux_t"].to(device, non_blocking=nb)
        if self._stage_events is not None:
            self._stage_events[slot_i].record()
            self._stage_cursor ^= 1
        return b_obs, b_mask, b_pi, b_val, b_aux

    def _extract_recent_cpu(self, src, count: int, is_torch: bool) -> torch.Tensor:
        start = (self.ptr - count) % self.capacity
        if start < self.ptr:
            chunk = src[start : self.ptr]
            return chunk.detach().cpu().clone() if is_torch else torch.from_numpy(chunk.copy())
        if is_torch:
            parts = [src[start:].detach().cpu()]
            if self.ptr > 0:
                parts.append(src[: self.ptr].detach().cpu())
            return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0].clone()
        parts = [src[start:]]
        if self.ptr > 0:
            parts.append(src[: self.ptr])
        return torch.from_numpy(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0].copy())

    def save_snapshot(self, path: str | Path, max_samples: int = 262_144) -> int:
        """Atomically persist up to `max_samples` most recent transitions in chronological order."""
        count = min(self.size, max_samples)
        if count <= 0:
            return 0
        if self.on_device:
            obs_c = self._extract_recent_cpu(self.obs_t, count, is_torch=True).half()
            mask_c = self._extract_recent_cpu(self.mask_t, count, is_torch=True)
            pi_c = self._extract_recent_cpu(self.pi_t, count, is_torch=True)
            val_c = self._extract_recent_cpu(self.val_t, count, is_torch=True)
            aux_c = self._extract_recent_cpu(self.aux_t, count, is_torch=True)
        else:
            obs_c = self._extract_recent_cpu(self.obs, count, is_torch=False).half()
            mask_c = self._extract_recent_cpu(self.mask, count, is_torch=False)
            pi_c = self._extract_recent_cpu(self.pi, count, is_torch=False)
            val_c = self._extract_recent_cpu(self.val, count, is_torch=False)
            aux_c = self._extract_recent_cpu(self.aux, count, is_torch=False)

        payload = {
            "dims": (self.obs_dim, self.action_dim, self.value_dim, self.aux_dim),
            "obs": obs_c,
            "mask": mask_c,
            "pi": pi_c,
            "val": val_c,
            "aux": aux_c,
        }
        atomic_torch_save(payload, path)
        return count

    def load_snapshot(self, path: str | Path) -> int:
        """Restore transitions from a saved replay snapshot; returns restored count (0 if incompatible)."""
        snap_path = Path(path)
        if not snap_path.is_file():
            return 0
        payload = torch.load(snap_path, map_location="cpu", weights_only=True)
        expected_dims = (self.obs_dim, self.action_dim, self.value_dim, self.aux_dim)
        if tuple(payload.get("dims", ())) != expected_dims:
            return 0
        obs_t = payload["obs"]
        n = int(obs_t.shape[0])
        if n <= 0:
            return 0
        self.push(
            obs_t.numpy(),
            payload["mask"].numpy(),
            payload["pi"].numpy(),
            payload["val"].numpy(),
            payload["aux"].numpy(),
        )
        return min(n, self.capacity)
