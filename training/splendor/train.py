#!/usr/bin/env python3
"""Cross-platform From-Scratch Gumbel AlphaZero training runner for Splendor (2P / 3P / 4P).

End-to-end pipeline (build Rust PyO3 engine -> train Entity Transformer -> export ONNX -> 4-layer benchmark):
  uv run python train.py 2                    # Auto profile (CUDA -> 3m, MPS -> 1m)
  uv run python train.py 4                    # 4P specialist -> models/splendor_az_p4_<params>.onnx
  uv run python train.py 2 1m                 # ~964k Transformer (Apple M5 16GB, default 2h)
  uv run python train.py 2 3m                 # ~3m Transformer (GPU ~4GB VRAM, default 24h)
  uv run python train.py 2 8m                 # ~8m Transformer (16GB GPU e.g. 5070 Ti, default 24h)
  uv run python train.py 2 8m --resume        # Resume latest run id (checkpoints/az_p2_<latest>)
  uv run python train.py 2 8m --resume 2      # Resume specific run id (checkpoints/az_p2_2)

Environment overrides:
  NUM_PLAYERS, PROFILE, HOURS, MAX_ITERS, NUM_ENVS, NUM_SIMS, RESUME (latest or <id>)
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.utils import (
    REPO_ROOT,
    atomic_torch_save,
    atomic_write_text,
    build_rust_engine,
    compute_step_cosine_lr,
    env_float as _env_float,
    env_int as _env_int,
    env_resume as _env_resume,
    infer_autocast as _infer_autocast,
    train_autocast as _train_autocast,
)
from export_onnx import export_to_onnx
from model import (
    SplendorTransformer,
    default_onnx_filename,
    detect_hardware_profile,
    get_splendor_spec,
    load_checkpoint,
    resolve_run_dir,
    save_checkpoint,
    select_device,
)

TRAIN_DIR = Path(__file__).resolve().parent
DEFAULT_SAVE_EVERY_SEC = 300.0


@dataclass(frozen=True)
class TrainProfile:
    model_preset: str
    default_hours: float
    num_envs: int
    num_sims: int
    max_considered: int
    buffer_capacity: int
    samples_per_iter: int
    train_steps_per_iter: int
    batch_size: int
    lr: float
    min_lr: float
    lr_decay_steps: int
    eval_every_sec: float
    eval_deals: int


TRAIN_PROFILES: dict[str, TrainProfile] = {
    # ~0.96M Entity Transformer — Apple M5 16GB MPS (~2h), 2x128 double-buffered, replay ratio = 1.25x
    "1m": TrainProfile(
        model_preset="1m",
        default_hours=2.0,
        num_envs=256,
        num_sims=24,
        max_considered=8,
        buffer_capacity=300_000,
        samples_per_iter=8_192,
        train_steps_per_iter=20,
        batch_size=512,
        lr=1.0e-3,
        min_lr=1.0e-4,
        lr_decay_steps=3_000,
        eval_every_sec=900.0,
        eval_deals=40,
    ),
    # ~3.00M Entity Transformer — GPU (~4 GB VRAM), 2x512 double-buffered, replay ratio = 1.33x
    "3m": TrainProfile(
        model_preset="3m",
        default_hours=24.0,
        num_envs=1024,
        num_sims=64,
        max_considered=8,
        buffer_capacity=1_000_000,
        samples_per_iter=24_576,
        train_steps_per_iter=32,
        batch_size=1024,
        lr=8.0e-4,
        min_lr=8.0e-5,
        lr_decay_steps=32_000,
        eval_every_sec=1800.0,
        eval_deals=64,
    ),
    # ~8.1M Entity Transformer — 16GB GPU (RTX 5070 Ti / 4070 Ti), 2x1024 double-buffered, replay ratio = 1.50x
    "8m": TrainProfile(
        model_preset="8m",
        default_hours=24.0,
        num_envs=2048,
        num_sims=64,
        max_considered=8,
        buffer_capacity=1_500_000,
        samples_per_iter=32_768,
        train_steps_per_iter=48,
        batch_size=1024,
        lr=6.0e-4,
        min_lr=6.0e-5,
        lr_decay_steps=48_000,
        eval_every_sec=1800.0,
        eval_deals=64,
    ),
}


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

        end = self.ptr + n
        if self.on_device:
            obs_g = torch.from_numpy(obs).half().to(self.device)
            mask_g = torch.from_numpy(mask).to(self.device)
            pi_g = torch.from_numpy(pi).to(self.device)
            val_g = torch.from_numpy(val).to(self.device)
            aux_g = torch.from_numpy(aux).to(self.device)
            if end <= self.capacity:
                sl = slice(self.ptr, end)
                self.obs_t[sl].copy_(obs_g)
                self.mask_t[sl].copy_(mask_g)
                self.pi_t[sl].copy_(pi_g)
                self.val_t[sl].copy_(val_g)
                self.aux_t[sl].copy_(aux_g)
            else:
                first = self.capacity - self.ptr
                second = n - first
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
        else:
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


def _elo_delta_from_score(score: float, num_players: int) -> float:
    baseline = 1.0 / max(num_players, 2)
    if score >= baseline:
        p = 0.5 + 0.5 * (score - baseline) / max(1.0 - baseline, 1e-6)
    else:
        p = 0.5 * score / max(baseline, 1e-6)
    p = min(max(p, 0.01), 0.99)
    return 400.0 * math.log10(p / (1.0 - p))


def _build_rust_engine() -> None:
    build_rust_engine(TRAIN_DIR)


@dataclass
class TrainState:
    iter_idx: int = 0
    total_games: int = 0
    total_samples: int = 0
    total_grad_steps: int = 0
    prior_elapsed: float = 0.0
    running_elo: float = 800.0
    best_elo: float = -1e9
    milestone_count: int = 0
    history: list[dict] = field(default_factory=list)
    prev_milestone_path: Path | None = None
    did_resume: bool = False
    lr_total_steps: int | None = None
    last_lr: float | None = None
    resumed_train_iters: int = 0


@dataclass(frozen=True)
class SelfPlayStats:
    collected: int
    games: int
    rounds: int
    nn_evals: int
    oos_val_mse: float
    elapsed_sec: float


@dataclass(frozen=True)
class TrainStepStats:
    actual_steps: int
    pi_loss: float
    val_loss: float
    aux_loss: float
    entropy: float


def _mark_cudagraph_step(use_cuda_compile: bool) -> None:
    if (
        use_cuda_compile
        and hasattr(torch, "compiler")
        and hasattr(torch.compiler, "cudagraph_mark_step_begin")
    ):
        torch.compiler.cudagraph_mark_step_begin()


def _update_lr(
    optimizer: torch.optim.Optimizer,
    prof: TrainProfile,
    grad_steps: int,
    total_grad_steps: int,
    *,
    resume_iter: int | None = None,
    resume_lr_cap: float | None = None,
) -> tuple[float, float]:
    """Update optimizer LR from step-based cosine schedule.

    Returns `(applied_lr, schedule_lr)` where `schedule_lr` is the un-ramped ceiling
    persisted to checkpoints so consecutive resumes during warmup never depress LR.
    """
    schedule_lr = compute_step_cosine_lr(
        grad_steps,
        total_grad_steps,
        prof.lr,
        prof.min_lr,
        warmup_frac=0.02,
        resume_iter=None,
        resume_lr_cap=resume_lr_cap,
    )
    lr_now = compute_step_cosine_lr(
        grad_steps,
        total_grad_steps,
        prof.lr,
        prof.min_lr,
        warmup_frac=0.02,
        resume_iter=resume_iter,
        resume_warmup_iters=5,
        resume_lr_cap=resume_lr_cap,
    )
    for pg in optimizer.param_groups:
        pg["lr"] = lr_now
    return lr_now, schedule_lr


def _init_model_and_state(
    prof: TrainProfile,
    num_players: int,
    device: torch.device,
    out_dir: Path,
    is_resuming: bool,
    spec=None,
) -> tuple[SplendorTransformer, torch.optim.AdamW, TrainState]:
    """Initialize fresh model/optimizer/state or resume from `out_dir/latest.pt`."""
    latest_path = out_dir / "latest.pt"
    milestone_dir = out_dir / "milestones"
    state = TrainState()

    if is_resuming and latest_path.exists():
        print(f"[AZ-{num_players}P] Resuming from {latest_path}")
        model, ckpt = load_checkpoint(latest_path, device, spec=spec)
        optimizer = torch.optim.AdamW(model.parameters(), lr=prof.lr, weight_decay=1e-2)
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            for pg in optimizer.param_groups:
                pg["weight_decay"] = 1e-2
        state.did_resume = True
        state.iter_idx = int(ckpt.get("iter", 0))
        state.total_games = int(ckpt.get("total_games", 0))
        state.total_samples = int(ckpt.get("total_steps", 0))
        state.total_grad_steps = int(ckpt.get("total_grad_steps", 0))
        state.prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        state.running_elo = float(ckpt.get("running_elo", 800.0))
        state.best_elo = float(ckpt.get("best_elo", -1e9))
        state.milestone_count = int(ckpt.get("milestone_count", 0))
        if ckpt.get("lr_total_steps") is not None:
            state.lr_total_steps = int(ckpt["lr_total_steps"])
        if ckpt.get("last_lr") is not None:
            state.last_lr = float(ckpt["last_lr"])
        elif "optimizer_state" in ckpt and optimizer.param_groups:
            state.last_lr = float(optimizer.param_groups[0]["lr"])
        existing_ms = sorted(milestone_dir.glob("m*.pt"))
        if existing_ms:
            state.prev_milestone_path = existing_ms[-1]
        metrics_file = out_dir / "training_metrics.json"
        if metrics_file.exists():
            state.history = json.loads(metrics_file.read_text(encoding="utf-8"))
        return model, optimizer, state

    if is_resuming:
        print(f"[AZ-{num_players}P] Warning: {latest_path} not found; starting fresh in {out_dir}")
    model = SplendorTransformer.from_preset(prof.model_preset, spec=spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=prof.lr, weight_decay=1e-2)
    return model, optimizer, state


def _compile_models(
    model: SplendorTransformer,
    device: torch.device,
    num_players: int,
) -> tuple[nn.Module, nn.Module, bool, str]:
    """Optionally compile separate static-shape handles for self-play inference and training on CUDA."""
    # Keep `model` uncompiled for clean checkpoints, ONNX export, and variable-shape evaluation.
    if device.type == "cuda" and hasattr(torch, "compile"):
        try:
            infer_model = torch.compile(model, mode="reduce-overhead")
            train_model = torch.compile(model, mode="reduce-overhead")
            return infer_model, train_model, True, "cuda-reduce-overhead"
        except Exception as exc:
            print(
                f"[AZ-{num_players}P] Warning: torch.compile(reduce-overhead) unavailable "
                f"({exc}); using eager mode."
            )
    return model, model, False, "off"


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

        _mark_cudagraph_step(use_cuda_compile)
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


def _run_supervised_epoch(
    model: SplendorTransformer,
    train_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    buf: ReplayBuffer,
    rng: np.random.Generator,
    device: torch.device,
    prof: TrainProfile,
    num_players: int,
    num_steps: int,
    use_cuda_compile: bool,
) -> TrainStepStats:
    """Run supervised policy + value + auxiliary gradient updates sampled from `buf`.

    Accumulates scalar metrics in GPU tensors and performs a single D2H sync after all steps.
    """
    model.train()
    actual_steps = num_steps if buf.size >= prof.batch_size else 0
    pi_acc = torch.zeros((), dtype=torch.float32, device=device)
    v_acc = torch.zeros((), dtype=torch.float32, device=device)
    aux_acc = torch.zeros((), dtype=torch.float32, device=device)
    ent_acc = torch.zeros((), dtype=torch.float32, device=device)

    for _ in range(actual_steps):
        b_obs, b_mask, b_pi, b_val, b_aux = buf.sample(prof.batch_size, rng, device)
        _mark_cudagraph_step(use_cuda_compile)
        with _train_autocast(device):
            logits, pred_v, pred_aux = train_model(b_obs)
        masked = model.mask_logits(logits.float(), b_mask)
        log_p = F.log_softmax(masked, dim=-1)
        pi_loss = -(b_pi * log_p).sum(dim=-1).mean()

        pv = pred_v.float()
        v_loss = F.mse_loss(pv[:, :num_players], b_val[:, :num_players])
        if num_players < model.value_dim:
            v_loss = v_loss + 0.05 * (pv[:, num_players:] ** 2).mean()
        aux_loss = F.mse_loss(pred_aux.float(), b_aux)

        loss = pi_loss + 0.5 * v_loss + 0.15 * aux_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            pi_acc += pi_loss.detach()
            v_acc += v_loss.detach()
            aux_acc += aux_loss.detach()
            p_probs = log_p.exp()
            ent_acc += -(p_probs * log_p.clamp(min=-20.0)).sum(dim=-1).mean()

    if actual_steps > 0:
        pi_sum, v_sum, aux_sum, ent_sum = (
            torch.stack((pi_acc, v_acc, aux_acc, ent_acc)).cpu().tolist()
        )
    else:
        pi_sum = v_sum = aux_sum = ent_sum = 0.0

    denom = max(actual_steps, 1)
    return TrainStepStats(
        actual_steps=actual_steps,
        pi_loss=pi_sum / denom,
        val_loss=v_sum / denom,
        aux_loss=aux_sum / denom,
        entropy=ent_sum / denom,
    )


def _run_checkpoint_eval(
    model: SplendorTransformer,
    state: TrainState,
    *,
    num_players: int,
    resolved_profile: str,
    device: torch.device,
    out_dir: Path,
    onnx_path: Path,
    n_eval_deals: int,
    elapsed_s: float,
    eval_vs_builtin,
    eval_vs_model,
) -> None:
    """Evaluate current checkpoint, update running Elo, export best ONNX, and record milestone."""
    tag_iter = state.iter_idx
    best_path = out_dir / "best.pt"
    milestone_dir = out_dir / "milestones"

    model.eval()
    r_strong = eval_vs_builtin(
        model, "strong", num_deals=n_eval_deals, num_players=num_players,
        hero_sims=0, seed=30000 + tag_iter, device=device,
    )
    strong_score = r_strong["win_rate"] + (1.0 / num_players) * r_strong["draw_rate"]

    vs_prev_wr = None
    vs_hmcts_wr = None
    if strong_score >= 0.85:
        r_hm = eval_vs_builtin(
            model, "heuristic_mcts", num_deals=max(20, n_eval_deals // 2),
            num_players=num_players, hero_sims=16, seed=35000 + tag_iter, device=device,
        )
        vs_hmcts_wr = r_hm["win_rate"]

    if state.prev_milestone_path is not None and state.prev_milestone_path.exists():
        prev_model, _ = load_checkpoint(state.prev_milestone_path, device)
        r_prev = eval_vs_model(
            model, prev_model, num_deals=n_eval_deals, num_players=num_players,
            hero_sims=0, opp_sims=0, seed=40000 + tag_iter, device=device,
        )
        prev_score = r_prev["win_rate"] + (1.0 / num_players) * r_prev["draw_rate"]
        vs_prev_wr = r_prev["win_rate"]
        if strong_score >= 0.85:
            state.running_elo += _elo_delta_from_score(prev_score, num_players)
        else:
            state.running_elo = 1000.0 + _elo_delta_from_score(strong_score, num_players)
    else:
        state.running_elo = 1000.0 + _elo_delta_from_score(strong_score, num_players)

    eval_payload = {
        "num_players": num_players,
        "vs_strong_win_rate": round(r_strong["win_rate"], 4),
        "vs_strong_draw_rate": round(r_strong["draw_rate"], 4),
        "vs_strong_avg_rounds": round(r_strong["avg_rounds"], 2),
        "vs_strong_avg_win_rounds": round(r_strong["avg_win_rounds"], 2),
        "value_mse": round(r_strong["value_mse"], 4),
        "value_brier": round(r_strong["value_brier"], 4),
        "est_elo": round(state.running_elo, 1),
    }
    if vs_prev_wr is not None:
        eval_payload["vs_prev_milestone_win_rate"] = round(vs_prev_wr, 4)
    if vs_hmcts_wr is not None:
        eval_payload["vs_hmcts_16sim_win_rate"] = round(vs_hmcts_wr, 4)

    is_best = state.running_elo >= state.best_elo or not best_path.exists()
    if is_best:
        state.best_elo = state.running_elo
        save_checkpoint(
            best_path, model, num_players, stage="gumbel_az", profile=resolved_profile,
            iter=tag_iter, total_games=state.total_games, total_steps=state.total_samples,
            total_grad_steps=state.total_grad_steps, elapsed_sec=round(elapsed_s, 1),
            running_elo=round(state.running_elo, 1), best_elo=round(state.best_elo, 1),
            eval=eval_payload,
        )
        export_to_onnx(best_path, onnx_path)

    state.milestone_count += 1
    ms_path = milestone_dir / f"m{state.milestone_count:03d}_g{state.total_games}.pt"
    save_checkpoint(
        ms_path, model, num_players, stage="gumbel_az_milestone", profile=resolved_profile,
        iter=tag_iter, total_games=state.total_games, total_steps=state.total_samples,
        running_elo=round(state.running_elo, 1), eval=eval_payload,
    )
    state.prev_milestone_path = ms_path

    state.history.append({
        "iter": tag_iter,
        "elapsed_min": round(elapsed_s / 60.0, 2),
        "games": state.total_games,
        "samples": state.total_samples,
        **eval_payload,
    })
    atomic_write_text(out_dir / "training_metrics.json", json.dumps(state.history, indent=2))

    prev_str = f" | vs Prev: {vs_prev_wr*100:5.1f}%" if vs_prev_wr is not None else ""
    hm_str = f" | vs HMCTS(16): {vs_hmcts_wr*100:5.1f}%" if vs_hmcts_wr is not None else ""
    print(
        f"  >>> [Eval {num_players}P @ iter {tag_iter:04d} | {elapsed_s/60:5.1f}m | {state.total_games:,} games] "
        f"vs Strong1Ply: {r_strong['win_rate']*100:5.1f}% (win_rnd={r_strong['avg_win_rounds']:.1f}, "
        f"brier={r_strong['value_brier']:.3f}){hm_str}{prev_str} | EstElo={state.running_elo:6.0f}"
        f"{' ★ BEST' if is_best else ''}"
    )


def run_train(
    num_players: int = 2,
    profile_name: str = "auto",
    hours: float | None = None,
    max_iters: int | None = None,
    output_dir: str | None = None,
    onnx_output: str | None = None,
    resume: str | int | None = None,
    num_envs: int | None = None,
    num_sims: int | None = None,
    samples_per_iter: int | None = None,
    train_steps_per_iter: int | None = None,
    eval_every_sec: float | None = None,
    save_every_sec: float | None = None,
    eval_deals: int | None = None,
    bench_deals: int = 50,
    skip_build: bool = False,
    skip_eval: bool = False,
    seed: int = 42,
    device_str: str = "auto",
) -> Path:
    device = select_device(device_str)
    resolved_profile = detect_hardware_profile(profile_name)
    prof = TRAIN_PROFILES[resolved_profile]

    if output_dir is not None:
        out_dir = Path(output_dir)
        run_id = 0
        is_resuming = resume is not None
    else:
        out_dir, run_id, is_resuming = resolve_run_dir(TRAIN_DIR / "checkpoints", num_players, resume)

    budget_tag = f" (max_iters={max_iters})" if max_iters is not None else (
        f" (hours={hours if hours is not None else prof.default_hours})"
    )
    resume_tag = (
        f" [resume id={run_id}]"
        if (is_resuming and run_id > 0)
        else (f" [new run id={run_id}]" if run_id > 0 else "")
    )
    print(f"=== Splendor {num_players}P Gumbel AlphaZero (From Scratch) ===")
    print(f"    Profile     : {resolved_profile}{budget_tag}{resume_tag}")
    print(f"    Checkpoints : {out_dir}")
    print()

    if not skip_build:
        print("=== [1/4] Building Rust PyO3 Batched Gumbel MCTS Engine (release) ===")
        _build_rust_engine()

    # Import after maturin build so freshly compiled native extension & SPLENDOR_SPEC are loaded
    import boardgame_engine_py as engine
    from evaluate import eval_vs_builtin, eval_vs_model, run_benchmark

    spec = engine.SPLENDOR_SPEC

    target_hours = prof.default_hours if hours is None else hours
    target_secs = max(1.0, target_hours * 3600.0)
    n_envs = num_envs or prof.num_envs
    n_sims = num_sims or prof.num_sims
    max_considered = min(prof.max_considered, max(4, n_sims // 2))
    samp_per_iter = samples_per_iter or prof.samples_per_iter
    steps_per_iter = train_steps_per_iter or prof.train_steps_per_iter
    eval_interval = prof.eval_every_sec if eval_every_sec is None else eval_every_sec
    save_interval = DEFAULT_SAVE_EVERY_SEC if save_every_sec is None else save_every_sec
    n_eval_deals = eval_deals or prof.eval_deals

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "milestones").mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    replay_path = out_dir / "replay_buffer.pt"

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    model, optimizer, state = _init_model_and_state(
        prof, num_players, device, out_dir, is_resuming, spec=spec
    )
    onnx_path = Path(
        onnx_output or (REPO_ROOT / "models" / "splendor" / default_onnx_filename(num_players, model.count_parameters()))
    )
    print(f"    ONNX Output : {onnx_path}")
    infer_model, train_model, use_cuda_compile, compile_tag = _compile_models(model, device, num_players)
    buf = ReplayBuffer(prof.buffer_capacity, device=device, spec=spec)

    # Step-based cosine LR horizon (independent of wall-clock pauses / eval overhead / resume --hours)
    if max_iters is not None:
        planned_grad_steps = max(max_iters * steps_per_iter, 1)
    else:
        planned_grad_steps = max(
            round(prof.lr_decay_steps * (target_hours / max(prof.default_hours, 1e-6))),
            steps_per_iter,
        )
    if state.lr_total_steps is not None:
        lr_total_steps = max(state.lr_total_steps, planned_grad_steps)
    else:
        lr_total_steps = max(planned_grad_steps, state.total_grad_steps + steps_per_iter)
    # Only cap LR on resume if the checkpoint was already past initial 2% warmup (cosine decay phase)
    resume_lr_cap = (
        state.last_lr
        if (state.did_resume and state.total_grad_steps >= int(lr_total_steps * 0.02))
        else None
    )

    if state.did_resume and replay_path.is_file():
        try:
            restored = buf.load_snapshot(replay_path)
            if restored > 0:
                print(f"[AZ-{num_players}P] Restored ReplayBuffer snapshot: {restored:,} samples from {replay_path}")
        except Exception as exc:
            print(f"[AZ-{num_players}P] Warning: failed to load replay snapshot ({exc}); will warm-refill.")

    t_wall_start = time.perf_counter()
    last_eval_t = t_wall_start
    last_save_t = t_wall_start
    last_saved_iter = state.iter_idx
    last_schedule_lr = state.last_lr if state.last_lr is not None else prof.lr
    def elapsed_total() -> float:
        return state.prior_elapsed + (time.perf_counter() - t_wall_start)

    def _save_latest(sched_lr: float) -> None:
        nonlocal last_save_t, last_saved_iter
        save_checkpoint(
            latest_path, model, num_players, stage="gumbel_az", profile=resolved_profile,
            iter=state.iter_idx, total_games=state.total_games, total_steps=state.total_samples,
            total_grad_steps=state.total_grad_steps, elapsed_sec=round(elapsed_total(), 1),
            running_elo=round(state.running_elo, 1), best_elo=round(state.best_elo, 1),
            milestone_count=state.milestone_count, lr_total_steps=lr_total_steps,
            last_lr=sched_lr, optimizer_state=optimizer.state_dict(),
        )
        last_saved_iter = state.iter_idx
        last_save_t = time.perf_counter()

    interrupted = False
    with SelfPlayRunner(
        engine,
        num_envs=n_envs,
        num_players=num_players,
        num_sims=n_sims,
        max_considered=max_considered,
        seed=seed + state.iter_idx * 997,
        device=device,
        spec=spec,
    ) as sp_runner:
        print(f"=== [2/4] Training Entity Transformer via Gumbel AlphaZero ({num_players}P) ===")
        print(
            f"[AZ-{num_players}P] profile={resolved_profile} device={device} compile={compile_tag} "
            f"params={model.count_parameters():,} (d={model.d_model}, L={model.num_layers}) | "
            f"envs={sp_runner.envs_tag} sims={n_sims} buf={prof.buffer_capacity:,} ({buf.storage_tag}) | "
            f"lr_steps={lr_total_steps:,} | "
            f"budget={'%d iters' % max_iters if max_iters else f'{target_hours:.2f}h'}"
        )

        # If resuming without a sufficient buffer snapshot (e.g., after SIGKILL or legacy ckpt),
        # pre-fill the ReplayBuffer with pure self-play before taking any gradient steps.
        if state.did_resume:
            has_budget = (
                (state.iter_idx < max_iters) if max_iters is not None else (elapsed_total() < target_secs)
            )
            resume_min_buf = min(buf.capacity, 4 * samp_per_iter)
            if has_budget and buf.size < resume_min_buf:
                need = resume_min_buf - buf.size
                refill = sp_runner.collect_iteration(model, infer_model, use_cuda_compile, buf, need)
                state.total_games += refill.games
                state.total_samples += refill.collected
                print(
                    f"[AZ-{num_players}P] Resume warm-refill: +{refill.collected:,} samples "
                    f"({refill.games:,} games, buf={buf.size:,}) before resuming gradient updates"
                )

        try:
            while True:
                if max_iters is not None and state.iter_idx >= max_iters:
                    break
                if max_iters is None and elapsed_total() >= target_secs:
                    break

                state.iter_idx += 1
                t_iter = time.perf_counter()

                # 1. Batched Determinized Gumbel MCTS Self-Play
                sp = sp_runner.collect_iteration(model, infer_model, use_cuda_compile, buf, samp_per_iter)
                state.total_games += sp.games
                state.total_samples += sp.collected

                # 2. Supervised Transformer Update on Replay Buffer (step-based cosine LR)
                if state.did_resume:
                    state.resumed_train_iters += 1
                lr_now, schedule_lr = _update_lr(
                    optimizer,
                    prof,
                    state.total_grad_steps,
                    lr_total_steps,
                    resume_iter=(state.resumed_train_iters if state.did_resume else None),
                    resume_lr_cap=resume_lr_cap,
                )
                tr = _run_supervised_epoch(
                    model, train_model, optimizer, buf, rng, device, prof, num_players, steps_per_iter, use_cuda_compile
                )
                state.total_grad_steps += tr.actual_steps

                t_tot = time.perf_counter() - t_iter
                avg_rnd = (sp.rounds / sp.games) if sp.games > 0 else 0.0
                eval_per_sec = sp.nn_evals / max(sp.elapsed_sec, 1e-3)
                games_per_sec = sp.games / max(t_tot, 1e-3)
                print(
                    f"Iter {state.iter_idx:04d} | {elapsed_total()/60:5.1f}m | "
                    f"games={state.total_games:7,d} ({games_per_sec:4.1f}/s) "
                    f"buf={buf.size:7,d} | sp_rnd={avg_rnd:4.1f} evals/s={eval_per_sec:6,.0f} | "
                    f"pi={tr.pi_loss:.3f} v={tr.val_loss:.3f}(oos={sp.oos_val_mse:.3f}) "
                    f"aux={tr.aux_loss:.3f} ent={tr.entropy:.2f} lr={lr_now:.1e}"
                )

                last_schedule_lr = schedule_lr
                now_t = time.perf_counter()
                if eval_interval > 0 and (now_t - last_eval_t >= eval_interval):
                    _run_checkpoint_eval(
                        model, state, num_players=num_players, resolved_profile=resolved_profile,
                        device=device, out_dir=out_dir, onnx_path=onnx_path,
                        n_eval_deals=n_eval_deals, elapsed_s=elapsed_total(),
                        eval_vs_builtin=eval_vs_builtin, eval_vs_model=eval_vs_model,
                    )
                    _save_latest(last_schedule_lr)
                    buf.save_snapshot(replay_path)
                    last_eval_t = time.perf_counter()
                elif save_interval <= 0 or (now_t - last_save_t >= save_interval):
                    _save_latest(last_schedule_lr)
        except KeyboardInterrupt:
            interrupted = True
            print(f"\n[AZ-{num_players}P] Interrupted at iter {state.iter_idx}; persisting checkpoint & replay snapshot...")
        finally:
            if state.iter_idx > last_saved_iter:
                _save_latest(last_schedule_lr)
            if buf.size > 0:
                saved_n = buf.save_snapshot(replay_path)
                print(f"[AZ-{num_players}P] Saved ReplayBuffer snapshot ({saved_n:,} samples) -> {replay_path}")

    if interrupted:
        return best_path if best_path.exists() else latest_path

    _run_checkpoint_eval(
        model, state, num_players=num_players, resolved_profile=resolved_profile,
        device=device, out_dir=out_dir, onnx_path=onnx_path,
        n_eval_deals=n_eval_deals, elapsed_s=elapsed_total(),
        eval_vs_builtin=eval_vs_builtin, eval_vs_model=eval_vs_model,
    )
    _save_latest(last_schedule_lr)
    if not best_path.exists():
        save_checkpoint(
            best_path, model, num_players, stage="gumbel_az", profile=resolved_profile,
            iter=state.iter_idx, total_games=state.total_games, total_steps=state.total_samples,
            elapsed_sec=round(elapsed_total(), 1),
        )

    print(f"\n=== [3/4] Exporting Final ONNX Model -> {onnx_path} ===")
    export_to_onnx(best_path, onnx_path)
    print(
        f"[AZ-{num_players}P] Completed {state.total_games:,} games ({state.total_samples:,} decisions) "
        f"in {elapsed_total()/60:.1f} min -> {best_path} & {onnx_path}"
    )

    if not skip_eval:
        print(f"\n=== [4/4] Running 4-Layer Benchmark ({num_players}P) ===")
        run_benchmark(best_path, num_players=num_players, deals=bench_deals, device_str=device_str)

    return best_path


def main() -> None:
    default_players = int(os.environ.get("NUM_PLAYERS", "2"))
    default_profile = os.environ.get("PROFILE", "auto")

    p = argparse.ArgumentParser(
        description="End-to-end Splendor From-Scratch Gumbel AlphaZero training, ONNX export & 4-layer benchmark"
    )
    p.add_argument(
        "num_players",
        nargs="?",
        type=int,
        default=default_players,
        choices=[2, 3, 4],
        help="Player count specialist (2, 3, or 4; default: 2)",
    )
    p.add_argument(
        "profile",
        nargs="?",
        type=str,
        default=default_profile,
        choices=["auto", "1m", "3m", "8m"],
        help="Model scale preset (auto, 1m, 3m, 8m; default: auto)",
    )
    p.add_argument("--hours", type=float, default=_env_float("HOURS"), help="Wall-clock budget in hours")
    p.add_argument("--max-iters", type=int, default=_env_int("MAX_ITERS"), help="Stop after N iterations")
    p.add_argument("--num-envs", type=int, default=_env_int("NUM_ENVS"), help="Override parallel self-play envs")
    p.add_argument("--num-sims", type=int, default=_env_int("NUM_SIMS"), help="Override Gumbel MCTS sims/move")
    p.add_argument("--samples-per-iter", type=int, default=None)
    p.add_argument("--train-steps", type=int, default=None)
    p.add_argument("--eval-every-sec", type=float, default=None)
    p.add_argument(
        "--save-every-sec",
        type=float,
        default=_env_float("SAVE_EVERY_SEC"),
        help=f"Minimum seconds between latest.pt checkpoint saves (0 = every iter, default: {int(DEFAULT_SAVE_EVERY_SEC)})",
    )
    p.add_argument("--eval-deals", type=int, default=None)
    p.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=_env_resume(),
        help="Resume latest run id (no value) or specific run id (e.g. --resume 2 -> checkpoints/az_p<N>_2)",
    )
    p.add_argument("--deals", type=int, default=50, help="Duplicate deals for final 4-layer benchmark")
    p.add_argument("--skip-build", action="store_true", help="Skip Rust PyO3 maturin build step")
    p.add_argument("--skip-eval", action="store_true", help="Skip final 4-layer benchmark")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--onnx-output", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    run_train(
        num_players=args.num_players,
        profile_name=args.profile,
        hours=args.hours,
        max_iters=args.max_iters,
        output_dir=args.output_dir,
        onnx_output=args.onnx_output,
        resume=args.resume,
        num_envs=args.num_envs,
        num_sims=args.num_sims,
        samples_per_iter=args.samples_per_iter,
        train_steps_per_iter=args.train_steps,
        eval_every_sec=args.eval_every_sec,
        save_every_sec=args.save_every_sec,
        eval_deals=args.eval_deals,
        bench_deals=args.deals,
        skip_build=args.skip_build,
        skip_eval=args.skip_eval,
        seed=args.seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
