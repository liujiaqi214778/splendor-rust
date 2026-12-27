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
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_onnx import export_to_onnx
from model import (
    ACTION_DIM,
    AUX_DIM,
    OBS_DIM,
    VALUE_DIM,
    SplendorTransformer,
    default_onnx_filename,
    detect_hardware_profile,
    load_checkpoint,
    resolve_run_dir,
    save_checkpoint,
    select_device,
)

TRAIN_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAIN_DIR.parent.parent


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
        eval_every_sec=1800.0,
        eval_deals=64,
    ),
    # ~8.1M Entity Transformer — 16GB GPU (RTX 5070 Ti / 4070 Ti), 2x512 double-buffered, replay ratio = 1.50x
    "8m": TrainProfile(
        model_preset="8m",
        default_hours=24.0,
        num_envs=1024,
        num_sims=64,
        max_considered=8,
        buffer_capacity=1_500_000,
        samples_per_iter=32_768,
        train_steps_per_iter=48,
        batch_size=1024,
        lr=6.0e-4,
        min_lr=6.0e-5,
        eval_every_sec=1800.0,
        eval_deals=64,
    ),
}


class ReplayBuffer:
    """Memory-efficient circular replay buffer stored in host RAM."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.obs = np.empty((capacity, OBS_DIM), dtype=np.float32)
        self.mask = np.empty((capacity, ACTION_DIM), dtype=np.bool_)
        self.pi = np.empty((capacity, ACTION_DIM), dtype=np.float32)
        self.val = np.empty((capacity, VALUE_DIM), dtype=np.float32)
        self.aux = np.empty((capacity, AUX_DIM), dtype=np.float32)
        self.ptr = 0
        self.size = 0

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
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.mask[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.pi[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.val[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.aux[idx]).to(device, non_blocking=True),
        )


def _infer_autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return contextlib.nullcontext()


def _train_autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    # Keep MPS backward in FP32 for exact numerical stability; inference stays FP16
    return contextlib.nullcontext()


def _elo_delta_from_score(score: float, num_players: int) -> float:
    baseline = 1.0 / max(num_players, 2)
    if score >= baseline:
        p = 0.5 + 0.5 * (score - baseline) / max(1.0 - baseline, 1e-6)
    else:
        p = 0.5 * score / max(baseline, 1e-6)
    p = min(max(p, 0.01), 0.99)
    return 400.0 * math.log10(p / (1.0 - p))


def _build_rust_engine() -> None:
    manifest = REPO_ROOT / "crates" / "engine-py" / "Cargo.toml"
    env = os.environ.copy()
    home = Path.home()
    extra_bins = [str(p) for p in (home / ".cargo" / "bin", home / ".local" / "bin") if p.is_dir()]
    if extra_bins:
        cur = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(extra_bins + ([cur] if cur else []))

    py_dir = Path(sys.executable).resolve().parent
    maturin_cmd: list[str] | None = None
    for name in ("maturin", "maturin.exe"):
        candidate = py_dir / name
        if candidate.is_file():
            maturin_cmd = [str(candidate)]
            break
    if maturin_cmd is None:
        found = shutil.which("maturin", path=env.get("PATH"))
        maturin_cmd = [found] if found else ["uv", "run", "maturin"]

    cmd = maturin_cmd + ["develop", "--uv", "--release", "--manifest-path", str(manifest)]
    subprocess.run(cmd, cwd=str(TRAIN_DIR), env=env, check=True)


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

    preview_params = SplendorTransformer.from_preset(prof.model_preset).count_parameters()
    onnx_path = Path(onnx_output or (REPO_ROOT / "models" / default_onnx_filename(num_players, preview_params)))

    budget_tag = f" (hours={hours})" if hours is not None else f" (hours={prof.default_hours})"
    if max_iters is not None:
        budget_tag = f" (max_iters={max_iters})"
    resume_tag = f" [resume id={run_id}]" if (is_resuming and run_id > 0) else (
        f" [new run id={run_id}]" if run_id > 0 else ""
    )

    print(f"=== Splendor {num_players}P Gumbel AlphaZero (From Scratch) ===")
    print(f"    Profile     : {resolved_profile}{budget_tag}{resume_tag}")
    print(f"    Checkpoints : {out_dir}")
    print(f"    ONNX Output : {onnx_path}")
    print()

    if not skip_build:
        print("=== [1/4] Building Rust PyO3 Batched Gumbel MCTS Engine (release) ===")
        _build_rust_engine()

    # Import after maturin build so freshly compiled native extension is loaded
    import boardgame_engine_py as engine
    from evaluate import eval_vs_builtin, eval_vs_model, run_benchmark

    target_hours = prof.default_hours if hours is None else hours
    target_secs = max(1.0, target_hours * 3600.0)
    n_envs = num_envs or prof.num_envs
    n_sims = num_sims or prof.num_sims
    max_considered = min(prof.max_considered, max(4, n_sims // 2))
    samp_per_iter = samples_per_iter or prof.samples_per_iter
    steps_per_iter = train_steps_per_iter or prof.train_steps_per_iter
    eval_interval = prof.eval_every_sec if eval_every_sec is None else eval_every_sec
    n_eval_deals = eval_deals or prof.eval_deals

    milestone_dir = out_dir / "milestones"
    out_dir.mkdir(parents=True, exist_ok=True)
    milestone_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    iter_idx = 0
    total_games = 0
    total_samples = 0
    total_grad_steps = 0
    prior_elapsed = 0.0
    running_elo = 800.0
    best_elo = -1e9
    milestone_count = 0
    history: list[dict] = []
    prev_milestone_path: Path | None = None

    if is_resuming and latest_path.exists():
        print(f"[AZ-{num_players}P] Resuming from {latest_path}")
        model, ckpt = load_checkpoint(latest_path, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=prof.lr, weight_decay=1e-2)
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            for pg in optimizer.param_groups:
                pg["weight_decay"] = 1e-2
        iter_idx = int(ckpt.get("iter", 0))
        total_games = int(ckpt.get("total_games", 0))
        total_samples = int(ckpt.get("total_steps", 0))
        total_grad_steps = int(ckpt.get("total_grad_steps", 0))
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        running_elo = float(ckpt.get("running_elo", 800.0))
        best_elo = float(ckpt.get("best_elo", -1e9))
        milestone_count = int(ckpt.get("milestone_count", 0))
        existing_ms = sorted(milestone_dir.glob("m*.pt"))
        if existing_ms:
            prev_milestone_path = existing_ms[-1]
        metrics_file = out_dir / "training_metrics.json"
        if metrics_file.exists():
            history = json.loads(metrics_file.read_text(encoding="utf-8"))
    else:
        if is_resuming:
            print(f"[AZ-{num_players}P] Warning: {latest_path} not found; starting fresh in {out_dir}")
        model = SplendorTransformer.from_preset(prof.model_preset).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=prof.lr, weight_decay=1e-2)

    onnx_path = Path(onnx_output or (REPO_ROOT / "models" / default_onnx_filename(num_players, model.count_parameters())))

    # CUDA-only torch.compile with CUDA Graphs (`reduce-overhead`); MPS/CPU stay eager.
    # Separate handles keep static shapes clean for self-play inference vs gradient updates,
    # while `model` stays uncompiled for clean checkpoints, ONNX export, and variable-shape eval.
    infer_model: nn.Module = model
    train_model: nn.Module = model
    use_cuda_compile = False
    compile_tag = "off"
    if device.type == "cuda" and hasattr(torch, "compile"):
        try:
            infer_model = torch.compile(model, mode="reduce-overhead")
            train_model = torch.compile(model, mode="reduce-overhead")
            use_cuda_compile = True
            compile_tag = "cuda-reduce-overhead"
        except Exception as exc:
            print(f"[AZ-{num_players}P] Warning: torch.compile(reduce-overhead) unavailable ({exc}); using eager mode.")

    buf = ReplayBuffer(prof.buffer_capacity)

    # Double-buffered self-play pools: overlap Rust Rayon tree stepping with GPU forward passes.
    use_double_buf = n_envs >= 2
    if use_double_buf:
        pool_envs = max(1, n_envs // 2)
        n_envs = pool_envs * 2
        sp_pools = [
            engine.GumbelSelfPlayPool(
                num_envs=pool_envs,
                num_players=num_players,
                num_sims=n_sims,
                max_considered=max_considered,
                c_visit=50.0,
                c_scale=0.1,
                color_augment=True,
                seed=seed + iter_idx * 997 + p_idx * 100_003,
            )
            for p_idx in range(2)
        ]
        envs_tag = f"{n_envs} (2x{pool_envs} double-buf)"
    else:
        pool_envs = n_envs
        sp_pools = [
            engine.GumbelSelfPlayPool(
                num_envs=n_envs,
                num_players=num_players,
                num_sims=n_sims,
                max_considered=max_considered,
                c_visit=50.0,
                c_scale=0.1,
                color_augment=True,
                seed=seed + iter_idx * 997,
            )
        ]
        envs_tag = f"{n_envs}"

    pending_obs = [p.current_obs() for p in sp_pools]
    obs_stage = (
        torch.empty((pool_envs, OBS_DIM), dtype=torch.float32, pin_memory=True)
        if device.type == "cuda"
        else None
    )
    sp_executor = ThreadPoolExecutor(max_workers=1) if use_double_buf else None

    def _step_pool_and_fetch(pool_idx: int, logits_np: np.ndarray, val_np: np.ndarray):
        step_res = sp_pools[pool_idx].step(logits_np, val_np)
        next_obs = sp_pools[pool_idx].current_obs()
        return step_res, next_obs

    def _mark_cudagraph_step() -> None:
        if use_cuda_compile and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

    print(f"=== [2/4] Training Entity Transformer via Gumbel AlphaZero ({num_players}P) ===")
    print(
        f"[AZ-{num_players}P] profile={resolved_profile} device={device} compile={compile_tag} "
        f"params={model.count_parameters():,} (d={model.d_model}, L={model.num_layers}) | "
        f"envs={envs_tag} sims={n_sims} buf={prof.buffer_capacity:,} | "
        f"budget={'%d iters' % max_iters if max_iters else f'{target_hours:.2f}h'}"
    )

    t_wall_start = time.perf_counter()
    last_eval_t = t_wall_start

    def _elapsed_total() -> float:
        return prior_elapsed + (time.perf_counter() - t_wall_start)

    def _update_lr(progress: float) -> float:
        p = min(max(progress, 0.0), 1.0)
        if p < 0.02:
            lr_now = prof.lr * max(0.1, p / 0.02)
        else:
            cos_p = (p - 0.02) / 0.98
            lr_now = prof.min_lr + 0.5 * (prof.lr - prof.min_lr) * (1.0 + math.cos(math.pi * cos_p))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        return lr_now

    def _run_checkpoint_eval(tag_iter: int, elapsed_s: float) -> None:
        nonlocal running_elo, best_elo, milestone_count, prev_milestone_path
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

        if prev_milestone_path is not None and prev_milestone_path.exists():
            prev_model, _ = load_checkpoint(prev_milestone_path, device)
            r_prev = eval_vs_model(
                model, prev_model, num_deals=n_eval_deals, num_players=num_players,
                hero_sims=0, opp_sims=0, seed=40000 + tag_iter, device=device,
            )
            prev_score = r_prev["win_rate"] + (1.0 / num_players) * r_prev["draw_rate"]
            vs_prev_wr = r_prev["win_rate"]
            if strong_score >= 0.85:
                running_elo = running_elo + _elo_delta_from_score(prev_score, num_players)
            else:
                running_elo = 1000.0 + _elo_delta_from_score(strong_score, num_players)
        else:
            running_elo = 1000.0 + _elo_delta_from_score(strong_score, num_players)

        eval_payload = {
            "num_players": num_players,
            "vs_strong_win_rate": round(r_strong["win_rate"], 4),
            "vs_strong_draw_rate": round(r_strong["draw_rate"], 4),
            "vs_strong_avg_rounds": round(r_strong["avg_rounds"], 2),
            "vs_strong_avg_win_rounds": round(r_strong["avg_win_rounds"], 2),
            "value_mse": round(r_strong["value_mse"], 4),
            "value_brier": round(r_strong["value_brier"], 4),
            "est_elo": round(running_elo, 1),
        }
        if vs_prev_wr is not None:
            eval_payload["vs_prev_milestone_win_rate"] = round(vs_prev_wr, 4)
        if vs_hmcts_wr is not None:
            eval_payload["vs_hmcts_16sim_win_rate"] = round(vs_hmcts_wr, 4)

        is_best = running_elo >= best_elo or not best_path.exists()
        if is_best:
            best_elo = running_elo
            save_checkpoint(
                best_path, model, num_players, stage="gumbel_az", profile=resolved_profile,
                iter=tag_iter, total_games=total_games, total_steps=total_samples,
                total_grad_steps=total_grad_steps, elapsed_sec=round(elapsed_s, 1),
                running_elo=round(running_elo, 1), best_elo=round(best_elo, 1),
                eval=eval_payload,
            )
            export_to_onnx(best_path, onnx_path)

        milestone_count += 1
        ms_path = milestone_dir / f"m{milestone_count:03d}_g{total_games}.pt"
        save_checkpoint(
            ms_path, model, num_players, stage="gumbel_az_milestone", profile=resolved_profile,
            iter=tag_iter, total_games=total_games, total_steps=total_samples,
            running_elo=round(running_elo, 1), eval=eval_payload,
        )
        prev_milestone_path = ms_path

        history.append({
            "iter": tag_iter,
            "elapsed_min": round(elapsed_s / 60.0, 2),
            "games": total_games,
            "samples": total_samples,
            **eval_payload,
        })
        (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        prev_str = f" | vs Prev: {vs_prev_wr*100:5.1f}%" if vs_prev_wr is not None else ""
        hm_str = f" | vs HMCTS(16): {vs_hmcts_wr*100:5.1f}%" if vs_hmcts_wr is not None else ""
        print(
            f"  >>> [Eval {num_players}P @ iter {tag_iter:04d} | {elapsed_s/60:5.1f}m | {total_games:,} games] "
            f"vs Strong1Ply: {r_strong['win_rate']*100:5.1f}% (win_rnd={r_strong['avg_win_rounds']:.1f}, "
            f"brier={r_strong['value_brier']:.3f}){hm_str}{prev_str} | EstElo={running_elo:6.0f}"
            f"{' ★ BEST' if is_best else ''}"
        )

    try:
        while True:
            elapsed_now = _elapsed_total()
            if max_iters is not None and iter_idx >= max_iters:
                break
            if max_iters is None and elapsed_now >= target_secs:
                break

            iter_idx += 1
            t_iter = time.perf_counter()

            # 1. Batched Determinized Gumbel MCTS Self-Play (double-buffered CPU/GPU overlap)
            model.eval()
            collected = 0
            iter_games = 0
            iter_rounds = 0
            iter_nn_evals = 0
            oos_obs_chunks: list[np.ndarray] = []
            oos_val_chunks: list[np.ndarray] = []

            def _ingest_step_result(step_res) -> None:
                nonlocal collected, iter_games, iter_rounds
                s_obs, s_mask, s_pi, s_val, s_aux, dg, dr = step_res
                if len(s_obs) > 0:
                    if sum(len(c) for c in oos_obs_chunks) < 2048:
                        oos_obs_chunks.append(s_obs)
                        oos_val_chunks.append(s_val)
                    buf.push(s_obs, s_mask, s_pi, s_val, s_aux)
                    collected += len(s_obs)
                iter_games += dg
                iter_rounds += dr

            def _nn_forward_batch(obs_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                nonlocal iter_nn_evals
                if obs_stage is not None:
                    obs_stage.copy_(torch.from_numpy(obs_np))
                    obs_t = obs_stage.to(device, non_blocking=True)
                else:
                    obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
                _mark_cudagraph_step()
                with _infer_autocast(device):
                    logits_t, val_t, _ = infer_model(obs_t)
                iter_nn_evals += len(obs_np)
                return logits_t.float().cpu().numpy(), val_t.float().cpu().numpy()

            with torch.no_grad():
                if sp_executor is not None:
                    cur = 0
                    in_flight: tuple[int, Future] | None = None
                    while collected < samp_per_iter:
                        # GPU forward on pool[cur] overlaps with Rust Rayon stepping on pool[1 - cur]
                        logits_np, val_np = _nn_forward_batch(pending_obs[cur])
                        if in_flight is not None:
                            other_idx, fut = in_flight
                            step_res, next_obs = fut.result()
                            pending_obs[other_idx] = next_obs
                            _ingest_step_result(step_res)
                        in_flight = (cur, sp_executor.submit(_step_pool_and_fetch, cur, logits_np, val_np))
                        cur = 1 - cur
                    if in_flight is not None:
                        other_idx, fut = in_flight
                        step_res, next_obs = fut.result()
                        pending_obs[other_idx] = next_obs
                        _ingest_step_result(step_res)
                else:
                    while collected < samp_per_iter:
                        logits_np, val_np = _nn_forward_batch(pending_obs[0])
                        step_res, next_obs = _step_pool_and_fetch(0, logits_np, val_np)
                        pending_obs[0] = next_obs
                        _ingest_step_result(step_res)

                oos_v_mse = 0.0
                if oos_obs_chunks:
                    o_x = torch.from_numpy(np.concatenate(oos_obs_chunks)[:2048]).to(device)
                    o_y = torch.from_numpy(np.concatenate(oos_val_chunks)[:2048]).to(device)
                    with _infer_autocast(device):
                        _, o_pv, _ = model(o_x)
                    oos_v_mse = F.mse_loss(o_pv.float()[:, :num_players], o_y[:, :num_players]).item()

            total_games += iter_games
            total_samples += collected
            t_sp = time.perf_counter() - t_iter

            # 2. Supervised Transformer Update on Replay Buffer
            progress = (iter_idx / max_iters) if max_iters else (_elapsed_total() / target_secs)
            lr_now = _update_lr(progress)

            model.train()
            pi_sum = v_sum = aux_sum = ent_sum = 0.0
            actual_steps = steps_per_iter if buf.size >= prof.batch_size else 0
            for _ in range(actual_steps):
                b_obs, b_mask, b_pi, b_val, b_aux = buf.sample(prof.batch_size, rng, device)
                _mark_cudagraph_step()
                with _train_autocast(device):
                    logits, pred_v, pred_aux = train_model(b_obs)
                masked = model.mask_logits(logits.float(), b_mask)
                log_p = F.log_softmax(masked, dim=-1)
                pi_loss = -(b_pi * log_p).sum(dim=-1).mean()

                pv = pred_v.float()
                v_loss = F.mse_loss(pv[:, :num_players], b_val[:, :num_players])
                if num_players < VALUE_DIM:
                    v_loss = v_loss + 0.05 * (pv[:, num_players:] ** 2).mean()
                aux_loss = F.mse_loss(pred_aux.float(), b_aux)

                loss = pi_loss + 0.5 * v_loss + 0.15 * aux_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                pi_sum += pi_loss.item()
                v_sum += v_loss.item()
                aux_sum += aux_loss.item()
                with torch.no_grad():
                    p_probs = log_p.exp()
                    ent_sum += -(p_probs * log_p.clamp(min=-20.0)).sum(dim=-1).mean().item()
                total_grad_steps += 1

            t_tot = time.perf_counter() - t_iter
            denom = max(actual_steps, 1)
            avg_rnd = (iter_rounds / iter_games) if iter_games > 0 else 0.0
            eval_per_sec = iter_nn_evals / max(t_sp, 1e-3)
            games_per_sec = iter_games / max(t_tot, 1e-3)

            print(
                f"Iter {iter_idx:04d} | {_elapsed_total()/60:5.1f}m | games={total_games:7,d} ({games_per_sec:4.1f}/s) "
                f"buf={buf.size:7,d} | sp_rnd={avg_rnd:4.1f} evals/s={eval_per_sec:6,.0f} | "
                f"pi={pi_sum/denom:.3f} v={v_sum/denom:.3f}(oos={oos_v_mse:.3f}) aux={aux_sum/denom:.3f} "
                f"ent={ent_sum/denom:.2f} lr={lr_now:.1e}"
            )

            save_checkpoint(
                latest_path, model, num_players, stage="gumbel_az", profile=resolved_profile,
                iter=iter_idx, total_games=total_games, total_steps=total_samples,
                total_grad_steps=total_grad_steps, elapsed_sec=round(_elapsed_total(), 1),
                running_elo=round(running_elo, 1), best_elo=round(best_elo, 1),
                milestone_count=milestone_count, optimizer_state=optimizer.state_dict(),
            )

            now_t = time.perf_counter()
            if eval_interval > 0 and (now_t - last_eval_t >= eval_interval):
                _run_checkpoint_eval(iter_idx, _elapsed_total())
                last_eval_t = time.perf_counter()
    finally:
        if sp_executor is not None:
            sp_executor.shutdown(wait=True)

    _run_checkpoint_eval(iter_idx, _elapsed_total())
    if not best_path.exists():
        save_checkpoint(
            best_path, model, num_players, stage="gumbel_az", profile=resolved_profile,
            iter=iter_idx, total_games=total_games, total_steps=total_samples,
            elapsed_sec=round(_elapsed_total(), 1),
        )

    print(f"\n=== [3/4] Exporting Final ONNX Model -> {onnx_path} ===")
    export_to_onnx(best_path, onnx_path)

    print(
        f"[AZ-{num_players}P] Completed {total_games:,} games ({total_samples:,} decisions) "
        f"in {_elapsed_total()/60:.1f} min -> {best_path} & {onnx_path}"
    )

    if not skip_eval:
        print(f"\n=== [4/4] Running 4-Layer Benchmark ({num_players}P) ===")
        run_benchmark(best_path, num_players=num_players, deals=bench_deals, device_str=device_str)

    return best_path


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else None


def _env_resume() -> str | None:
    raw = os.environ.get("RESUME", "").strip()
    if not raw or raw == "0":
        return None
    if raw.lower() in ("latest", "true"):
        return "latest"
    return raw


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
        eval_deals=args.eval_deals,
        bench_deals=args.deals,
        skip_build=args.skip_build,
        skip_eval=args.skip_eval,
        seed=args.seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
