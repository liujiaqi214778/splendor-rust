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
    atomic_write_text,
    build_rust_engine,
    compute_step_cosine_lr,
    env_float as _env_float,
    env_int as _env_int,
    env_resume as _env_resume,
    train_autocast as _train_autocast,
)
from export_onnx import export_to_onnx
from model import (
    SplendorTransformer,
    default_onnx_filename,
    detect_hardware_profile,
    load_checkpoint,
    resolve_run_dir,
    save_checkpoint,
    select_device,
)
from replay_buffer import ReplayBuffer
from self_play import SelfPlayRunner, SelfPlayStats, mark_cudagraph_step as _mark_cudagraph_step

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
class TrainStepStats:
    actual_steps: int
    pi_loss: float
    val_loss: float
    aux_loss: float
    entropy: float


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
