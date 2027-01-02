#!/usr/bin/env python3
"""Cross-platform DeepMind R-NaD (Regularized Nash Dynamics) trainer for 2–10P Texas Hold'em.

End-to-end pipeline (build Rust PyO3 engine -> train R-NaD policy+value net -> export ONNX -> benchmark):
  uv run python train.py 2                    # Auto profile (CUDA -> 3m, MPS -> 1m), 2P Heads-Up
  uv run python train.py 6 3m --hours 24      # 6-Max specialist -> models/holdem_rnad_p6_3m.onnx
  uv run python train.py 10 1m --hours 2      # 10-Max full ring on Apple M5
  uv run python train.py 2 8m --resume        # Resume latest run id (checkpoints/rnad_p2_<latest>)
  uv run python train.py 2 8m --resume 2      # Resume specific run id (checkpoints/rnad_p2_2)
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
import os
import time
from dataclasses import dataclass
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
    infer_autocast as _infer_autocast,
    train_autocast as _train_autocast,
)
from export_onnx import export_to_onnx
from model import (
    ACTION_DIM,
    OBS_DIM,
    HoldemNet,
    default_onnx_filename,
    detect_hardware_profile,
    load_checkpoint,
    resolve_run_dir,
    save_checkpoint,
    select_device,
)

TRAIN_DIR = Path(__file__).resolve().parent
REWARD_SCALE_BB = 10.0  # Normalize chip EV (in BB) for stable value/advantage gradients
DEFAULT_SAVE_EVERY_SEC = 300.0


@dataclass(frozen=True)
class TrainProfile:
    model_preset: str
    default_hours: float
    num_envs: int
    steps_per_iter: int
    mini_batch_size: int
    epochs_per_iter: int
    lr: float
    min_lr: float
    lr_decay_steps: int
    eta_reg: float          # R-NaD KL reward regularization weight
    ema_tau: float          # Target network EMA rate
    rnad_sync_iters: int    # Outer fixed-point sync interval (reg_model <- target_model)
    eval_every_sec: float
    eval_deals: int


TRAIN_PROFILES: dict[str, TrainProfile] = {
    # ~1.0M ResSwiGLU — Apple M5 16GB MPS (~2h), 2x512 double-buffered
    "1m": TrainProfile(
        model_preset="1m",
        default_hours=2.0,
        num_envs=1024,
        steps_per_iter=16_384,
        mini_batch_size=1024,
        epochs_per_iter=2,
        lr=4.0e-4,
        min_lr=5.0e-5,
        lr_decay_steps=10_000,
        eta_reg=0.20,
        ema_tau=0.005,
        rnad_sync_iters=100,
        eval_every_sec=600.0,
        eval_deals=200,
    ),
    # ~3.4M ResSwiGLU — GPU (~4 GB VRAM), 2x1024 double-buffered
    "3m": TrainProfile(
        model_preset="3m",
        default_hours=24.0,
        num_envs=2048,
        steps_per_iter=32_768,
        mini_batch_size=2048,
        epochs_per_iter=2,
        lr=3.0e-4,
        min_lr=3.0e-5,
        lr_decay_steps=96_000,
        eta_reg=0.20,
        ema_tau=0.003,
        rnad_sync_iters=150,
        eval_every_sec=1200.0,
        eval_deals=300,
    ),
    # ~8.0M ResSwiGLU — 16GB GPU (RTX 5070 Ti / 4070 Ti), 2x1024 double-buffered
    "8m": TrainProfile(
        model_preset="8m",
        default_hours=24.0,
        num_envs=2048,
        steps_per_iter=49_152,
        mini_batch_size=2048,
        epochs_per_iter=2,
        lr=2.5e-4,
        min_lr=2.5e-5,
        lr_decay_steps=120_000,
        eta_reg=0.20,
        ema_tau=0.002,
        rnad_sync_iters=200,
        eval_every_sec=1200.0,
        eval_deals=300,
    ),
}


def _build_rust_engine() -> None:
    build_rust_engine(TRAIN_DIR)


def _compute_rnad_vtrace_targets(
    episode_ids: np.ndarray,
    seats: np.ndarray,
    rewards_norm: np.ndarray,
    values: np.ndarray,
    log_pi: np.ndarray,
    log_pi_reg: np.ndarray,
    behav_probs: np.ndarray,
    eta_reg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-seat backward V-trace with R-NaD reward transformation (Perolat et al., Science 2022).

    Groups steps belonging to the same `(episode_id, seat)` in chronological order, applies:
      r_tilde_t = r_env_t - eta * (log pi(a_t|s_t) - log pi_reg(a_t|s_t))
    and computes V-trace returns `v_target` and advantages `adv` with importance weights `rho`.
    """
    n = len(episode_ids)
    v_target = np.empty(n, dtype=np.float32)
    adv = np.empty(n, dtype=np.float32)
    rho = np.minimum(1.0, np.exp(log_pi) / np.maximum(behav_probs, 1e-6)).astype(np.float32)
    reg_pen = -eta_reg * (log_pi - log_pi_reg)

    # Group indices by (episode_id, seat); steps within each episode arrive in exact order.
    trajs: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        key = (int(episode_ids[i]), int(seats[i]))
        trajs.setdefault(key, []).append(i)

    for idxs in trajs.values():
        g_next = 0.0
        v_next = 0.0
        last_pos = len(idxs) - 1
        for pos in range(last_pos, -1, -1):
            i = idxs[pos]
            r_env = float(rewards_norm[i]) if pos == last_pos else 0.0
            r_tilde = r_env + float(reg_pen[i])
            v_i = float(values[i])
            r_i = float(rho[i])
            td = r_tilde + v_next - v_i
            g_i = v_i + r_i * td + r_i * (g_next - v_next)
            v_target[i] = g_i
            adv[i] = (r_tilde + g_next) - v_i
            g_next = g_i
            v_next = v_i

    return v_target, adv, rho


def _neurd_policy_loss(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    actions: torch.Tensor,
    adv: torch.Tensor,
    rho: torch.Tensor,
    log_pi_reg_all: torch.Tensor,
    eta_reg: float,
    beta_clip: float = 2.0,
    adv_clip: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepMind NeuRD (Neural Replicator Dynamics) thresholded logit policy loss + KL anchor."""
    mask_f = legal_mask.float()
    legal_cnt = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean_logit = (logits * mask_f).sum(dim=-1, keepdim=True) / legal_cnt
    centered = (logits - mean_logit) * mask_f

    act_logit = centered.gather(1, actions.unsqueeze(1)).squeeze(1)
    clipped_adv = adv.clamp(-adv_clip, adv_clip)
    # Thresholding prevents unbounded logit drift while preserving Nash fixed points
    can_update = ((clipped_adv > 0.0) & (act_logit < beta_clip)) | (
        (clipped_adv < 0.0) & (act_logit > -beta_clip)
    )
    neurd_term = -(rho * clipped_adv * act_logit * can_update.float()).mean()

    masked_logits = HoldemNet.mask_logits(logits, legal_mask)
    log_p = F.log_softmax(masked_logits, dim=-1)
    probs = log_p.exp()
    # Legal-only KL(pi || pi_reg) and entropy
    kl = (probs * (log_p - log_pi_reg_all).clamp(-20.0, 20.0) * mask_f).sum(dim=-1).mean()
    entropy = -(probs * log_p.clamp(min=-20.0) * mask_f).sum(dim=-1).mean()
    return neurd_term + 0.1 * eta_reg * kl, entropy


@torch.no_grad()
def _ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)


def run_train(
    num_players: int = 2,
    profile_name: str = "auto",
    hours: float | None = None,
    max_iters: int | None = None,
    output_dir: str | Path | None = None,
    onnx_output: str | Path | None = None,
    resume: str | None = None,
    num_envs: int | None = None,
    steps_per_iter: int | None = None,
    eval_every_sec: float | None = None,
    save_every_sec: float | None = None,
    eval_deals: int | None = None,
    bench_deals: int = 250,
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

    preview_params = HoldemNet.from_preset(prof.model_preset).count_parameters()
    onnx_path = Path(onnx_output or (REPO_ROOT / "models" / "holdem" / default_onnx_filename(num_players, preview_params)))

    budget_tag = f" (hours={hours})" if hours is not None else f" (hours={prof.default_hours})"
    if max_iters is not None:
        budget_tag = f" (max_iters={max_iters})"
    resume_tag = f" [resume id={run_id}]" if (is_resuming and run_id > 0) else (
        f" [new run id={run_id}]" if run_id > 0 else ""
    )

    print(f"=== Texas Hold'em {num_players}P R-NaD (Regularized Nash Dynamics) ===")
    print(f"    Profile     : {resolved_profile}{budget_tag}{resume_tag}")
    print(f"    Checkpoints : {out_dir}")
    print(f"    ONNX Output : {onnx_path}")
    print()

    if not skip_build:
        print("=== [1/4] Building Rust PyO3 Hold'em R-NaD Engine (release) ===")
        _build_rust_engine()

    import boardgame_engine_py as engine
    from evaluate import eval_vs_builtin, eval_vs_model, run_benchmark

    target_hours = prof.default_hours if hours is None else hours
    target_secs = max(1.0, target_hours * 3600.0)
    n_envs = num_envs or prof.num_envs
    n_steps_iter = steps_per_iter or prof.steps_per_iter
    eval_interval = prof.eval_every_sec if eval_every_sec is None else eval_every_sec
    save_interval = DEFAULT_SAVE_EVERY_SEC if save_every_sec is None else save_every_sec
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
    total_hands = 0
    total_steps = 0
    total_grad_steps = 0
    prior_elapsed = 0.0
    best_mbb = -1e9
    milestone_count = 0
    history: list[dict] = []
    prev_milestone_path: Path | None = None
    did_resume = False
    saved_lr_total_steps: int | None = None
    saved_last_lr: float | None = None
    resumed_train_iters = 0

    if is_resuming and latest_path.exists():
        print(f"[RNaD-{num_players}P] Resuming from {latest_path}")
        model, ckpt = load_checkpoint(latest_path, device)
        target_model = copy.deepcopy(model).eval()
        reg_model = copy.deepcopy(model).eval()
        if "target_state" in ckpt:
            target_model.load_state_dict(ckpt["target_state"])
        if "reg_state" in ckpt:
            reg_model.load_state_dict(ckpt["reg_state"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=prof.lr, weight_decay=1e-4)
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        did_resume = True
        iter_idx = int(ckpt.get("iter", 0))
        total_hands = int(ckpt.get("total_hands", 0))
        total_steps = int(ckpt.get("total_steps", 0))
        total_grad_steps = int(ckpt.get("total_grad_steps", 0))
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        best_mbb = float(ckpt.get("best_mbb", -1e9))
        milestone_count = int(ckpt.get("milestone_count", 0))
        if ckpt.get("lr_total_steps") is not None:
            saved_lr_total_steps = int(ckpt["lr_total_steps"])
        if ckpt.get("last_lr") is not None:
            saved_last_lr = float(ckpt["last_lr"])
        elif "optimizer_state" in ckpt and optimizer.param_groups:
            saved_last_lr = float(optimizer.param_groups[0]["lr"])
        existing_ms = sorted(milestone_dir.glob("m*.pt"))
        if existing_ms:
            prev_milestone_path = existing_ms[-1]
        metrics_file = out_dir / "training_metrics.json"
        if metrics_file.exists():
            history = json.loads(metrics_file.read_text(encoding="utf-8"))
    else:
        model = HoldemNet.from_preset(prof.model_preset).to(device)
        target_model = copy.deepcopy(model).eval()
        reg_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=prof.lr, weight_decay=1e-4)

    onnx_path = Path(onnx_output or (REPO_ROOT / "models" / "holdem" / default_onnx_filename(num_players, model.count_parameters())))

    # CUDA-only torch.compile(reduce-overhead); MPS/CPU remain eager.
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
            print(f"[RNaD-{num_players}P] Warning: torch.compile unavailable ({exc}); using eager mode.")

    # Double-buffered rollout pools
    use_double_buf = n_envs >= 2
    if use_double_buf:
        pool_envs = max(1, n_envs // 2)
        n_envs = pool_envs * 2
        pools = [
            engine.HoldemRnadPool(
                num_envs=pool_envs,
                num_players=num_players,
                seed=seed + iter_idx * 997 + p_idx * 100_003,
            )
            for p_idx in range(2)
        ]
        envs_tag = f"{n_envs} (2x{pool_envs} double-buf)"
    else:
        pool_envs = n_envs
        pools = [engine.HoldemRnadPool(num_envs=n_envs, num_players=num_players, seed=seed + iter_idx * 997)]
        envs_tag = f"{n_envs}"

    pending = [p.current_obs_and_mask() for p in pools]
    sp_executor = ThreadPoolExecutor(max_workers=1) if use_double_buf else None

    def _step_and_fetch(p_idx: int, acts_np: np.ndarray, probs_np: np.ndarray):
        res = pools[p_idx].step(acts_np, probs_np)
        nxt = pools[p_idx].current_obs_and_mask()
        return res, nxt

    def _mark_cg() -> None:
        if use_cuda_compile and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

    print(f"=== [2/4] Training Hold'em Policy+Value via R-NaD ({num_players}P) ===")
    print(
        f"[RNaD-{num_players}P] profile={resolved_profile} device={device} compile={compile_tag} "
        f"params={model.count_parameters():,} (d={model.d_model}, B={model.num_blocks}) | "
        f"envs={envs_tag} eta={prof.eta_reg} sync={prof.rnad_sync_iters}it | "
        f"budget={'%d iters' % max_iters if max_iters else f'{target_hours:.2f}h'}"
    )

    est_grad_per_iter = max(1, (n_steps_iter // prof.mini_batch_size) * prof.epochs_per_iter)
    if max_iters is not None:
        planned_grad_steps = max(max_iters * est_grad_per_iter, 1)
    else:
        planned_grad_steps = max(
            round(prof.lr_decay_steps * (target_hours / max(prof.default_hours, 1e-6))),
            est_grad_per_iter,
        )
    if saved_lr_total_steps is not None:
        lr_total_steps = max(saved_lr_total_steps, planned_grad_steps)
    else:
        lr_total_steps = max(planned_grad_steps, total_grad_steps + est_grad_per_iter)

    t_wall_start = time.perf_counter()
    last_eval_t = t_wall_start
    last_save_t = t_wall_start
    last_saved_iter = iter_idx
    last_schedule_lr = saved_last_lr if saved_last_lr is not None else prof.lr
    interrupted = False

    def _elapsed_total() -> float:
        return prior_elapsed + (time.perf_counter() - t_wall_start)

    def _save_latest(sched_lr: float) -> None:
        nonlocal last_save_t, last_saved_iter
        save_checkpoint(
            latest_path, model, num_players, stage="rnad", profile=resolved_profile,
            iter=iter_idx, total_hands=total_hands, total_steps=total_steps,
            total_grad_steps=total_grad_steps, elapsed_sec=round(_elapsed_total(), 1),
            best_mbb=round(best_mbb, 1), milestone_count=milestone_count,
            lr_total_steps=lr_total_steps, last_lr=sched_lr,
            target_state=target_model.state_dict(), reg_state=reg_model.state_dict(),
            optimizer_state=optimizer.state_dict(),
        )
        last_saved_iter = iter_idx
        last_save_t = time.perf_counter()

    def _update_lr() -> tuple[float, float]:
        schedule_lr = compute_step_cosine_lr(
            total_grad_steps,
            lr_total_steps,
            prof.lr,
            prof.min_lr,
            warmup_frac=0.0,
            resume_iter=None,
            resume_lr_cap=(saved_last_lr if did_resume else None),
        )
        lr_now = compute_step_cosine_lr(
            total_grad_steps,
            lr_total_steps,
            prof.lr,
            prof.min_lr,
            warmup_frac=0.0,
            resume_iter=(resumed_train_iters if did_resume else None),
            resume_warmup_iters=5,
            resume_lr_cap=(saved_last_lr if did_resume else None),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        return lr_now, schedule_lr

    def _run_checkpoint_eval(tag_iter: int, elapsed_s: float) -> None:
        nonlocal best_mbb, milestone_count, prev_milestone_path
        eval_net = target_model.eval()
        r_heur = eval_vs_builtin(
            eval_net, "heuristic", num_deals=n_eval_deals, num_players=num_players,
            seed=30000 + tag_iter, device=device,
        )
        vs_prev_mbb = None
        if prev_milestone_path is not None and prev_milestone_path.exists():
            prev_m, _ = load_checkpoint(prev_milestone_path, device)
            r_prev = eval_vs_model(
                eval_net, prev_m, num_deals=n_eval_deals, num_players=num_players,
                seed=40000 + tag_iter, device=device,
            )
            vs_prev_mbb = r_prev["mbb_per_hand"]

        eval_payload: dict = {
            "num_players": num_players,
            "vs_heuristic_mbb": round(r_heur["mbb_per_hand"], 1),
            "vs_heuristic_win_rate": round(r_heur["win_rate"], 4),
        }
        if vs_prev_mbb is not None:
            eval_payload["vs_prev_milestone_mbb"] = round(vs_prev_mbb, 1)

        score_metric = r_heur["mbb_per_hand"]
        is_best = score_metric >= best_mbb or not best_path.exists()
        if is_best:
            best_mbb = score_metric
            save_checkpoint(
                best_path, target_model, num_players, stage="rnad", profile=resolved_profile,
                iter=tag_iter, total_hands=total_hands, total_steps=total_steps,
                total_grad_steps=total_grad_steps, elapsed_sec=round(elapsed_s, 1),
                best_mbb=round(best_mbb, 1), eval=eval_payload,
            )
            export_to_onnx(best_path, onnx_path)

        milestone_count += 1
        ms_path = milestone_dir / f"m{milestone_count:03d}_h{total_hands}.pt"
        save_checkpoint(
            ms_path, target_model, num_players, stage="rnad_milestone", profile=resolved_profile,
            iter=tag_iter, total_hands=total_hands, total_steps=total_steps, eval=eval_payload,
        )
        prev_milestone_path = ms_path
        history.append({"iter": tag_iter, "elapsed_min": round(elapsed_s / 60.0, 2), "hands": total_hands, **eval_payload})
        atomic_write_text(out_dir / "training_metrics.json", json.dumps(history, indent=2))

        prev_str = f" | vs Prev: {vs_prev_mbb:+7.1f} mBB/h" if vs_prev_mbb is not None else ""
        print(
            f"  >>> [Eval {num_players}P @ iter {tag_iter:04d} | {elapsed_s/60:5.1f}m | {total_hands:,} hands] "
            f"vs Heuristic: {r_heur['mbb_per_hand']:+7.1f} mBB/h (win={r_heur['win_rate']*100:4.1f}%){prev_str}"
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

            # 1. Double-Buffered Self-Play Hand Collection (sampling behavior policy with 2% uniform floor)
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

            def _sample_batch(obs_np: np.ndarray, mask_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
                mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
                _mark_cg()
                with _infer_autocast(device):
                    logits, _ = infer_model(obs_t)
                masked = HoldemNet.mask_logits(logits.float(), mask_t)
                probs = F.softmax(masked, dim=-1)
                # 2% legal-uniform exploration floor keeps V-trace importance ratios well-conditioned
                legal_f = mask_t.float()
                unif = legal_f / legal_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                behav = 0.98 * probs + 0.02 * unif
                acts = torch.multinomial(behav, num_samples=1).squeeze(-1)
                picked_p = behav.gather(1, acts.unsqueeze(1)).squeeze(1)
                return acts.cpu().numpy().astype(np.int64), picked_p.cpu().numpy().astype(np.float32)

            with torch.no_grad():
                if sp_executor is not None:
                    cur = 0
                    in_flight: tuple[int, Future] | None = None
                    while collected < n_steps_iter:
                        acts_np, probs_np = _sample_batch(*pending[cur])
                        if in_flight is not None:
                            other, fut = in_flight
                            res, nxt = fut.result()
                            pending[other] = nxt
                            _ingest(res)
                        in_flight = (cur, sp_executor.submit(_step_and_fetch, cur, acts_np, probs_np))
                        cur = 1 - cur
                    if in_flight is not None:
                        other, fut = in_flight
                        res, nxt = fut.result()
                        pending[other] = nxt
                        _ingest(res)
                else:
                    while collected < n_steps_iter:
                        acts_np, probs_np = _sample_batch(*pending[0])
                        res, nxt = _step_and_fetch(0, acts_np, probs_np)
                        pending[0] = nxt
                        _ingest(res)

            total_hands += iter_hands
            total_steps += collected
            t_sp = time.perf_counter() - t_iter

            if collected == 0:
                continue

            b_obs_np = np.concatenate(c_obs, axis=0)
            b_mask_np = np.concatenate(c_mask, axis=0)
            b_act_np = np.concatenate(c_act, axis=0)
            b_prob_np = np.concatenate(c_prob, axis=0)
            b_seat_np = np.concatenate(c_seat, axis=0)
            b_ep_np = np.concatenate(c_ep, axis=0)
            b_rew_norm = np.concatenate(c_rew, axis=0) / REWARD_SCALE_BB

            # 2. Compute R-NaD Reward-Transformed V-trace Returns & Advantages
            with torch.no_grad():
                obs_all = torch.from_numpy(b_obs_np).to(device)
                mask_all = torch.from_numpy(b_mask_np).to(device)
                act_all = torch.from_numpy(b_act_np).to(device)
                with _infer_autocast(device):
                    cur_logits, cur_vals = model(obs_all)
                    reg_logits, _ = reg_model(obs_all)
                log_pi_all = F.log_softmax(HoldemNet.mask_logits(cur_logits.float(), mask_all), dim=-1)
                log_reg_all = F.log_softmax(HoldemNet.mask_logits(reg_logits.float(), mask_all), dim=-1)
                log_pi_a = log_pi_all.gather(1, act_all.unsqueeze(1)).squeeze(1).cpu().numpy()
                log_reg_a = log_reg_all.gather(1, act_all.unsqueeze(1)).squeeze(1).cpu().numpy()
                vals_np = cur_vals.float().squeeze(-1).cpu().numpy()

            v_tgt_np, adv_np, rho_np = _compute_rnad_vtrace_targets(
                b_ep_np, b_seat_np, b_rew_norm, vals_np, log_pi_a, log_reg_a, b_prob_np, prof.eta_reg
            )

            v_tgt_all = torch.from_numpy(v_tgt_np).to(device)
            adv_all = torch.from_numpy(adv_np).to(device)
            rho_all = torch.from_numpy(rho_np).to(device)

            # 3. NeuRD Policy + Huber Value Minibatch Updates (step-based cosine LR)
            if did_resume:
                resumed_train_iters += 1
            lr_now, schedule_lr = _update_lr()
            model.train()
            mbs = prof.mini_batch_size
            n_tot = len(b_obs_np)
            pi_sum = v_sum = ent_sum = 0.0
            n_updates = 0

            for _ in range(prof.epochs_per_iter):
                perm = rng.permutation(n_tot)
                for start in range(0, n_tot, mbs):
                    idx_np = perm[start : start + mbs]
                    if len(idx_np) < mbs and use_cuda_compile:
                        continue  # Keep static shape for CUDA Graph
                    idx_t = torch.from_numpy(idx_np).to(device)
                    mb_obs = obs_all[idx_t]
                    mb_mask = mask_all[idx_t]
                    mb_act = act_all[idx_t]
                    mb_vtgt = v_tgt_all[idx_t]
                    mb_adv = adv_all[idx_t]
                    mb_rho = rho_all[idx_t]
                    mb_lreg = log_reg_all[idx_t]

                    _mark_cg()
                    with _train_autocast(device):
                        logits, pred_v = train_model(mb_obs)
                    pi_loss, ent = _neurd_policy_loss(
                        logits.float(), mb_mask, mb_act, mb_adv, mb_rho, mb_lreg, prof.eta_reg
                    )
                    v_loss = F.huber_loss(pred_v.float().squeeze(-1), mb_vtgt, delta=2.0)
                    loss = pi_loss + 0.5 * v_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    _ema_update(target_model, model, prof.ema_tau)

                    pi_sum += pi_loss.item()
                    v_sum += v_loss.item()
                    ent_sum += ent.item()
                    n_updates += 1
                    total_grad_steps += 1

            # 4. R-NaD Outer Fixed-Point Anchor Sync (pi_reg <- pi_target)
            sync_tag = ""
            if iter_idx % prof.rnad_sync_iters == 0:
                reg_model.load_state_dict(target_model.state_dict())
                sync_tag = " [R-NaD SYNC]"

            t_tot = time.perf_counter() - t_iter
            denom = max(n_updates, 1)
            hands_s = iter_hands / max(t_tot, 1e-3)
            steps_s = collected / max(t_sp, 1e-3)
            print(
                f"Iter {iter_idx:04d} | {_elapsed_total()/60:5.1f}m | hands={total_hands:9,d} ({hands_s:6.0f}/s) "
                f"steps/s={steps_s:7,.0f} | pi={pi_sum/denom:+.3f} v={v_sum/denom:.3f} "
                f"ent={ent_sum/denom:.2f} lr={lr_now:.1e}{sync_tag}"
            )

            last_schedule_lr = schedule_lr
            now_t = time.perf_counter()
            if eval_interval > 0 and (now_t - last_eval_t >= eval_interval):
                _run_checkpoint_eval(iter_idx, _elapsed_total())
                _save_latest(last_schedule_lr)
                last_eval_t = time.perf_counter()
            elif save_interval <= 0 or (now_t - last_save_t >= save_interval):
                _save_latest(last_schedule_lr)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\n[RNaD-{num_players}P] Interrupted at iter {iter_idx}; persisting latest checkpoint...")
    finally:
        if iter_idx > last_saved_iter:
            _save_latest(last_schedule_lr)
        if sp_executor is not None:
            sp_executor.shutdown(wait=True)

    if interrupted:
        return best_path if best_path.exists() else latest_path

    _run_checkpoint_eval(iter_idx, _elapsed_total())
    _save_latest(last_schedule_lr)
    if not best_path.exists():
        save_checkpoint(
            best_path, target_model, num_players, stage="rnad", profile=resolved_profile,
            iter=iter_idx, total_hands=total_hands, total_steps=total_steps,
            elapsed_sec=round(_elapsed_total(), 1),
        )

    print(f"\n=== [3/4] Exporting Final ONNX Model -> {onnx_path} ===")
    export_to_onnx(best_path, onnx_path)

    print(
        f"[RNaD-{num_players}P] Completed {total_hands:,} hands ({total_steps:,} decisions) "
        f"in {_elapsed_total()/60:.1f} min -> {best_path} & {onnx_path}"
    )

    if not skip_eval:
        print(f"\n=== [4/4] Running Duplicate-Deal Benchmark ({num_players}P) ===")
        run_benchmark(best_path, num_players=num_players, deals=bench_deals, device_str=device_str)

    return best_path


def main() -> None:
    default_players = int(os.environ.get("NUM_PLAYERS", "2"))
    default_profile = os.environ.get("PROFILE", "auto")

    p = argparse.ArgumentParser(
        description="End-to-end 2-10P Texas Hold'em DeepMind R-NaD training, ONNX export & benchmark"
    )
    p.add_argument(
        "num_players",
        nargs="?",
        type=int,
        default=default_players,
        choices=list(range(2, 11)),
        help="Table size specialist (2-10; default: 2)",
    )
    p.add_argument(
        "profile",
        nargs="?",
        type=str,
        default=default_profile,
        choices=["auto", "1m", "3m", "8m"],
        help="Model scale preset (auto, 1m, 3m, 8m; default: auto)",
    )
    p.add_argument("--hours", type=float, default=_env_float("HOURS"))
    p.add_argument("--max-iters", type=int, default=_env_int("MAX_ITERS"))
    p.add_argument("--num-envs", type=int, default=_env_int("NUM_ENVS"))
    p.add_argument("--steps-per-iter", type=int, default=None)
    p.add_argument("--eval-every-sec", type=float, default=None)
    p.add_argument(
        "--save-every-sec",
        type=float,
        default=_env_float("SAVE_EVERY_SEC"),
        help=f"Minimum seconds between latest.pt checkpoint saves (0 = every iter, default: {int(DEFAULT_SAVE_EVERY_SEC)})",
    )
    p.add_argument("--eval-deals", type=int, default=None)
    p.add_argument("--resume", nargs="?", const="latest", default=_env_resume())
    p.add_argument("--deals", type=int, default=250)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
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
        steps_per_iter=args.steps_per_iter,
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
