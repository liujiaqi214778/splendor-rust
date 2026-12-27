"""Duplicate-Deal evaluation suite for 2–10P Texas Hold'em R-NaD models.

Reports exact `mBB/hand` (milli-big-blinds per hand) and hand win-rate against:
  - Random baseline
  - CallStation baseline
  - Heuristic (Chen preflop + Monte Carlo equity/pot-odds) baseline
  - Previous checkpoint milestones (head-to-head)
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import boardgame_engine_py as engine
from model import HoldemNet, load_checkpoint, select_device


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def _sample_actions(
    model: HoldemNet,
    obs_np: np.ndarray,
    mask_np: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
) -> np.ndarray:
    obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
    mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
    with _autocast(device):
        logits, _ = model(obs_t)
    logits = logits.float() / max(temperature, 0.05)
    masked = HoldemNet.mask_logits(logits, mask_t)
    probs = F.softmax(masked, dim=-1)
    actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return actions.cpu().numpy().astype(np.int64)


@torch.no_grad()
def eval_vs_builtin(
    model: HoldemNet,
    opponent: str,
    num_deals: int = 200,
    num_players: int = 2,
    seed: int = 20000,
    device: torch.device | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    dev = device or next(model.parameters()).device
    model.eval()
    pool = engine.HoldemEvalPool(
        num_deals=num_deals,
        num_players=num_players,
        opponent=opponent,
        seed=seed,
    )
    while not pool.is_done():
        obs_np, mask_np, _is_hero = pool.pending_batch()
        if len(obs_np) == 0:
            break
        acts = _sample_actions(model, obs_np, mask_np, dev, temperature)
        pool.apply_actions(acts)

    mean_bb, mbb_per_hand, win_rate, total_hands = pool.summary()
    return {
        "mean_reward_bb": mean_bb,
        "mbb_per_hand": mbb_per_hand,
        "win_rate": win_rate,
        "total_hands": total_hands,
    }


@torch.no_grad()
def eval_vs_model(
    hero_model: HoldemNet,
    opp_model: HoldemNet,
    num_deals: int = 200,
    num_players: int = 2,
    seed: int = 40000,
    device: torch.device | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    dev = device or next(hero_model.parameters()).device
    hero_model.eval()
    opp_model.eval()
    pool = engine.HoldemEvalPool(
        num_deals=num_deals,
        num_players=num_players,
        opponent="external",
        seed=seed,
    )
    while not pool.is_done():
        obs_np, mask_np, is_hero = pool.pending_batch()
        m = len(obs_np)
        if m == 0:
            break
        acts = np.zeros(m, dtype=np.int64)
        hero_idx = np.flatnonzero(is_hero)
        opp_idx = np.flatnonzero(~is_hero)
        if len(hero_idx) > 0:
            acts[hero_idx] = _sample_actions(hero_model, obs_np[hero_idx], mask_np[hero_idx], dev, temperature)
        if len(opp_idx) > 0:
            acts[opp_idx] = _sample_actions(opp_model, obs_np[opp_idx], mask_np[opp_idx], dev, temperature)
        pool.apply_actions(acts)

    mean_bb, mbb_per_hand, win_rate, total_hands = pool.summary()
    return {
        "mean_reward_bb": mean_bb,
        "mbb_per_hand": mbb_per_hand,
        "win_rate": win_rate,
        "total_hands": total_hands,
    }


def run_benchmark(
    checkpoint_path: str | Path,
    num_players: int | None = None,
    deals: int = 250,
    device_str: str = "auto",
) -> dict[str, Any]:
    device = select_device(device_str)
    model, ckpt = load_checkpoint(checkpoint_path, device)
    np_cfg = num_players or int(ckpt.get("config", {}).get("num_players", 2))
    print(f"=== Hold'em R-NaD Benchmark ({np_cfg}P | {deals} dup-deals = {deals * np_cfg} hands each) ===")
    print(f"    Checkpoint : {checkpoint_path} ({model.count_parameters():,} params, device={device})")

    results: dict[str, Any] = {}
    for label, opp, sd in [
        ("Random", "random", 21000),
        ("CallStation", "call", 22000),
        ("Heuristic", "heuristic", 23000),
    ]:
        r = eval_vs_builtin(model, opp, num_deals=deals, num_players=np_cfg, seed=sd, device=device)
        results[opp] = r
        print(
            f"  vs {label:<12}: {r['mbb_per_hand']:+8.1f} mBB/hand "
            f"(win={r['win_rate'] * 100:5.1f}%, {r['total_hands']} hands)"
        )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a Texas Hold'em R-NaD checkpoint")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--players", type=int, default=None, choices=list(range(2, 11)))
    p.add_argument("--deals", type=int, default=250)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()
    run_benchmark(args.checkpoint, args.players, args.deals, args.device)


if __name__ == "__main__":
    main()
