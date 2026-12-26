"""Batched evaluation harness pitting neural policies against built-in bots or other checkpoints."""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np
import torch

import splendor_engine_py as engine
from splendor_train.model import SplendorActorCritic, load_checkpoint, select_device

OPPONENT_CODE = {"external": 0, "heuristic": 1, "strong": 2, "random": 3}


@torch.no_grad()
def _pick_actions(
    model: SplendorActorCritic,
    obs: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    deterministic: bool = True,
) -> np.ndarray:
    logits, _, _ = model(torch.from_numpy(obs).to(device))
    masked = model.mask_logits(logits, torch.from_numpy(mask).to(device))
    if deterministic:
        return masked.argmax(dim=-1).cpu().numpy().astype(np.int64)
    return torch.multinomial(torch.softmax(masked, dim=-1), 1).squeeze(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def _run_eval(
    model_a: SplendorActorCritic,
    opp_code: int,
    model_b: SplendorActorCritic | None,
    num_games: int,
    num_players: int,
    seed: int,
    deterministic: bool,
    device: torch.device | None,
) -> Tuple[float, float, float]:
    device = device or next(model_a.parameters()).device
    model_a.eval()
    if model_b is not None:
        model_b.eval()

    num_envs = min(64, max(1, num_games))
    opp_arr = np.full(num_envs, opp_code, dtype=np.uint8)
    env = engine.SplendorVecEnv(
        num_envs=num_envs, opponent_kinds=opp_arr.tolist(),
        num_players=num_players, seed=seed, color_augment=False,
        shaping_coef=0.0, rank_blend=0.0,
    )

    obs, mask, is_hero, _ = env.observe()
    wins, draws, total_rounds, finished = 0, 0, 0, 0

    while finished < num_games:
        if model_b is None:
            acts = _pick_actions(model_a, obs, mask, device, deterministic)
        else:
            acts = np.zeros(num_envs, dtype=np.int64)
            for idx, net in ((np.where(is_hero)[0], model_a), (np.where(~is_hero)[0], model_b)):
                if len(idx) > 0:
                    acts[idx] = _pick_actions(net, obs[idx], mask[idx], device, deterministic)

        out = env.step(acts, opp_arr)
        obs, mask, is_hero = out[0], out[1], out[2]
        dones, outcomes, rounds = out[5], out[6], out[8]

        for i in np.where(dones)[0]:
            if finished >= num_games:
                break
            finished += 1
            if outcomes[i] > 0.99:
                wins += 1
            elif outcomes[i] >= 0.0:
                draws += 1
            total_rounds += int(rounds[i])

    n = max(finished, 1)
    return wins / n, draws / n, total_rounds / n


def evaluate_policy_vs_builtin(
    model: SplendorActorCritic,
    opponent: str = "heuristic",
    num_games: int = 200,
    num_players: int = 2,
    seed: int = 10000,
    deterministic: bool = True,
    device: torch.device | None = None,
) -> Tuple[float, float, float]:
    """Evaluate against `(num_players - 1)` built-in Rust bots. Returns `(win, tie_1st, avg_rounds)`."""
    return _run_eval(model, OPPONENT_CODE[opponent.lower()], None, num_games, num_players, seed, deterministic, device)


def evaluate_policy_vs_policy(
    model_a: SplendorActorCritic,
    model_b: SplendorActorCritic,
    num_games: int = 200,
    num_players: int = 2,
    seed: int = 20000,
    device: torch.device | None = None,
) -> Tuple[float, float, float]:
    """Pit model A (Hero) against `(num_players - 1)` copies of model B."""
    return _run_eval(model_a, 0, model_b, num_games, num_players, seed, True, device)


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Splendor checkpoint vs baselines")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num-players", type=int, default=None, choices=[2, 3, 4])
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = select_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    num_players = args.num_players or int(ckpt.get("config", {}).get("num_players", 2))
    print(f"Evaluating {args.checkpoint} ({model.count_parameters():,} params) in {num_players}P on {device}:")

    for opp in ("random", "heuristic", "strong"):
        wr, dr, rnd = evaluate_policy_vs_builtin(model, opp, args.games, num_players, device=device)
        print(
            f"  vs {num_players - 1}x {opp:<10s}: win={wr*100:5.1f}% | tie_1st={dr*100:4.1f}% | "
            f"loss={(1-wr-dr)*100:5.1f}% | avg_rounds={rnd:.1f}"
        )


if __name__ == "__main__":
    main()
