"""Fast batched evaluation harness pitting neural policies against built-in Splendor bots (2-4 players)."""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np
import torch

import splendor_engine_py as engine
from splendor_train.model import (
    ACTION_DIM,
    OBS_DIM,
    VALUE_DIM,
    SplendorActorCritic,
    select_device,
)

OPPONENT_CODE = {
    "external": 0,
    "heuristic": 1,
    "strong": 2,
    "random": 3,
}


@torch.no_grad()
def evaluate_policy_vs_builtin(
    model: SplendorActorCritic,
    opponent: str = "heuristic",
    num_games: int = 200,
    num_players: int = 2,
    seed: int = 10000,
    deterministic: bool = True,
    device: torch.device | None = None,
) -> Tuple[float, float, float]:
    """Evaluate a PyTorch policy against `(num_players - 1)` built-in Rust opponents across `num_games`.

    Uses `color_augment=False` to measure true unpermuted deployment performance.
    Returns `(sole_win_rate, tie_1st_rate, avg_rounds)`.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    opp_code = OPPONENT_CODE[opponent.lower()]
    num_envs = min(64, max(1, num_games))
    opp_arr = np.full(num_envs, opp_code, dtype=np.uint8)
    env = engine.SplendorVecEnv(
        num_envs=num_envs,
        opponent_kinds=opp_arr.tolist(),
        num_players=num_players,
        seed=seed,
        color_augment=False,
        shaping_coef=0.0,
        rank_blend=0.0,
    )

    obs, mask, _is_hero, _offsets = env.observe()
    wins = 0
    draws = 0
    total_rounds = 0
    finished = 0

    while finished < num_games:
        obs_t = torch.from_numpy(obs).to(device)
        mask_t = torch.from_numpy(mask).to(device)
        logits, _, _ = model(obs_t)
        masked = model.mask_logits(logits, mask_t)
        if deterministic:
            acts = masked.argmax(dim=-1).cpu().numpy().astype(np.int64)
        else:
            probs = torch.softmax(masked, dim=-1)
            acts = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy().astype(np.int64)

        (
            obs,
            mask,
            _is_hero,
            _offsets,
            _rew,
            dones,
            outcomes,
            _margins,
            rounds,
            _acted_hero,
            _seat_vals,
        ) = env.step(acts, opp_arr)
        for i in range(num_envs):
            if dones[i] and finished < num_games:
                finished += 1
                if outcomes[i] > 0.99:
                    wins += 1
                elif outcomes[i] >= 0.0:
                    draws += 1
                total_rounds += int(rounds[i])

    n = max(finished, 1)
    return wins / n, draws / n, total_rounds / n


@torch.no_grad()
def evaluate_policy_vs_policy(
    model_a: SplendorActorCritic,
    model_b: SplendorActorCritic,
    num_games: int = 200,
    num_players: int = 2,
    seed: int = 20000,
    device: torch.device | None = None,
) -> Tuple[float, float, float]:
    """Pit model A (Hero) against `(num_players - 1)` copies of model B."""
    if device is None:
        device = next(model_a.parameters()).device
    model_a.eval()
    model_b.eval()

    num_envs = min(64, max(1, num_games))
    opp_arr = np.zeros(num_envs, dtype=np.uint8)  # 0 = External
    env = engine.SplendorVecEnv(
        num_envs=num_envs,
        opponent_kinds=opp_arr.tolist(),
        num_players=num_players,
        seed=seed,
        color_augment=False,
        shaping_coef=0.0,
        rank_blend=0.0,
    )

    obs, mask, is_hero, _offsets = env.observe()
    wins = 0
    draws = 0
    total_rounds = 0
    finished = 0

    while finished < num_games:
        acts = np.zeros(num_envs, dtype=np.int64)
        hero_idx = np.where(is_hero)[0]
        opp_idx = np.where(~is_hero)[0]

        if len(hero_idx) > 0:
            o = torch.from_numpy(obs[hero_idx]).to(device)
            m = torch.from_numpy(mask[hero_idx]).to(device)
            logits, _, _ = model_a(o)
            acts[hero_idx] = model_a.mask_logits(logits, m).argmax(dim=-1).cpu().numpy()

        if len(opp_idx) > 0:
            o = torch.from_numpy(obs[opp_idx]).to(device)
            m = torch.from_numpy(mask[opp_idx]).to(device)
            logits, _, _ = model_b(o)
            acts[opp_idx] = model_b.mask_logits(logits, m).argmax(dim=-1).cpu().numpy()

        (
            obs,
            mask,
            is_hero,
            _offsets,
            _rew,
            dones,
            outcomes,
            _margins,
            rounds,
            _acted_hero,
            _seat_vals,
        ) = env.step(acts, opp_arr)
        for i in range(num_envs):
            if dones[i] and finished < num_games:
                finished += 1
                if outcomes[i] > 0.99:
                    wins += 1
                elif outcomes[i] >= 0.0:
                    draws += 1
                total_rounds += int(rounds[i])

    n = max(finished, 1)
    return wins / n, draws / n, total_rounds / n


def load_checkpoint(path: str, device: torch.device) -> SplendorActorCritic:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    model = SplendorActorCritic(
        obs_dim=cfg.get("obs_dim", OBS_DIM),
        action_dim=cfg.get("action_dim", ACTION_DIM),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_blocks=cfg.get("num_blocks", 2),
        value_dim=cfg.get("value_dim", VALUE_DIM),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Splendor checkpoint vs baselines")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-players", type=int, default=None, choices=[2, 3, 4])
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ckpt_players = int(ckpt.get("config", {}).get("num_players", 2))
    num_players = args.num_players if args.num_players is not None else ckpt_players
    model = load_checkpoint(args.checkpoint, device)

    baseline = 100.0 / num_players
    print(
        f"Evaluating {args.checkpoint} ({model.count_parameters():,} params) "
        f"in {num_players}P mode (equal baseline={baseline:.1f}%) on {device}:"
    )
    for opp in ["random", "heuristic", "strong"]:
        wr, dr, rnd = evaluate_policy_vs_builtin(
            model,
            opp,
            num_games=args.games,
            num_players=num_players,
            device=device,
        )
        print(
            f"  vs {num_players - 1}x {opp:<10s}: win={wr * 100:5.1f}% | tie_1st={dr * 100:4.1f}% | "
            f"loss={(1.0 - wr - dr) * 100:5.1f}% | avg_rounds={rnd:.1f}"
        )


if __name__ == "__main__":
    main()
