"""4-Layer Duplicate-Deal Benchmark Suite for Splendor Gumbel AlphaZero.

Layers:
  1. Sanity Floor:        vs Random, Heuristic (0-ply), Strong1Ply (1-ply) [0-sim]
  2. Strong Search:       vs HeuristicMCTS-128 (pure-Rust multi-ply lookahead) [MCTS]
  3. Elo Ladder:          Bradley-Terry Elo across saved training milestones (Strong1Ply = 1000)
  4. MCTS Scaling & Cal:  0-sim vs 32-sim vs 128-sim self-duels + Avg Winning Rounds + Value Brier/MSE
"""

from __future__ import annotations

import argparse
import contextlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import boardgame_engine_py as engine
from model import (
    SplendorTransformer,
    default_onnx_filename,
    load_checkpoint,
    select_device,
)


def _infer_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def _run_pool(
    pool: engine.BatchedEvalPool,
    hero_model: SplendorTransformer,
    opp_model: SplendorTransformer | None,
    device: torch.device,
) -> dict[str, Any]:
    hero_model.eval()
    if opp_model is not None:
        opp_model.eval()

    use_packed = hasattr(pool, "apply_eval_packed")
    eval_cols = hero_model.action_dim + hero_model.value_dim
    while not pool.is_done():
        obs_np, is_hero = pool.pending_batch()
        n = len(obs_np)
        if n == 0:
            break
        if opp_model is None or bool(np.all(is_hero)):
            with _infer_ctx(device):
                l_t, v_t, _ = hero_model(torch.from_numpy(obs_np).to(device))
            # Single fused D2H transfer instead of two sequential sync barriers.
            packed_np = torch.cat((l_t.float(), v_t.float()), dim=-1).cpu().numpy()
        else:
            packed_np = np.empty((n, eval_cols), dtype=np.float32)
            for idx, net in ((np.where(is_hero)[0], hero_model), (np.where(~is_hero)[0], opp_model)):
                if len(idx) == 0:
                    continue
                with _infer_ctx(device):
                    l_t, v_t, _ = net(torch.from_numpy(obs_np[idx]).to(device))
                packed_np[idx] = torch.cat((l_t.float(), v_t.float()), dim=-1).cpu().numpy()

        if use_packed:
            pool.apply_eval_packed(packed_np)
        else:
            logits_np = np.ascontiguousarray(packed_np[:, : hero_model.action_dim])
            vals_np = np.ascontiguousarray(packed_np[:, hero_model.action_dim :])
            pool.apply_eval(logits_np, vals_np)

    wr, dr, avg_rnd, avg_win_rnd, v_mse, v_brier, total_g = pool.summary()
    return {
        "win_rate": wr,
        "draw_rate": dr,
        "loss_rate": max(0.0, 1.0 - wr - dr),
        "avg_rounds": avg_rnd,
        "avg_win_rounds": avg_win_rnd,
        "value_mse": v_mse,
        "value_brier": v_brier,
        "games": total_g,
    }


def eval_vs_builtin(
    model: SplendorTransformer,
    opponent: str = "strong",
    num_deals: int = 50,
    num_players: int = 2,
    hero_sims: int = 0,
    seed: int = 10000,
    device: torch.device | None = None,
) -> dict[str, Any]:
    device = device or next(model.parameters()).device
    pool = engine.BatchedEvalPool(
        num_deals=num_deals,
        num_players=num_players,
        opponent=opponent,
        hero_sims=hero_sims,
        opp_sims=0,
        seed=seed,
    )
    return _run_pool(pool, model, None, device)


def eval_vs_model(
    hero_model: SplendorTransformer,
    opp_model: SplendorTransformer,
    num_deals: int = 50,
    num_players: int = 2,
    hero_sims: int = 0,
    opp_sims: int = 0,
    seed: int = 20000,
    device: torch.device | None = None,
) -> dict[str, Any]:
    device = device or next(hero_model.parameters()).device
    pool = engine.BatchedEvalPool(
        num_deals=num_deals,
        num_players=num_players,
        opponent="external",
        hero_sims=hero_sims,
        opp_sims=opp_sims,
        seed=seed,
    )
    return _run_pool(pool, hero_model, opp_model, device)


def fit_bradley_terry_elo(
    names: list[str],
    matches: list[tuple[int, int, float, float]],
    anchor_idx: int = 0,
    anchor_elo: float = 1000.0,
) -> dict[str, float]:
    """Fit global Bradley-Terry Elo ratings via MM iteration.

    Each match is `(i, j, eff_wins_i, total_games)` where `eff_wins_i` is already mapped to
    2-player equivalent wins (0.5 * total_games == equal strength).
    """
    k = len(names)
    strength = np.ones(k, dtype=np.float64)
    wins = np.zeros(k, dtype=np.float64)
    pair_games = np.zeros((k, k), dtype=np.float64)

    for i, j, w_i, n_g in matches:
        # Smooth with tiny Laplace prior (0.25 win each) so 100% sweeps stay finite
        w_a = w_i + 0.25
        w_b = (n_g - w_i) + 0.25
        n_eff = n_g + 0.5
        wins[i] += w_a
        wins[j] += w_b
        pair_games[i, j] += n_eff
        pair_games[j, i] += n_eff

    for _ in range(300):
        new_s = np.copy(strength)
        for i in range(k):
            denom = 0.0
            for j in range(k):
                if pair_games[i, j] > 0.0:
                    denom += pair_games[i, j] / (strength[i] + strength[j])
            if denom > 0.0:
                new_s[i] = wins[i] / denom
        new_s /= max(new_s[anchor_idx], 1e-12)
        strength = new_s

    return {
        names[i]: anchor_elo + 400.0 * math.log10(max(strength[i], 1e-9))
        for i in range(k)
    }


def _to_equiv_2p_score(res: dict[str, Any], num_players: int) -> float:
    base = 1.0 / max(num_players, 2)
    s = res["win_rate"] + base * res["draw_rate"]
    if s >= base:
        return 0.5 + 0.5 * (s - base) / max(1.0 - base, 1e-6)
    return 0.5 * s / max(base, 1e-6)


def _fmt_row(label: str, res: dict[str, Any]) -> str:
    return (
        f"  {label:<28s} | win={res['win_rate']*100:5.1f}% tie={res['draw_rate']*100:4.1f}% "
        f"| rnd={res['avg_rounds']:4.1f} (win_rnd={res['avg_win_rounds']:4.1f}) "
        f"| brier={res['value_brier']:.3f} mse={res['value_mse']:.3f} [{res['games']}g]"
    )


def run_benchmark(
    checkpoint_path: str | Path,
    num_players: int | None = None,
    deals: int = 50,
    mcts_sims: int = 32,
    run_ladder: bool = True,
    run_scaling: bool = True,
    scaling_deals: int = 25,
    device_str: str = "auto",
) -> None:
    device = select_device(device_str)
    ckpt_p = Path(checkpoint_path)
    model, ckpt = load_checkpoint(ckpt_p, device)
    n_players = num_players or int(ckpt.get("config", {}).get("num_players", 2))
    eq_base = 100.0 / n_players

    print(
        f"\n=== Splendor {n_players}P 4-Layer Benchmark ===\n"
        f"Checkpoint : {ckpt_p} ({model.count_parameters():,} params, d={model.d_model}, L={model.num_layers})\n"
        f"Device     : {device} | Equal Baseline: {eq_base:.1f}% | Deals/match: {deals} ({deals * n_players} games)\n"
    )

    # Layer 1: Sanity Floor (0-sim)
    print("[Layer 1] Sanity Floor (Pure Policy 0-sim, Duplicate Deals):")
    for opp in ("random", "heuristic", "strong"):
        res = eval_vs_builtin(model, opp, num_deals=deals, num_players=n_players, hero_sims=0, seed=10100, device=device)
        print(_fmt_row(f"0-sim vs {n_players-1}x {opp}", res))

    # Layer 2: Strong Search Baseline (HeuristicMCTS-128)
    hm_deals = min(deals, max(16, deals // 2))
    print(f"\n[Layer 2] Strong Search Baseline (vs {n_players-1}x HeuristicMCTS-128, Duplicate Deals):")
    res_hm0 = eval_vs_builtin(
        model, "heuristic_mcts", num_deals=hm_deals, num_players=n_players, hero_sims=0, seed=20100, device=device
    )
    print(_fmt_row("0-sim vs HeuristicMCTS", res_hm0))
    res_hm = eval_vs_builtin(
        model, "heuristic_mcts", num_deals=hm_deals, num_players=n_players, hero_sims=mcts_sims, seed=20200, device=device
    )
    print(_fmt_row(f"{mcts_sims}-sim vs HeuristicMCTS", res_hm))

    # Layer 3: Milestone Elo Ladder
    if run_ladder:
        ms_dir = ckpt_p.parent / "milestones"
        ms_files = sorted(ms_dir.glob("m*.pt")) if ms_dir.is_dir() else []
        # Subsample up to 6 evenly spaced milestones + current checkpoint
        if len(ms_files) > 6:
            idxs = np.linspace(0, len(ms_files) - 1, 6, dtype=int)
            ms_files = [ms_files[i] for i in idxs]

        if ms_files:
            print("\n[Layer 3] Self-Play Elo Ladder (Bradley-Terry, Anchor: Strong1Ply = 1000 Elo):")
            names = ["Strong1Ply"] + [p.stem for p in ms_files] + [ckpt_p.stem]
            models_loaded = [load_checkpoint(p, device)[0] for p in ms_files] + [model]
            matches: list[tuple[int, int, float, float]] = []
            ladder_deals = min(deals, max(16, deals // 2))

            # Anchor earliest & latest milestones to Strong1Ply
            for m_idx in sorted({0, len(models_loaded) - 1}):
                r = eval_vs_builtin(
                    models_loaded[m_idx], "strong", num_deals=ladder_deals, num_players=n_players,
                    hero_sims=0, seed=30100 + m_idx, device=device,
                )
                n_g = float(r["games"])
                matches.append((m_idx + 1, 0, _to_equiv_2p_score(r, n_players) * n_g, n_g))

            # Consecutive milestone chain
            for i in range(1, len(models_loaded)):
                r = eval_vs_model(
                    models_loaded[i], models_loaded[i - 1], num_deals=ladder_deals, num_players=n_players,
                    hero_sims=0, opp_sims=0, seed=31000 + i, device=device,
                )
                n_g = float(r["games"])
                matches.append((i + 1, i, _to_equiv_2p_score(r, n_players) * n_g, n_g))

            elos = fit_bradley_terry_elo(names, matches, anchor_idx=0, anchor_elo=1000.0)
            for name in names:
                print(f"  {name:<28s} : {elos[name]:6.0f} Elo")

    # Layer 4: MCTS Search Scaling
    if run_scaling:
        print(f"\n[Layer 4] MCTS Search Scaling (Self-Duels, {scaling_deals} Duplicate Deals = {scaling_deals * n_players}g):")
        r_32_0 = eval_vs_model(
            model, model, num_deals=scaling_deals, num_players=n_players,
            hero_sims=32, opp_sims=0, seed=40100, device=device,
        )
        print(_fmt_row("32-sim vs 0-sim", r_32_0))
        r_128_32 = eval_vs_model(
            model, model, num_deals=min(scaling_deals, max(12, scaling_deals // 2)), num_players=n_players,
            hero_sims=128, opp_sims=32, seed=40200, device=device,
        )
        print(_fmt_row("128-sim vs 32-sim", r_128_32))

    # Hint for deployed Rust ONNX vs Legacy PPO head-to-head
    onnx_name = default_onnx_filename(n_players, model.count_parameters())
    print(
        f"\n[Deployed Rust ONNX vs Legacy PPO] Run from repo root:\n"
        f"  TEST_ONNX_MODEL=models/{onnx_name} "
        f"BENCH_OPP=models/splendor_ppo_{n_players}.onnx "
        f"BENCH_PLAYERS={n_players} BENCH_GAMES=100 TEST_MCTS_SIMS=64 "
        f"cargo test --release -p boardgame-server onnx_tests -- --nocapture"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="4-Layer Benchmark Suite for Splendor Gumbel AlphaZero")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num-players", type=int, default=None, choices=[2, 3, 4])
    p.add_argument("--deals", type=int, default=50, help="Duplicate deals per matchup (games = deals * num_players)")
    p.add_argument("--mcts-sims", type=int, default=32, help="MCTS sims for Layer 2 strong baseline duel")
    p.add_argument("--scaling-deals", type=int, default=25, help="Duplicate deals for Layer 4 MCTS scaling")
    p.add_argument("--no-ladder", action="store_true")
    p.add_argument("--no-scaling", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    run_benchmark(
        checkpoint_path=args.checkpoint,
        num_players=args.num_players,
        deals=args.deals,
        mcts_sims=args.mcts_sims,
        run_ladder=not args.no_ladder,
        run_scaling=not args.no_scaling,
        scaling_deals=args.scaling_deals,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
