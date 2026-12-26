"""Stage 1: Behavior Cloning (BC) Warm-Start with 5! Color-Permutation Symmetry (2-4 Players).

Generates expert trajectories in parallel via the Rust PyO3 engine (with DAgger-style
epsilon-noise state coverage and clean teacher labels) and pretrains Policy, 4-Seat Value,
and Auxiliary heads so PPO starts already competitive instead of wasting compute on cold start.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import splendor_engine_py as engine
from splendor_train.evaluate import evaluate_policy_vs_builtin
from splendor_train.model import (
    ACTION_DIM,
    OBS_DIM,
    VALUE_DIM,
    SplendorActorCritic,
    select_device,
)


def run_bc_pretrain(
    num_players: int = 2,
    num_games: int = 5000,
    teacher: str = "strong",
    epsilon: float = 0.08,
    epochs: int = 14,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    hidden_dim: int = 256,
    num_blocks: int = 2,
    seed: int = 42,
    device_str: str = "auto",
    output_path: str | None = None,
) -> Path:
    if output_path is None:
        output_path = f"checkpoints/p{num_players}/bc_warmstart.pt"

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device(device_str)
    print(
        f"[BC-{num_players}P] Device: {device} | Generating {num_games} {num_players}P games "
        f"(teacher={teacher}, eps={epsilon})..."
    )

    t0 = time.perf_counter()
    obs_np, mask_np, act_np, val_np, aux_np = engine.generate_bc_dataset(
        num_games=num_games,
        teacher=teacher,
        epsilon=epsilon,
        seed=seed,
        num_players=num_players,
        augment_colors=True,
    )
    gen_sec = time.perf_counter() - t0
    n_samples = len(act_np)
    print(
        f"[BC-{num_players}P] Generated {n_samples:,} state-action transitions in {gen_sec:.2f}s "
        f"({n_samples / max(gen_sec, 1e-3):,.0f} steps/s)"
    )

    # 95% train / 5% validation split
    perm = np.random.permutation(n_samples)
    val_size = max(1, int(0.05 * n_samples))
    val_idx, tr_idx = perm[:val_size], perm[val_size:]

    tr_ds = TensorDataset(
        torch.from_numpy(obs_np[tr_idx]),
        torch.from_numpy(mask_np[tr_idx]),
        torch.from_numpy(act_np[tr_idx]),
        torch.from_numpy(val_np[tr_idx]),
        torch.from_numpy(aux_np[tr_idx]),
    )
    val_obs = torch.from_numpy(obs_np[val_idx]).to(device)
    val_mask = torch.from_numpy(mask_np[val_idx]).to(device)
    val_act = torch.from_numpy(act_np[val_idx]).to(device)
    val_v = torch.from_numpy(val_np[val_idx]).to(device)

    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = SplendorActorCritic(
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        value_dim=VALUE_DIM,
    ).to(device)
    print(f"[BC-{num_players}P] Model parameters: {model.count_parameters():,} (value_dim={VALUE_DIM})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        sum_ploss, sum_vloss, sum_aloss, n_batches = 0.0, 0.0, 0.0, 0

        for b_obs, b_mask, b_act, b_val, b_aux in loader:
            b_obs = b_obs.to(device)
            b_mask = b_mask.to(device)
            b_act = b_act.to(device)
            b_val = b_val.to(device)  # [B, 4] zero-mean relative seat payoffs
            b_aux = b_aux.to(device)

            logits, pred_v, pred_aux = model(b_obs)
            masked_logits = model.mask_logits(logits, b_mask)

            log_probs = F.log_softmax(masked_logits, dim=-1)
            probs = log_probs.exp()
            entropy = -(probs * log_probs.clamp(min=-20.0)).sum(dim=-1).mean()

            policy_loss = F.cross_entropy(masked_logits, b_act)
            # Supervise all active clockwise seats [0..num_players]; gently anchor unused seats to 0
            value_loss = F.mse_loss(pred_v[:, :num_players], b_val[:, :num_players])
            if num_players < VALUE_DIM:
                value_loss = value_loss + 0.05 * (pred_v[:, num_players:] ** 2).mean()
            aux_loss = F.mse_loss(pred_aux, b_aux)

            loss = policy_loss + 0.6 * value_loss + 0.25 * aux_loss - 0.01 * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            sum_ploss += policy_loss.item()
            sum_vloss += value_loss.item()
            sum_aloss += aux_loss.item()
            n_batches += 1

        scheduler.step()

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                v_logits, v_pred, _ = model(val_obs)
                v_masked = model.mask_logits(v_logits, val_mask)
                val_acc = (v_masked.argmax(dim=-1) == val_act).float().mean().item()
                val_mse = F.mse_loss(v_pred[:, :num_players], val_v[:, :num_players]).item()
            print(
                f"  Epoch {ep:02d}/{epochs} | pi_loss={sum_ploss / n_batches:.4f} "
                f"v_loss={sum_vloss / n_batches:.4f} aux={sum_aloss / n_batches:.4f} | "
                f"val_acc={val_acc * 100:.1f}% val_v_mse={val_mse:.4f}"
            )

    train_sec = time.perf_counter() - t_train
    print(f"[BC-{num_players}P] Pretraining finished in {train_sec:.1f}s")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "obs_dim": OBS_DIM,
                "action_dim": ACTION_DIM,
                "hidden_dim": hidden_dim,
                "num_blocks": num_blocks,
                "value_dim": VALUE_DIM,
                "num_players": num_players,
            },
            "stage": "bc_warmstart",
            "bc_games": num_games,
        },
        out,
    )
    print(f"[BC-{num_players}P] Saved checkpoint -> {out}")

    # Level 0 Gate Benchmark at the target player count
    gate_games = min(160, max(32, num_games))
    wr_h, dr_h, rnd_h = evaluate_policy_vs_builtin(
        model, "heuristic", num_games=gate_games, num_players=num_players, device=device
    )
    wr_s, dr_s, rnd_s = evaluate_policy_vs_builtin(
        model, "strong", num_games=gate_games, num_players=num_players, device=device
    )
    print(
        f"[BC-{num_players}P Gate] (equal={100.0 / num_players:.1f}%) "
        f"vs {num_players - 1}x HeuristicBot: {wr_h * 100:.1f}% win ({dr_h * 100:.1f}% tie, {rnd_h:.1f} rnds) | "
        f"vs {num_players - 1}x Strong1Ply: {wr_s * 100:.1f}% win ({dr_s * 100:.1f}% tie, {rnd_s:.1f} rnds)"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Behavior Cloning Warm-Start for Splendor")
    parser.add_argument("--num-players", type=int, default=2, choices=[2, 3, 4])
    parser.add_argument("--games", type=int, default=5000)
    parser.add_argument("--teacher", type=str, default="strong", choices=["strong", "heuristic", "mixed"])
    parser.add_argument("--epsilon", type=float, default=0.08)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_bc_pretrain(
        num_players=args.num_players,
        num_games=args.games,
        teacher=args.teacher,
        epsilon=args.epsilon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        seed=args.seed,
        device_str=args.device,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
