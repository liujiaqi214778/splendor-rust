"""Stage 1: DAgger-style Behavior Cloning (BC) warm-start with 5! color symmetry (2-4P)."""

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
    VALUE_DIM,
    SplendorActorCritic,
    save_checkpoint,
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
    output_path = output_path or f"checkpoints/p{num_players}/bc_warmstart.pt"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device(device_str)

    t0 = time.perf_counter()
    obs_np, mask_np, act_np, val_np, aux_np = engine.generate_bc_dataset(
        num_games=num_games, teacher=teacher, epsilon=epsilon,
        seed=seed, num_players=num_players, augment_colors=True,
    )
    n_samples = len(act_np)
    gen_sec = time.perf_counter() - t0
    print(f"[BC-{num_players}P] {n_samples:,} samples in {gen_sec:.2f}s ({n_samples / max(gen_sec, 1e-3):,.0f}/s) on {device}")

    # 95% train / 5% validation split
    perm = np.random.permutation(n_samples)
    val_n = max(1, int(0.05 * n_samples))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(obs_np[tr_idx]),
            torch.from_numpy(mask_np[tr_idx]),
            torch.from_numpy(act_np[tr_idx]),
            torch.from_numpy(val_np[tr_idx]),
            torch.from_numpy(aux_np[tr_idx]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_obs = torch.from_numpy(obs_np[val_idx]).to(device)
    val_mask = torch.from_numpy(mask_np[val_idx]).to(device)
    val_act = torch.from_numpy(act_np[val_idx]).to(device)
    val_v = torch.from_numpy(val_np[val_idx]).to(device)

    model = SplendorActorCritic(hidden_dim=hidden_dim, num_blocks=num_blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)
    print(f"[BC-{num_players}P] Model parameters: {model.count_parameters():,}")

    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        totals = [0.0, 0.0, 0.0]
        for b_obs, b_mask, b_act, b_val, b_aux in loader:
            b_obs, b_mask, b_act, b_val, b_aux = (
                b_obs.to(device), b_mask.to(device), b_act.to(device), b_val.to(device), b_aux.to(device)
            )
            logits, pred_v, pred_aux = model(b_obs)
            masked = model.mask_logits(logits, b_mask)
            log_p = F.log_softmax(masked, dim=-1)
            entropy = -(log_p.exp() * log_p.clamp(min=-20.0)).sum(dim=-1).mean()

            pi_loss = F.cross_entropy(masked, b_act)
            v_loss = F.mse_loss(pred_v[:, :num_players], b_val[:, :num_players])
            if num_players < VALUE_DIM:
                v_loss = v_loss + 0.05 * (pred_v[:, num_players:] ** 2).mean()
            aux_loss = F.mse_loss(pred_aux, b_aux)

            loss = pi_loss + 0.6 * v_loss + 0.25 * aux_loss - 0.01 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            totals[0] += pi_loss.item()
            totals[1] += v_loss.item()
            totals[2] += aux_loss.item()

        scheduler.step()
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                v_logits, v_pred, _ = model(val_obs)
                val_acc = (model.mask_logits(v_logits, val_mask).argmax(dim=-1) == val_act).float().mean().item()
                val_mse = F.mse_loss(v_pred[:, :num_players], val_v[:, :num_players]).item()
            nb = len(loader)
            print(
                f"  Epoch {ep:02d}/{epochs} | pi={totals[0]/nb:.4f} v={totals[1]/nb:.4f} aux={totals[2]/nb:.4f} | "
                f"val_acc={val_acc*100:.1f}% val_v_mse={val_mse:.4f}"
            )

    out = save_checkpoint(output_path, model, num_players, "bc_warmstart", bc_games=num_games)
    print(f"[BC-{num_players}P] Done in {time.perf_counter() - t_train:.1f}s -> {out}")

    gate_games = min(160, max(32, num_games))
    wr_h, dr_h, rnd_h = evaluate_policy_vs_builtin(model, "heuristic", gate_games, num_players, device=device)
    wr_s, dr_s, rnd_s = evaluate_policy_vs_builtin(model, "strong", gate_games, num_players, device=device)
    print(
        f"[BC-{num_players}P Gate] vs Heuristic: {wr_h*100:.1f}% (tie {dr_h*100:.1f}%, {rnd_h:.1f} rnds) | "
        f"vs Strong1Ply: {wr_s*100:.1f}% (tie {dr_s*100:.1f}%, {rnd_s:.1f} rnds)"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1: Behavior Cloning Warm-Start for Splendor")
    p.add_argument("--num-players", type=int, default=2, choices=[2, 3, 4])
    p.add_argument("--games", type=int, default=5000)
    p.add_argument("--teacher", type=str, default="strong", choices=["strong", "heuristic", "mixed"])
    p.add_argument("--epsilon", type=float, default=0.08)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-blocks", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    run_bc_pretrain(
        num_players=args.num_players, num_games=args.games, teacher=args.teacher,
        epsilon=args.epsilon, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, hidden_dim=args.hidden_dim, num_blocks=args.num_blocks,
        seed=args.seed, device_str=args.device, output_path=args.output,
    )


if __name__ == "__main__":
    main()
