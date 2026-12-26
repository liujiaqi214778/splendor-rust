"""Stage 2: Maskable PPO + PFSP Self-Play + Annealed PBRS + 5! Color Symmetry.

Key anti-collapse engineering choices:
  1. Synchronized Hero-turn macro-stepping: external opponent turns (historical PFSP
     checkpoints) are advanced in batched `torch.no_grad()` loops between Hero turns,
     so every rollout transition strictly connects consecutive decisions of the SAME
     player (guaranteeing mathematically exact GAE without sign inversion bugs).
  2. Mixed PFSP Opponent Pool: 60% historical neural checkpoints (latest + prioritized
     past snapshots), 25% 1-ply StrongHeuristic anchor, 15% 0-ply HeuristicBot anchor.
  3. 5! = 120x Color-Permutation Symmetry applied natively inside Rust `SplendorVecEnv`.
  4. Annealed Potential-Based Reward Shaping (Ng et al. 1999) decaying linearly to 0.0
     in the final third of training so the converged policy optimizes pure win probability.
  5. Strict Invalid Action Masking + Advantage Normalization + Value Clipping + KL Guard.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn

import splendor_engine_py as engine
from splendor_train.evaluate import evaluate_policy_vs_builtin, load_checkpoint
from splendor_train.model import ACTION_DIM, OBS_DIM, SplendorActorCritic, select_device


class SnapshotPool:
    """Bounded pool of frozen historical policy checkpoints for PFSP self-play."""

    def __init__(self, max_size: int = 10) -> None:
        self.max_size = max_size
        self.snapshots: List[SplendorActorCritic] = []
        # Track approximate Hero win rate vs each snapshot to prioritize harder opponents
        self.win_ema: List[float] = []

    def add(self, model: SplendorActorCritic, device: torch.device) -> None:
        clone = copy.deepcopy(model).to(device)
        clone.eval()
        for p in clone.parameters():
            p.requires_grad_(False)
        if len(self.snapshots) >= self.max_size:
            # Keep index 0 (initial BC anchor) and drop the oldest non-anchor snapshot
            self.snapshots.pop(1)
            self.win_ema.pop(1)
        self.snapshots.append(clone)
        self.win_ema.append(0.5)

    def sample_index(self, rng: np.random.Generator) -> int:
        n = len(self.snapshots)
        if n <= 1:
            return 0
        # 45% latest snapshot (current self-play frontier), 55% PFSP prioritized history
        if rng.random() < 0.45:
            return n - 1
        # Weight inversely with Hero win rate so tough opponents are practiced more
        weights = np.array([(1.0 - w) ** 2 + 0.05 for w in self.win_ema], dtype=np.float64)
        weights /= weights.sum()
        return int(rng.choice(n, p=weights))

    def record_outcome(self, snap_idx: int, outcome: float) -> None:
        if 0 <= snap_idx < len(self.win_ema):
            win_val = 1.0 if outcome > 0.5 else (0.5 if abs(outcome) < 0.1 else 0.0)
            self.win_ema[snap_idx] = 0.95 * self.win_ema[snap_idx] + 0.05 * win_val


def sample_opponent_kinds(
    n: int,
    rng: np.random.Generator,
    p_selfplay: float = 0.60,
    p_strong: float = 0.25,
) -> np.ndarray:
    """Assign opponent types: 0=External(PFSP), 1=Heuristic, 2=StrongHeuristic."""
    u = rng.random(n)
    kinds = np.empty(n, dtype=np.uint8)
    kinds[u < p_selfplay] = 0
    kinds[(u >= p_selfplay) & (u < p_selfplay + p_strong)] = 2
    kinds[u >= p_selfplay + p_strong] = 1
    return kinds


def run_ppo_selfplay(
    bc_checkpoint: str = "checkpoints/bc_warmstart.pt",
    output_dir: str = "checkpoints",
    total_updates: int = 180,
    num_envs: int = 128,
    rollout_steps: int = 64,
    update_epochs: int = 4,
    minibatch_size: int = 512,
    lr_start: float = 2.5e-4,
    lr_end: float = 4.0e-5,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_start: float = 0.008,
    ent_end: float = 0.002,
    vf_coef: float = 0.5,
    shaping_start: float = 0.12,
    target_kl: float = 0.035,
    eval_every: int = 15,
    snapshot_every: int = 15,
    seed: int = 100,
    device_str: str = "auto",
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = select_device(device_str)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if Path(bc_checkpoint).exists():
        print(f"[PPO] Loading BC warm-start checkpoint: {bc_checkpoint}")
        model = load_checkpoint(bc_checkpoint, device)
    else:
        print("[PPO] Warning: BC checkpoint not found; initializing fresh network.")
        model = SplendorActorCritic(obs_dim=OBS_DIM, action_dim=ACTION_DIM).to(device)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_start, eps=1e-5, weight_decay=1e-4)

    pool = SnapshotPool(max_size=10)
    pool.add(model, device)

    p_selfplay = 0.45
    p_strong = 0.40
    env_opp_kinds = sample_opponent_kinds(num_envs, rng, p_selfplay, p_strong)
    env_snap_idx = np.zeros(num_envs, dtype=np.int64)

    env = engine.SplendorVecEnv(
        num_envs=num_envs,
        opponent_kinds=env_opp_kinds.tolist(),
        num_players=2,
        seed=seed,
        color_augment=True,
        shaping_coef=shaping_start,
    )

    # Buffers for each rollout (strictly Hero-turn MDP transitions!)
    batch_size = num_envs * rollout_steps
    buf_obs = torch.zeros((rollout_steps, num_envs, OBS_DIM), dtype=torch.float32)
    buf_mask = torch.zeros((rollout_steps, num_envs, ACTION_DIM), dtype=torch.bool)
    buf_act = torch.zeros((rollout_steps, num_envs), dtype=torch.long)
    buf_logp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
    buf_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
    buf_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
    buf_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)

    obs, mask, is_hero = env.observe()

    # Helper using engine.step_selective (steps only specified indices, leaving Hero envs untouched!)
    def sync_opponents_to_hero_turns(
        cur_obs: np.ndarray,
        cur_mask: np.ndarray,
        cur_is_hero: np.ndarray,
        acc_rew: np.ndarray | None = None,
        acc_done: np.ndarray | None = None,
        ep_outcomes_log: list[float] | None = None,
        ep_rounds_log: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        while not np.all(cur_is_hero):
            opp_idx = np.where(~cur_is_hero)[0]
            opp_acts = np.zeros(len(opp_idx), dtype=np.int64)
            next_opps = sample_opponent_kinds(len(opp_idx), rng, p_selfplay, p_strong)

            snaps_needed = np.unique(env_snap_idx[opp_idx])
            with torch.no_grad():
                for s_id in snaps_needed:
                    local_pos = np.where(env_snap_idx[opp_idx] == s_id)[0]
                    global_ids = opp_idx[local_pos]
                    snap_net = pool.snapshots[int(s_id)]
                    o_t = torch.from_numpy(cur_obs[global_ids]).to(device)
                    m_t = torch.from_numpy(cur_mask[global_ids]).to(device)
                    logits, _, _ = snap_net(o_t)
                    masked = snap_net.mask_logits(logits, m_t)
                    probs = torch.softmax(masked / 0.85, dim=-1)
                    acts = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy().astype(np.int64)
                    opp_acts[local_pos] = acts

            (
                sub_obs,
                sub_mask,
                sub_hero,
                sub_rew,
                sub_done,
                sub_out,
                _sub_margin,
                sub_rnd,
            ) = env.step_indices(opp_idx.astype(np.uint64), opp_acts, next_opps)

            cur_obs[opp_idx] = sub_obs
            cur_mask[opp_idx] = sub_mask
            cur_is_hero[opp_idx] = sub_hero

            for k, g_id in enumerate(opp_idx):
                # Only fold rewards/dones back into the Hero transition if this env has NOT
                # already terminated and reset into a brand-new episode!
                if acc_done is None or not acc_done[g_id]:
                    if acc_rew is not None:
                        acc_rew[g_id] += sub_rew[k]
                if sub_done[k]:
                    if env_opp_kinds[g_id] == 0:
                        pool.record_outcome(int(env_snap_idx[g_id]), float(sub_out[k]))
                    if acc_done is not None:
                        acc_done[g_id] = True
                    if ep_outcomes_log is not None:
                        ep_outcomes_log.append(float(sub_out[k]))
                    if ep_rounds_log is not None:
                        ep_rounds_log.append(int(sub_rnd[k]))
                    env_opp_kinds[g_id] = next_opps[k]
                    if next_opps[k] == 0:
                        env_snap_idx[g_id] = pool.sample_index(rng)
        return cur_obs, cur_mask, cur_is_hero

    # Initial alignment so all 128 envs start on Hero's turn
    obs, mask, is_hero = sync_opponents_to_hero_turns(obs, mask, is_hero)

    best_score = -1.0
    best_path = out_dir / "best_ppo.pt"
    history = []
    t_start = time.perf_counter()
    total_hero_steps = 0

    print(
        f"[PPO] Starting Maskable PPO Self-Play: {total_updates} updates x {batch_size:,} hero steps "
        f"= {total_updates * batch_size:,} hero decisions on {device}"
    )

    for update in range(1, total_updates + 1):
        frac = (update - 1) / max(total_updates - 1, 1)
        lr_now = lr_start + frac * (lr_end - lr_start)
        ent_now = ent_start + frac * (ent_end - ent_start)
        # Anneal PBRS to 0.0 over first 70% of training
        shaping_now = shaping_start * max(0.0, 1.0 - frac / 0.70)
        env.set_shaping_coef(shaping_now)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # ------------------------------------------------------------------
        # Rollout Collection (128 envs x rollout_steps Hero decisions)
        # ------------------------------------------------------------------
        model.eval()
        ep_outcomes: list[float] = []
        ep_rounds: list[int] = []

        for step in range(rollout_steps):
            obs_t = torch.from_numpy(obs).to(device)
            mask_t = torch.from_numpy(mask).to(device)

            with torch.no_grad():
                act_t, logp_t, _ent, val_t, _aux = model.get_action_and_value(obs_t, mask_t)

            buf_obs[step] = obs_t.cpu()
            buf_mask[step] = mask_t.cpu()
            buf_act[step] = act_t.cpu()
            buf_logp[step] = logp_t.cpu()
            buf_val[step] = val_t.cpu()

            next_opps = sample_opponent_kinds(num_envs, rng, p_selfplay, p_strong)
            (
                obs,
                mask,
                is_hero,
                rew,
                done,
                outcomes,
                _margins,
                rounds,
                _acted_hero,
            ) = env.step(act_t.cpu().numpy().astype(np.int64), next_opps)

            # Update pool stats & assign next snapshot for episodes that ended on Hero's move
            for i in range(num_envs):
                if done[i]:
                    if env_opp_kinds[i] == 0:
                        pool.record_outcome(int(env_snap_idx[i]), float(outcomes[i]))
                    ep_outcomes.append(float(outcomes[i]))
                    ep_rounds.append(int(rounds[i]))
                    env_opp_kinds[i] = next_opps[i]
                    if next_opps[i] == 0:
                        env_snap_idx[i] = pool.sample_index(rng)

            # Advance any external PFSP opponent turns until all envs return to Hero's turn.
            # Initialize opp_done with already_done so new-episode opening moves never leak
            # into the already-completed Hero step's reward.
            opp_rew = np.zeros(num_envs, dtype=np.float32)
            opp_done = done.copy()
            obs, mask, is_hero = sync_opponents_to_hero_turns(
                obs,
                mask,
                is_hero,
                acc_rew=opp_rew,
                acc_done=opp_done,
                ep_outcomes_log=ep_outcomes,
                ep_rounds_log=ep_rounds,
            )
            rew += opp_rew
            done = opp_done

            buf_rew[step] = torch.from_numpy(rew)
            buf_done[step] = torch.from_numpy(done.astype(np.float32))

        total_hero_steps += batch_size

        # ------------------------------------------------------------------
        # GAE Advantage & Return Calculation
        # ------------------------------------------------------------------
        with torch.no_grad():
            _, next_val_t, _ = model(torch.from_numpy(obs).to(device))
            next_val = next_val_t.cpu()

        advantages = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(num_envs, dtype=torch.float32)
        for t in reversed(range(rollout_steps)):
            next_non_terminal = 1.0 - buf_done[t]
            next_values = next_val if t == rollout_steps - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_values * next_non_terminal - buf_val[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + buf_val

        # Flatten batch
        b_obs = buf_obs.reshape(-1, OBS_DIM).to(device)
        b_mask = buf_mask.reshape(-1, ACTION_DIM).to(device)
        b_act = buf_act.reshape(-1).to(device)
        b_logp = buf_logp.reshape(-1).to(device)
        b_val = buf_val.reshape(-1).to(device)
        b_adv = advantages.reshape(-1).to(device)
        b_ret = returns.reshape(-1).to(device)

        # ------------------------------------------------------------------
        # PPO Clipped Surrogate Optimization
        # ------------------------------------------------------------------
        model.train()
        inds = np.arange(batch_size)
        pg_losses, v_losses, ent_vals, approx_kls, clip_fracs = [], [], [], [], []
        early_stop = False

        for _epoch in range(update_epochs):
            rng.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                _, new_logp, entropy, new_val, _ = model.get_action_and_value(
                    b_obs[mb], b_mask[mb], b_act[mb]
                )
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > clip_coef).float().mean().item()

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss
                v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -clip_coef, clip_coef)
                v_loss_unclipped = (new_val - b_ret[mb]) ** 2
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss + vf_coef * v_loss - ent_now * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_vals.append(ent_loss.item())
                approx_kls.append(approx_kl)
                clip_fracs.append(clip_frac)

            if np.mean(approx_kls[-max(1, batch_size // minibatch_size) :]) > target_kl:
                early_stop = True
                break

        if update % snapshot_every == 0:
            pool.add(model, device)

        # Periodic logging & benchmark gate
        if update == 1 or update % 5 == 0 or update == total_updates:
            elapsed = time.perf_counter() - t_start
            sps = total_hero_steps / max(elapsed, 1e-3)
            train_wr = (
                np.mean([1.0 if o > 0.5 else 0.0 for o in ep_outcomes]) if ep_outcomes else 0.0
            )
            avg_rnd = float(np.mean(ep_rounds)) if ep_rounds else 0.0
            kl_tag = " [KL-stop]" if early_stop else ""
            print(
                f"Upd {update:03d}/{total_updates} | steps={total_hero_steps:7,d} ({sps:5.0f}/s) | "
                f"train_wr={train_wr * 100:4.1f}% rnd={avg_rnd:4.1f} | "
                f"pg={np.mean(pg_losses):+.4f} vf={np.mean(v_losses):.4f} "
                f"ent={np.mean(ent_vals):.3f} kl={np.mean(approx_kls):.4f} "
                f"pbrs={shaping_now:.3f}{kl_tag}"
            )

        if update % eval_every == 0 or update == total_updates:
            wr_h, dr_h, rnd_h = evaluate_policy_vs_builtin(
                model, "heuristic", num_games=200, seed=30000 + update, device=device
            )
            wr_s, dr_s, rnd_s = evaluate_policy_vs_builtin(
                model, "strong", num_games=200, seed=40000 + update, device=device
            )
            composite = 0.45 * wr_h + 0.55 * wr_s
            is_best = composite > best_score
            if is_best:
                best_score = composite
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": {
                            "obs_dim": OBS_DIM,
                            "action_dim": ACTION_DIM,
                            "hidden_dim": model.hidden_dim,
                            "num_blocks": model.num_blocks,
                        },
                        "stage": "ppo_selfplay",
                        "update": update,
                        "total_hero_steps": total_hero_steps,
                        "eval": {
                            "vs_heuristic_win_rate": round(wr_h, 4),
                            "vs_heuristic_draw_rate": round(dr_h, 4),
                            "vs_heuristic_avg_rounds": round(rnd_h, 2),
                            "vs_strong_win_rate": round(wr_s, 4),
                            "vs_strong_draw_rate": round(dr_s, 4),
                            "vs_strong_avg_rounds": round(rnd_s, 2),
                        },
                    },
                    best_path,
                )
            history.append(
                {
                    "update": update,
                    "hero_steps": total_hero_steps,
                    "vs_heuristic_wr": round(wr_h, 4),
                    "vs_strong_wr": round(wr_s, 4),
                    "avg_rounds_vs_h": round(rnd_h, 2),
                    "avg_rounds_vs_s": round(rnd_s, 2),
                    "pool_size": len(pool.snapshots),
                }
            )
            star = " ★ NEW BEST" if is_best else ""
            print(
                f"  >>> [Eval @ upd {update:03d}] vs HeuristicBot: {wr_h * 100:5.1f}% "
                f"(rnd {rnd_h:.1f}) | vs Strong1Ply: {wr_s * 100:5.1f}% "
                f"(rnd {rnd_s:.1f}) | pool={len(pool.snapshots)}{star}"
            )

    # Save final checkpoint + training curve log
    final_path = out_dir / "final_ppo.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "obs_dim": OBS_DIM,
                "action_dim": ACTION_DIM,
                "hidden_dim": model.hidden_dim,
                "num_blocks": model.num_blocks,
            },
            "stage": "ppo_selfplay_final",
            "total_hero_steps": total_hero_steps,
        },
        final_path,
    )
    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    total_sec = time.perf_counter() - t_start
    print(f"[PPO] Finished {total_updates} updates in {total_sec / 60:.1f} min. Best -> {best_path}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Maskable PPO Self-Play for Splendor")
    parser.add_argument("--bc-checkpoint", type=str, default="checkpoints/bc_warmstart.pt")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--lr-start", type=float, default=2.5e-4)
    parser.add_argument("--lr-end", type=float, default=4.0e-5)
    parser.add_argument("--shaping-start", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--snapshot-every", type=int, default=15)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_ppo_selfplay(
        bc_checkpoint=args.bc_checkpoint,
        output_dir=args.output_dir,
        total_updates=args.updates,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        update_epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        lr_start=args.lr_start,
        lr_end=args.lr_end,
        shaping_start=args.shaping_start,
        eval_every=args.eval_every,
        snapshot_every=args.snapshot_every,
        seed=args.seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
