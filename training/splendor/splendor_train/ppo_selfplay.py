"""Stage 2: Maskable PPO + Per-Seat PFSP Self-Play + Annealed PBRS & Rank Shaping (2-4P).

Flow per update:
  1. Collect `rollout_steps` synchronized Hero decisions across `num_envs` Rust games
     (external PFSP opponent seats advance in batched no-grad loops between Hero turns).
  2. Compute exact single-agent GAE returns for Seat 0 (Hero) and backfill unbiased
     zero-mean terminal outcomes for opponent seats `1..N-1` (for multi-player MCTS).
  3. Optimize clipped PPO surrogate + multi-seat value loss + entropy bonus with KL stop.
  4. Periodically snapshot policy into PFSP pool and evaluate against built-in baselines.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import splendor_engine_py as engine
from splendor_train.evaluate import evaluate_policy_vs_builtin
from splendor_train.model import (
    ACTION_DIM,
    OBS_DIM,
    VALUE_DIM,
    SplendorActorCritic,
    load_checkpoint,
    save_checkpoint,
    select_device,
)


class SnapshotPool:
    """Bounded pool of frozen historical policies for Prioritized Fictitious Self-Play (PFSP)."""

    def __init__(self, max_size: int = 12, num_players: int = 2) -> None:
        self.max_size = max_size
        self.baseline_wr = 1.0 / max(num_players, 2)
        self.snapshots: list[SplendorActorCritic] = []
        self.win_ema: list[float] = []

    def add(self, model: SplendorActorCritic, device: torch.device) -> None:
        clone = copy.deepcopy(model).to(device).eval()
        for p in clone.parameters():
            p.requires_grad_(False)
        if len(self.snapshots) >= self.max_size:
            self.snapshots.pop(1)  # keep index 0 (BC anchor)
            self.win_ema.pop(1)
        self.snapshots.append(clone)
        self.win_ema.append(self.baseline_wr)

    def sample_index(self, rng: np.random.Generator) -> int:
        n = len(self.snapshots)
        if n <= 1:
            return 0
        if rng.random() < 0.45:
            return n - 1  # latest frontier
        weights = np.array([(1.0 - w) ** 2 + 0.05 for w in self.win_ema], dtype=np.float64)
        return int(rng.choice(n, p=weights / weights.sum()))

    def record_outcome(self, snap_idx: int, outcome: float) -> None:
        if 0 <= snap_idx < len(self.win_ema):
            win = 1.0 if outcome > 0.99 else (self.baseline_wr if outcome >= 0.0 else 0.0)
            self.win_ema[snap_idx] = 0.95 * self.win_ema[snap_idx] + 0.05 * win


def sample_opponent_kinds(
    n_envs: int, num_opps: int, rng: np.random.Generator, p_selfplay: float, p_strong: float
) -> np.ndarray:
    """Sample per-seat opponent drivers `[n_envs, num_opps]`: 0=PFSP, 1=Heuristic, 2=Strong1Ply."""
    u = rng.random((n_envs, num_opps))
    return np.where(u < p_selfplay, 0, np.where(u < p_selfplay + p_strong, 2, 1)).astype(np.uint8)


def backfill_terminal_seat_values(
    term_vals: np.ndarray, done_flags: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate episode terminal seat values backward onto all Hero steps of completed episodes."""
    steps, n_envs, vdim = term_vals.shape
    targets = np.zeros_like(term_vals)
    valid = np.zeros((steps, n_envs), dtype=np.bool_)
    for i in range(n_envs):
        has_term, cur = False, np.zeros(vdim, dtype=np.float32)
        for t in range(steps - 1, -1, -1):
            if done_flags[t, i]:
                cur, has_term = term_vals[t, i], True
            if has_term:
                targets[t, i], valid[t, i] = cur, True
    return targets, valid


def run_ppo_selfplay(
    num_players: int = 2,
    bc_checkpoint: str | None = None,
    output_dir: str | None = None,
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
    opp_vf_coef: float = 0.35,
    shaping_start: float = 0.12,
    rank_blend_start: float | None = None,
    target_kl: float = 0.035,
    eval_every: int = 15,
    snapshot_every: int = 15,
    eval_games: int = 200,
    seed: int = 100,
    device_str: str = "auto",
) -> Path:
    bc_checkpoint = bc_checkpoint or f"checkpoints/p{num_players}/bc_warmstart.pt"
    out_dir = Path(output_dir or f"checkpoints/p{num_players}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if rank_blend_start is None:
        rank_blend_start = 0.0 if num_players == 2 else 0.35

    num_opps = num_players - 1
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = select_device(device_str)

    if Path(bc_checkpoint).exists():
        print(f"[PPO-{num_players}P] Loading BC warm-start: {bc_checkpoint}")
        model, _ = load_checkpoint(bc_checkpoint, device)
    else:
        print(f"[PPO-{num_players}P] BC checkpoint missing ({bc_checkpoint}); fresh init.")
        model = SplendorActorCritic().to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_start, eps=1e-5, weight_decay=1e-4)
    pool = SnapshotPool(max_size=12, num_players=num_players)
    pool.add(model, device)

    p_selfplay, p_strong = (0.45, 0.40) if num_players == 2 else (0.50, 0.35)
    env_opp_kinds = sample_opponent_kinds(num_envs, num_opps, rng, p_selfplay, p_strong)
    env_snap_idx = np.zeros((num_envs, num_opps), dtype=np.int64)

    env = engine.SplendorVecEnv(
        num_envs=num_envs,
        opponent_kinds=env_opp_kinds.reshape(-1).tolist(),
        num_players=num_players,
        seed=seed,
        color_augment=True,
        shaping_coef=shaping_start,
        rank_blend=rank_blend_start,
    )

    batch_size = num_envs * rollout_steps
    buf_obs = torch.zeros((rollout_steps, num_envs, OBS_DIM))
    buf_mask = torch.zeros((rollout_steps, num_envs, ACTION_DIM), dtype=torch.bool)
    buf_act = torch.zeros((rollout_steps, num_envs), dtype=torch.long)
    buf_logp = torch.zeros((rollout_steps, num_envs))
    buf_val = torch.zeros((rollout_steps, num_envs))
    buf_rew = torch.zeros((rollout_steps, num_envs))
    buf_done = torch.zeros((rollout_steps, num_envs))
    buf_term_seat_vals = np.zeros((rollout_steps, num_envs, VALUE_DIM), dtype=np.float32)

    def assign_episode_opponents(g_id: int, next_row: np.ndarray, outcome: float) -> None:
        for s in range(num_opps):
            if env_opp_kinds[g_id, s] == 0:
                pool.record_outcome(int(env_snap_idx[g_id, s]), outcome)
        env_opp_kinds[g_id] = next_row
        for s in range(num_opps):
            env_snap_idx[g_id, s] = pool.sample_index(rng) if next_row[s] == 0 else 0

    def sync_to_hero_turns(
        cur_obs: np.ndarray,
        cur_mask: np.ndarray,
        cur_is_hero: np.ndarray,
        cur_off: np.ndarray,
        acc_rew: np.ndarray | None = None,
        acc_done: np.ndarray | None = None,
        acc_svals: np.ndarray | None = None,
        ep_outcomes: list[float] | None = None,
        ep_rounds: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance all external PFSP opponent turns until every env awaits a Hero decision."""
        while not np.all(cur_is_hero):
            opp_idx = np.where(~cur_is_hero)[0]
            opp_acts = np.zeros(len(opp_idx), dtype=np.int64)
            next_opps = sample_opponent_kinds(len(opp_idx), num_opps, rng, p_selfplay, p_strong)
            slots = np.clip(cur_off[opp_idx].astype(np.int64) - 1, 0, num_opps - 1)
            active_snaps = env_snap_idx[opp_idx, slots]

            with torch.no_grad():
                for s_id in np.unique(active_snaps):
                    pos = np.where(active_snaps == s_id)[0]
                    g_ids = opp_idx[pos]
                    net = pool.snapshots[int(s_id)]
                    logits, _, _ = net(torch.from_numpy(cur_obs[g_ids]).to(device))
                    masked = net.mask_logits(logits, torch.from_numpy(cur_mask[g_ids]).to(device))
                    probs = torch.softmax(masked / 0.85, dim=-1)
                    opp_acts[pos] = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy()

            sub = env.step_indices(opp_idx.astype(np.uint64), opp_acts, next_opps.reshape(-1))
            cur_obs[opp_idx], cur_mask[opp_idx], cur_is_hero[opp_idx], cur_off[opp_idx] = sub[:4]
            sub_rew, sub_done, sub_out, _margin, sub_rnd, sub_sv = sub[4:]

            for k, g_id in enumerate(opp_idx):
                already_done = acc_done is not None and bool(acc_done[g_id])
                if not already_done and acc_rew is not None:
                    acc_rew[g_id] += sub_rew[k]
                if sub_done[k]:
                    if not already_done and acc_svals is not None:
                        acc_svals[g_id] = sub_sv[k]
                    if acc_done is not None:
                        acc_done[g_id] = True
                    if ep_outcomes is not None:
                        ep_outcomes.append(float(sub_out[k]))
                    if ep_rounds is not None:
                        ep_rounds.append(int(sub_rnd[k]))
                    assign_episode_opponents(int(g_id), next_opps[k], float(sub_out[k]))
        return cur_obs, cur_mask, cur_is_hero, cur_off

    obs, mask, is_hero, acting_off = sync_to_hero_turns(*env.observe())
    best_score, best_path, history = -1.0, out_dir / "best_ppo.pt", []
    t_start, total_hero_steps = time.perf_counter(), 0

    print(
        f"[PPO-{num_players}P] {total_updates} updates x {batch_size:,} hero steps "
        f"(rank_blend={rank_blend_start:.2f}->0.0) on {device}"
    )

    for update in range(1, total_updates + 1):
        frac = (update - 1) / max(total_updates - 1, 1)
        lr_now = lr_start + frac * (lr_end - lr_start)
        ent_now = ent_start + frac * (ent_end - ent_start)
        anneal = max(0.0, 1.0 - frac / 0.70)
        shaping_now, rank_now = shaping_start * anneal, rank_blend_start * anneal
        env.set_shaping_coef(shaping_now)
        env.set_rank_blend(rank_now)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # 1. Collect synchronized Hero rollout
        model.eval()
        ep_outcomes: list[float] = []
        ep_rounds: list[int] = []
        buf_term_seat_vals.fill(0.0)

        for step in range(rollout_steps):
            obs_t, mask_t = torch.from_numpy(obs).to(device), torch.from_numpy(mask).to(device)
            with torch.no_grad():
                act_t, logp_t, _, val_vec_t, _ = model.get_action_and_value(obs_t, mask_t)

            buf_obs[step], buf_mask[step] = obs_t.cpu(), mask_t.cpu()
            buf_act[step], buf_logp[step], buf_val[step] = act_t.cpu(), logp_t.cpu(), val_vec_t[:, 0].cpu()

            next_opps = sample_opponent_kinds(num_envs, num_opps, rng, p_selfplay, p_strong)
            step_out = env.step(act_t.cpu().numpy().astype(np.int64), next_opps.reshape(-1))
            obs, mask, is_hero, acting_off = step_out[:4]
            rew, done, outcomes, _m, rounds, _ah, seat_vals = step_out[4:]

            step_sv = np.zeros((num_envs, VALUE_DIM), dtype=np.float32)
            for i in np.where(done)[0]:
                step_sv[i] = seat_vals[i]
                ep_outcomes.append(float(outcomes[i]))
                ep_rounds.append(int(rounds[i]))
                assign_episode_opponents(int(i), next_opps[i], float(outcomes[i]))

            opp_rew, opp_done = np.zeros(num_envs, dtype=np.float32), done.copy()
            obs, mask, is_hero, acting_off = sync_to_hero_turns(
                obs, mask, is_hero, acting_off,
                acc_rew=opp_rew, acc_done=opp_done, acc_svals=step_sv,
                ep_outcomes=ep_outcomes, ep_rounds=ep_rounds,
            )
            buf_rew[step] = torch.from_numpy(rew + opp_rew)
            buf_done[step] = torch.from_numpy(opp_done.astype(np.float32))
            buf_term_seat_vals[step] = step_sv

        total_hero_steps += batch_size

        # 2. GAE advantages + multi-seat terminal backfill
        with torch.no_grad():
            next_val = model(torch.from_numpy(obs).to(device))[1][:, 0].cpu()
        advantages = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(num_envs)
        for t in reversed(range(rollout_steps)):
            non_term = 1.0 - buf_done[t]
            next_v = next_val if t == rollout_steps - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_v * non_term - buf_val[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            advantages[t] = last_gae
        returns = advantages + buf_val
        seat_targets, seat_valid = backfill_terminal_seat_values(buf_term_seat_vals, buf_done.numpy() > 0.5)

        b_obs = buf_obs.reshape(-1, OBS_DIM).to(device)
        b_mask = buf_mask.reshape(-1, ACTION_DIM).to(device)
        b_act = buf_act.reshape(-1).to(device)
        b_logp = buf_logp.reshape(-1).to(device)
        b_val = buf_val.reshape(-1).to(device)
        b_adv = advantages.reshape(-1).to(device)
        b_ret = returns.reshape(-1).to(device)
        b_seat_tgt = torch.from_numpy(seat_targets.reshape(-1, VALUE_DIM)).to(device)
        b_seat_valid = torch.from_numpy(seat_valid.reshape(-1)).to(device)

        # 3. PPO clipped surrogate + multi-seat value updates
        model.train()
        inds = np.arange(batch_size)
        pg_losses, v_losses, ent_vals, kls = [], [], [], []
        early_stop = False

        for _ in range(update_epochs):
            rng.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                _, new_logp, entropy, new_val_vec, _ = model.get_action_and_value(b_obs[mb], b_mask[mb], b_act[mb])
                new_val = new_val_vec[:, 0]
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    kls.append(((ratio - 1.0) - log_ratio).mean().item())

                mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)).mean()

                v_clip = b_val[mb] + (new_val - b_val[mb]).clamp(-clip_coef, clip_coef)
                v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clip - b_ret[mb]) ** 2).mean()

                mb_sv = b_seat_valid[mb]
                opp_v_loss = (
                    F.mse_loss(new_val_vec[mb_sv, 1:num_players], b_seat_tgt[mb][mb_sv, 1:num_players])
                    if mb_sv.any()
                    else torch.tensor(0.0, device=device)
                )
                if num_players < VALUE_DIM:
                    opp_v_loss = opp_v_loss + 0.05 * (new_val_vec[:, num_players:] ** 2).mean()

                ent_loss = entropy.mean()
                loss = pg_loss + vf_coef * (v_loss + opp_vf_coef * opp_v_loss) - ent_now * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append((v_loss + opp_vf_coef * opp_v_loss).item())
                ent_vals.append(ent_loss.item())

            if np.mean(kls[-max(1, batch_size // minibatch_size) :]) > target_kl:
                early_stop = True
                break

        if update % snapshot_every == 0:
            pool.add(model, device)

        if update == 1 or update % 5 == 0 or update == total_updates:
            sps = total_hero_steps / max(time.perf_counter() - t_start, 1e-3)
            wr = np.mean([1.0 if o > 0.99 else 0.0 for o in ep_outcomes]) if ep_outcomes else 0.0
            rnd = float(np.mean(ep_rounds)) if ep_rounds else 0.0
            print(
                f"Upd {update:03d}/{total_updates} | steps={total_hero_steps:7,d} ({sps:5.0f}/s) | "
                f"wr={wr*100:4.1f}% rnd={rnd:4.1f} | pg={np.mean(pg_losses):+.4f} vf={np.mean(v_losses):.4f} "
                f"ent={np.mean(ent_vals):.3f} kl={np.mean(kls):.4f}{' [KL-stop]' if early_stop else ''}"
            )

        if update % eval_every == 0 or update == total_updates:
            wr_h, dr_h, rnd_h = evaluate_policy_vs_builtin(model, "heuristic", eval_games, num_players, 30000 + update, device=device)
            wr_s, dr_s, rnd_s = evaluate_policy_vs_builtin(model, "strong", eval_games, num_players, 40000 + update, device=device)
            composite = 0.40 * wr_h + 0.60 * wr_s
            is_best = composite > best_score
            if is_best:
                best_score = composite
                save_checkpoint(
                    best_path, model, num_players, "ppo_selfplay",
                    update=update, total_hero_steps=total_hero_steps,
                    eval={
                        "num_players": num_players,
                        "vs_heuristic_win_rate": round(wr_h, 4),
                        "vs_heuristic_draw_rate": round(dr_h, 4),
                        "vs_heuristic_avg_rounds": round(rnd_h, 2),
                        "vs_strong_win_rate": round(wr_s, 4),
                        "vs_strong_draw_rate": round(dr_s, 4),
                        "vs_strong_avg_rounds": round(rnd_s, 2),
                    },
                )
            history.append({
                "update": update, "num_players": num_players, "hero_steps": total_hero_steps,
                "vs_heuristic_wr": round(wr_h, 4), "vs_strong_wr": round(wr_s, 4),
                "avg_rounds_vs_h": round(rnd_h, 2), "avg_rounds_vs_s": round(rnd_s, 2),
                "pool_size": len(pool.snapshots),
            })
            print(
                f"  >>> [Eval {num_players}P @ upd {update:03d}] vs Heuristic: {wr_h*100:5.1f}% ({rnd_h:.1f}) | "
                f"vs Strong1Ply: {wr_s*100:5.1f}% ({rnd_s:.1f}) | pool={len(pool.snapshots)}{' ★ NEW BEST' if is_best else ''}"
            )

    save_checkpoint(out_dir / "final_ppo.pt", model, num_players, "ppo_selfplay_final", total_hero_steps=total_hero_steps)
    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[PPO-{num_players}P] Done in {(time.perf_counter() - t_start) / 60:.1f} min -> {best_path}")
    return best_path


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2: Maskable PPO Self-Play for Splendor")
    p.add_argument("--num-players", type=int, default=2, choices=[2, 3, 4])
    p.add_argument("--bc-checkpoint", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--updates", type=int, default=180)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--lr-start", type=float, default=2.5e-4)
    p.add_argument("--lr-end", type=float, default=4.0e-5)
    p.add_argument("--shaping-start", type=float, default=0.12)
    p.add_argument("--rank-blend-start", type=float, default=None)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--eval-games", type=int, default=200)
    p.add_argument("--snapshot-every", type=int, default=15)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()
    run_ppo_selfplay(
        num_players=args.num_players, bc_checkpoint=args.bc_checkpoint, output_dir=args.output_dir,
        total_updates=args.updates, num_envs=args.num_envs, rollout_steps=args.rollout_steps,
        update_epochs=args.epochs, minibatch_size=args.minibatch_size, lr_start=args.lr_start,
        lr_end=args.lr_end, shaping_start=args.shaping_start, rank_blend_start=args.rank_blend_start,
        eval_every=args.eval_every, eval_games=args.eval_games, snapshot_every=args.snapshot_every,
        seed=args.seed, device_str=args.device,
    )


if __name__ == "__main__":
    main()
