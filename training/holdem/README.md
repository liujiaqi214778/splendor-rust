# Texas Hold'em AI — DeepMind R-NaD (2–10 Players)

From-scratch **Regularized Nash Dynamics (R-NaD)** self-play pipeline for 2–10 player No-Limit Texas Hold'em (`models/holdem_rnad_p{N}_{params}.onnx`), served natively in `boardgame-server` via pure-Rust `tract-onnx` with `<1ms` mixed-strategy policy sampling (zero MCTS).

---

## 1. Architecture

| Component | Source | Design |
|---|---|---|
| **Single-Source Rules & Obs** | `crates/games/holdem/{rules,eval,encoding}.rs` | `279`-dim viewer-isolated obs (2–10 seats + 16-step betting history), `8` discrete pot-fraction betting actions, ~20ns bitboard 7-card evaluator. |
| **Vectorized R-NaD Rollouts** | `crates/engine/rnad.rs` & `crates/engine-py/holdem.rs` | Game-agnostic Rayon-parallel episode collector & Duplicate-Deal `mBB/hand` evaluator, exposed via shared `boardgame_engine_py`. |
| **Residual SwiGLU Net** | `training/holdem/model.py` | Pre-Norm Residual SwiGLU network outputting `(logits [B, 8], value [B, 1])`. Pure ONNX opset-17 with dynamic batch axis. |
| **R-NaD Trainer** | `training/holdem/train.py` | Double-buffered self-play + per-seat backward V-trace with KL reward transformation + NeuRD thresholded policy loss + EMA target & periodic anchor sync (`pi_reg <- pi_target`). CUDA-only `torch.compile(reduce-overhead)`. |
| **Online Serving** | `crates/server/bot.rs` | Pure-Rust `tract-onnx` reading `"inference_mode": "policy_sample"` from `.meta.json` to sample mixed strategies directly (`<1ms`, no MCTS). |

---

## 2. Model Profiles & Naming

| Profile | Architecture | Params / ONNX | Envs (Double-Buf) | Default Budget | ONNX Output (2P example) |
|---|---|---|---:|---:|---|
| **`1m`** | `d=192, B=4, ffn=384` | ~1.0M (~4 MB) | `1024 (2×512)` | **2h** | `models/holdem_rnad_p2_1m.onnx` |
| **`3m`** | `d=288, B=6, ffn=576` | ~3.1M (~12 MB) | `2048 (2×1024)` | **24h** | `models/holdem_rnad_p2_3m.onnx` |
| **`8m`** | `d=384, B=8, ffn=832` | ~7.9M (~31 MB) | `2048 (2×1024)` | **24h** | `models/holdem_rnad_p2_8m.onnx` |

- **Checkpoints**: auto-incremented per run as `checkpoints/rnad_p{N}_{id}/` (e.g., `checkpoints/rnad_p2_1/`, `checkpoints/rnad_p6_1/`).
- **ONNX**: named `models/holdem_rnad_p{N}_{param_size}.onnx` + `.meta.json` (`"inference_mode": "policy_sample"`).

---

## 3. Training & Evaluation Commands

```bash
cd training/holdem
uv sync --python 3.13

# Auto-detects hardware (CUDA -> 3m, MPS -> 1m):
uv run python train.py 2                    # 2P Heads-Up No-Limit
uv run python train.py 6 3m --hours 24      # 6-Max specialist
uv run python train.py 10 1m --hours 2      # 10-Max full ring on Apple M5

# Resume latest or specific run id:
uv run python train.py 2 3m --resume
uv run python train.py 2 3m --resume 1

# Standalone Duplicate-Deal benchmark (mBB/hand vs Random, CallStation, Heuristic):
uv run python evaluate.py --checkpoint checkpoints/rnad_p2_1/best.pt --deals 250

# Manual ONNX export:
uv run python export_onnx.py --checkpoint checkpoints/rnad_p2_1/best.pt
```

---

## 4. References

- **R-NaD** — J. Perolat et al., *"Mastering the game of Stratego with model-free multiagent reinforcement learning,"* Science 2022.
- **NeuRD** — S. Hennes et al., *"Neural Replicator Dynamics,"* AAMAS 2020.
- **V-trace** — L. Espeholt et al., *"IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures,"* ICML 2018.
