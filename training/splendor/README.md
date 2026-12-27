# Splendor AI — From-Scratch Gumbel AlphaZero + Entity Transformer

Pure self-play RL pipeline for dedicated 2P / 3P / 4P **Splendor** bots (`models/splendor_az_p{N}_{params}.onnx`), served natively in `boardgame-server` via pure-Rust `tract-onnx` and parallel Determinized MCTS.

Zero BC warm-start, zero teacher bots, zero hand-crafted reward shaping.

---

## 1. Architecture

| Component | Source | Design |
|---|---|---|
| **Single-Source Rules & Obs** | `crates/engine/src/splendor/{rules,encoding}.rs` | `541`-dim viewer-isolated obs, `72` discrete actions, `determinize_by_idx`, exact $5!=120$ color symmetry. |
| **Batched Gumbel MCTS** | `crates/engine/src/{gumbel_mcts,training}.rs` | Game-agnostic Rayon-parallel Determinized Gumbel AlphaZero (Sequential Halving + completed-Q `v_mix`), exposed via thin PyO3 glue (`crates/engine-py`). |
| **Entity Transformer** | `splendor_train/model.py` | 39 entity tokens (global, 12 board + 3 reserved cards, 5 nobles, self, 3 opponents + 9 opp-reserved, 5 colors) -> Pre-Norm Transformer + SwiGLU -> action-aligned heads + 4-seat value + game-end aux. Pure ONNX opset-17. |
| **Training Loop** | `splendor_train/az_train.py` | Pure from-scratch self-play -> circular Replay Buffer -> supervised fit on `(improved_policy, 4-seat outcome, aux)` -> milestone checkpoints + auto ONNX export. |
| **Serving MCTS** | `crates/engine/src/mcts.rs` & `crates/server/src/bot.rs` | Pure-Rust `tract-onnx` + Rayon-parallel multi-world Determinized PUCT MCTS. |

---

## 2. Model Profiles & Naming

| Profile | Architecture | Params / ONNX | Envs × Sims | Buffer | Default Budget | ONNX Output (2P example) |
|---|---|---|---:|---:|---:|---|
| **`1m`** | `d=128, L=4, H=4, ffn=352` | 964k (~3.7 MB) | `128 × 24` | 300K | **2h** | `models/splendor_az_p2_964k.onnx` |
| **`3m`** | `d=192, L=6, H=6, ffn=512` | 3.0M (~11.6 MB) | `512 × 64` | 1.0M | **24h** | `models/splendor_az_p2_3m.onnx` |
| **`8m`** | `d=256, L=9, H=8, ffn=768` | 8.1M (~31.4 MB) | `512 × 64` | 1.5M | **24h** | `models/splendor_az_p2_8m.onnx` |

- **Checkpoints**: auto-incremented per run as `checkpoints/az_p{N}_{id}/` (e.g., `checkpoints/az_p2_1/`, `checkpoints/az_p2_2/`).
- **ONNX**: named `models/splendor_az_p{N}_{param_size}.onnx` (overwritten in place per player count & parameter size).

---

## 3. Training Commands

```bash
cd training/splendor
uv sync --python 3.13

# Auto-detects hardware (CUDA -> 3m, MPS -> 1m); creates checkpoints/az_p{N}_{next_id}/:
uv run python scripts/train_all.py 2
uv run python scripts/train_all.py 4

# Explicit model scale / hours / resume (macOS, Linux, Windows):
uv run python scripts/train_all.py 2 1m --hours 2
uv run python scripts/train_all.py 2 3m --hours 24
uv run python scripts/train_all.py 2 8m --hours 24
uv run python scripts/train_all.py 2 8m --resume             # resume latest id (az_p2_<latest>)
uv run python scripts/train_all.py 2 8m --resume 2           # resume specific id (az_p2_2)
uv run python scripts/train_all.py 2 8m --hours 12 --resume 1
```

Individual steps:

```bash
uv run maturin develop --uv --release --manifest-path ../../crates/engine-py/Cargo.toml
uv run python -m splendor_train.az_train --num-players 2 --profile 8m --hours 24
uv run python -m splendor_train.export_onnx --checkpoint checkpoints/az_p2_1/best.pt
```

---

## 4. 4-Layer Benchmark Suite

All evaluations use **Duplicate Deals** (identical shuffled deck rotated across all seats) to cut card-luck variance.

1. **Sanity Floor (`0-sim`)**: `vs Random`, `vs Heuristic (0-ply)`, `vs Strong1Ply (1-ply)`
2. **Strong Search Baseline**: `vs HeuristicMCTS-128` (pure-Rust lookahead search)
3. **Elo Ladder**: Bradley-Terry Elo across saved milestones (`checkpoints/az_p{N}_{id}/milestones/*.pt`, anchored at `Strong1Ply = 1000`)
4. **MCTS Scaling & Calibration**: `32-sim vs 0-sim` and `128-sim vs 32-sim` self-duels, average winning rounds (top human 2P ≈ 22–24), and Value Brier/MSE

```bash
# Python 4-layer benchmark:
cd training/splendor
uv run python -m splendor_train.evaluate --checkpoint checkpoints/az_p2_1/best.pt --deals 50

# Deployed Rust ONNX + parallel MCTS vs legacy PPO or HeuristicMCTS (from repo root):
TEST_ONNX_MODEL=models/splendor_az_p2_3m.onnx BENCH_OPP=models/splendor_ppo_2.onnx \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server onnx_tests -- --nocapture

TEST_ONNX_MODEL=models/splendor_az_p2_3m.onnx BENCH_OPP=heuristic_mcts \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server onnx_tests -- --nocapture
```

---

## 5. References

- **Gumbel AlphaZero** — I. Danihelka et al., *"Policy improvement by planning with Gumbel,"* ICLR 2022.
- **AlphaZero** — D. Silver et al., *"A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play,"* Science 2018.
- **KataGo Auxiliary Targets** — D. J. Wu, *"Accelerating Self-Play Learning in Go,"* arXiv:1902.10565, 2019.
- **IS-MCTS (Determinization)** — P. I. Cowling et al., *"Information Set Monte Carlo Tree Search,"* IEEE TCIAIG 2012.
