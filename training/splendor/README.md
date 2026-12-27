# Splendor AI — From-Scratch Gumbel AlphaZero + Entity Transformer

Pure self-play RL pipeline for dedicated 2P / 3P / 4P **Splendor** bots (`models/splendor_az_{2,4}.onnx`), served natively in `boardgame-server` via pure-Rust `tract-onnx` and parallel Determinized MCTS.

Zero BC warm-start, zero teacher bots, zero hand-crafted reward shaping.

---

## 1. Architecture

| Component | Source | Design |
|---|---|---|
| **Single-Source Rules & Obs** | `crates/engine/src/splendor/ai.rs` | `541`-dim viewer-isolated obs, `72` discrete actions, `determinize_by_idx`, exact $5!=120$ color symmetry. |
| **Batched Gumbel MCTS** | `crates/engine-py/src/lib.rs` | Lockstep Rayon-parallel Determinized Gumbel AlphaZero (Sequential Halving + completed-Q `v_mix`), single batched GPU forward per step. |
| **Entity Transformer** | `splendor_train/model.py` | 39 entity tokens (global, 12 board + 3 reserved cards, 5 nobles, self, 3 opponents + 9 opp-reserved, 5 colors) -> Pre-Norm Transformer + SwiGLU -> action-aligned heads + 4-seat value + game-end aux. Pure ONNX opset-17. |
| **Training Loop** | `splendor_train/az_train.py` | Pure from-scratch self-play -> circular Replay Buffer -> supervised fit on `(improved_policy, 4-seat outcome, aux)` -> milestone checkpoints + auto ONNX export. |
| **Serving MCTS** | `crates/engine/src/mcts.rs` & `crates/server/src/bot.rs` | Pure-Rust `tract-onnx` + Rayon-parallel multi-world Determinized PUCT MCTS. |

---

## 2. Hardware Profiles

| Profile | Target Hardware | Model Size | Envs × Sims | Buffer | Default Budget |
|---|---|---|---:|---:|---:|
| **`m5`** | Apple M5 (16GB Unified, MPS FP16 infer) | `d=128, L=4, H=4` (~0.91M, ~3.6 MB ONNX) | `128 × 16` | 250K | **2h** |
| **`4070ti`** | RTX 4070 Ti (16GB VRAM, CUDA BF16) | `d=192, L=6, H=6` (~2.89M, ~11.5 MB ONNX) | `512 × 32` | 1M | **24h** |

Both models deploy directly on Apple M5 via `tract-onnx` with zero C++ dependencies.

---

## 3. Training Commands

```bash
cd training/splendor
uv sync --python 3.13

# Auto-detects hardware (CUDA -> 4070ti, MPS -> m5) and trains specialist model:
uv run python scripts/train_all.py 2            # 2P specialist -> models/splendor_az_2.onnx
uv run python scripts/train_all.py 4            # 4P specialist -> models/splendor_az_4.onnx

# Explicit profile / time override / resume (works identically on macOS, Linux, Windows):
uv run python scripts/train_all.py 2 m5
uv run python scripts/train_all.py 2 4070ti
uv run python scripts/train_all.py 2 4070ti --hours 12 --resume
```

Individual steps:

```bash
uv run maturin develop --uv --release --manifest-path ../../crates/engine-py/Cargo.toml
uv run python -m splendor_train.az_train --num-players 2 --profile 4070ti --hours 24
uv run python -m splendor_train.export_onnx --checkpoint checkpoints/az_p2/best.pt
```

---

## 4. 4-Layer Benchmark Suite

All evaluations use **Duplicate Deals** (identical shuffled deck rotated across all seats) to cut card-luck variance.

1. **Sanity Floor (`0-sim`)**: `vs Random`, `vs Heuristic (0-ply)`, `vs Strong1Ply (1-ply)`
2. **Strong Search Baseline**: `vs HeuristicMCTS-128` (pure-Rust lookahead search)
3. **Elo Ladder**: Bradley-Terry Elo across saved milestones (`checkpoints/az_p{N}/milestones/*.pt`, anchored at `Strong1Ply = 1000`)
4. **MCTS Scaling & Calibration**: `32-sim vs 0-sim` and `128-sim vs 32-sim` self-duels, average winning rounds (top human 2P ≈ 22–24), and Value Brier/MSE

```bash
# Python 4-layer benchmark:
cd training/splendor
uv run python -m splendor_train.evaluate --checkpoint checkpoints/az_p2/best.pt --deals 50

# Deployed Rust ONNX + parallel MCTS vs legacy PPO or HeuristicMCTS (from repo root):
TEST_ONNX_MODEL=models/splendor_az_2.onnx BENCH_OPP=models/splendor_ppo_2.onnx \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server onnx_tests -- --nocapture

TEST_ONNX_MODEL=models/splendor_az_2.onnx BENCH_OPP=heuristic_mcts \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server onnx_tests -- --nocapture
```

---

## 5. References

- **Gumbel AlphaZero** — I. Danihelka et al., *"Policy improvement by planning with Gumbel,"* ICLR 2022.
- **AlphaZero** — D. Silver et al., *"A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play,"* Science 2018.
- **KataGo Auxiliary Targets** — D. J. Wu, *"Accelerating Self-Play Learning in Go,"* arXiv:1902.10565, 2019.
- **IS-MCTS (Determinization)** — P. I. Cowling et al., *"Information Set Monte Carlo Tree Search,"* IEEE TCIAIG 2012.
