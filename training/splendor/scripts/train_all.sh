#!/usr/bin/env bash
# End-to-end training script for Splendor Neural+MCTS Bot (Route B):
#   1. Compile Rust PyO3 vectorized engine (`crates/engine-py`)
#   2. Stage 1: Behavior Cloning warm-start with 5! color symmetry
#   3. Stage 2: Maskable PPO + PFSP Self-Play + Annealed PBRS
#   4. Export best checkpoint to `models/splendor_ppo.onnx` + `.meta.json`
#   5. Final benchmark vs Random / HeuristicBot / Strong 1-ply Heuristic
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TRAIN_DIR}/../.." && pwd)"

cd "${TRAIN_DIR}"

echo "=== [1/5] Building Rust PyO3 vectorized engine (release) ==="
uv run maturin develop --uv --release --manifest-path "${REPO_ROOT}/crates/engine-py/Cargo.toml"

echo "=== [2/5] Stage 1: Behavior Cloning Warm-Start ==="
uv run python -m splendor_train.bc_pretrain \
  --games "${BC_GAMES:-5000}" \
  --epochs "${BC_EPOCHS:-14}" \
  --output checkpoints/bc_warmstart.pt

echo "=== [3/5] Stage 2: Maskable PPO + PFSP Self-Play ==="
uv run python -m splendor_train.ppo_selfplay \
  --bc-checkpoint checkpoints/bc_warmstart.pt \
  --output-dir checkpoints \
  --updates "${PPO_UPDATES:-180}" \
  --num-envs "${NUM_ENVS:-128}" \
  --rollout-steps "${ROLLOUT_STEPS:-64}"

echo "=== [4/5] Exporting ONNX model for Rust boardgame-server ==="
uv run python -m splendor_train.export_onnx \
  --checkpoint checkpoints/best_ppo.pt \
  --output "${REPO_ROOT}/models/splendor_ppo.onnx"

echo "=== [5/5] Final Benchmark (Pure Neural Policy, 0-sim) ==="
uv run python -m splendor_train.evaluate \
  --checkpoint checkpoints/best_ppo.pt \
  --games 200
