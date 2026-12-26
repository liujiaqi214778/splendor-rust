#!/usr/bin/env bash
# End-to-end parameterized training script for Splendor Neural+MCTS Bot (2P / 3P / 4P):
#   Usage:
#     ./scripts/train_all.sh 4                    # Train 4-player model -> models/splendor_ppo_4.onnx
#     NUM_PLAYERS=3 ./scripts/train_all.sh        # Train 3-player model -> models/splendor_ppo_3.onnx
#     ./scripts/train_all.sh                      # Train 2-player model -> models/splendor_ppo_2.onnx
#
#   Pipeline:
#     1. Compile Rust PyO3 vectorized engine (`crates/engine-py`)
#     2. Stage 1: Behavior Cloning warm-start with 5! color symmetry & 4-seat value supervision
#     3. Stage 2: Maskable PPO + Heterogeneous Per-Seat PFSP Self-Play + Annealed PBRS & Rank Shaping
#     4. Export best checkpoint to `models/splendor_ppo_${NUM_PLAYERS}.onnx` + `.meta.json`
#     5. Final benchmark vs Random / HeuristicBot / Strong 1-ply Heuristic at ${NUM_PLAYERS}P
set -euo pipefail
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TRAIN_DIR}/../.." && pwd)"

NUM_PLAYERS="${1:-${NUM_PLAYERS:-2}}"
if [[ "${NUM_PLAYERS}" != "2" && "${NUM_PLAYERS}" != "3" && "${NUM_PLAYERS}" != "4" ]]; then
  echo "Error: NUM_PLAYERS must be 2, 3, or 4 (got '${NUM_PLAYERS}')" >&2
  exit 1
fi

# Sensible per-player-count training budgets (all overridable via environment variables)
case "${NUM_PLAYERS}" in
  2)
    DEFAULT_BC_GAMES=5000
    DEFAULT_PPO_UPDATES=180
    ;;
  3)
    DEFAULT_BC_GAMES=6000
    DEFAULT_PPO_UPDATES=220
    ;;
  4)
    DEFAULT_BC_GAMES=7000
    DEFAULT_PPO_UPDATES=260
    ;;
esac

BC_GAMES="${BC_GAMES:-${DEFAULT_BC_GAMES}}"
BC_EPOCHS="${BC_EPOCHS:-14}"
PPO_UPDATES="${PPO_UPDATES:-${DEFAULT_PPO_UPDATES}}"
NUM_ENVS="${NUM_ENVS:-128}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-64}"

CKPT_DIR="checkpoints/p${NUM_PLAYERS}"
BC_CKPT="${CKPT_DIR}/bc_warmstart.pt"
BEST_CKPT="${CKPT_DIR}/best_ppo.pt"
OUT_ONNX="${REPO_ROOT}/models/splendor_ppo_${NUM_PLAYERS}.onnx"

cd "${TRAIN_DIR}"

echo "=== Training Splendor ${NUM_PLAYERS}P Neural+MCTS Bot ==="
echo "    Checkpoints : ${CKPT_DIR}/"
echo "    ONNX Output : ${OUT_ONNX}"
echo "    Budget      : BC=${BC_GAMES} games x ${BC_EPOCHS} epochs | PPO=${PPO_UPDATES} updates x ${NUM_ENVS} envs x ${ROLLOUT_STEPS} steps"
echo ""

echo "=== [1/5] Building Rust PyO3 vectorized engine (release) ==="
uv run maturin develop --uv --release --manifest-path "${REPO_ROOT}/crates/engine-py/Cargo.toml"

echo "=== [2/5] Stage 1: Behavior Cloning Warm-Start (${NUM_PLAYERS}P) ==="
uv run python -m splendor_train.bc_pretrain \
  --num-players "${NUM_PLAYERS}" \
  --games "${BC_GAMES}" \
  --epochs "${BC_EPOCHS}" \
  --output "${BC_CKPT}"

echo "=== [3/5] Stage 2: Maskable PPO + Per-Seat PFSP Self-Play (${NUM_PLAYERS}P) ==="
uv run python -m splendor_train.ppo_selfplay \
  --num-players "${NUM_PLAYERS}" \
  --bc-checkpoint "${BC_CKPT}" \
  --output-dir "${CKPT_DIR}" \
  --updates "${PPO_UPDATES}" \
  --num-envs "${NUM_ENVS}" \
  --rollout-steps "${ROLLOUT_STEPS}"

echo "=== [4/5] Exporting ONNX model -> ${OUT_ONNX} ==="
uv run python -m splendor_train.export_onnx \
  --checkpoint "${BEST_CKPT}" \
  --output "${OUT_ONNX}"

echo "=== [5/5] Final Benchmark (${NUM_PLAYERS}P Pure Neural Policy, 0-sim) ==="
uv run python -m splendor_train.evaluate \
  --checkpoint "${BEST_CKPT}" \
  --num-players "${NUM_PLAYERS}" \
  --games 200
