#!/usr/bin/env bash
# End-to-end From-Scratch Gumbel AlphaZero training for Splendor (2P / 3P / 4P):
#   Usage:
#     ./scripts/train_all.sh 2                # Auto profile (CUDA -> 4070ti 24h, MPS -> m5 2h)
#     ./scripts/train_all.sh 4                # Train 4-player specialist
#     ./scripts/train_all.sh 2 m5             # Apple M5 16GB preset (~2h, 0.9M Transformer)
#     ./scripts/train_all.sh 2 4070ti         # RTX 4070 Ti 16GB preset (~24h, 2.9M Transformer)
#     HOURS=6 RESUME=1 ./scripts/train_all.sh 2 4070ti
set -euo pipefail
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TRAIN_DIR}/../.." && pwd)"

NUM_PLAYERS="${1:-${NUM_PLAYERS:-2}}"
PROFILE="${2:-${PROFILE:-auto}}"

if [[ "${NUM_PLAYERS}" != "2" && "${NUM_PLAYERS}" != "3" && "${NUM_PLAYERS}" != "4" ]]; then
  echo "Error: NUM_PLAYERS must be 2, 3, or 4 (got '${NUM_PLAYERS}')" >&2
  exit 1
fi

CKPT_DIR="checkpoints/az_p${NUM_PLAYERS}"
BEST_CKPT="${CKPT_DIR}/best.pt"
OUT_ONNX="${REPO_ROOT}/models/splendor_az_${NUM_PLAYERS}.onnx"

EXTRA_ARGS=()
[[ -n "${HOURS:-}" ]] && EXTRA_ARGS+=(--hours "${HOURS}")
[[ -n "${MAX_ITERS:-}" ]] && EXTRA_ARGS+=(--max-iters "${MAX_ITERS}")
[[ -n "${NUM_ENVS:-}" ]] && EXTRA_ARGS+=(--num-envs "${NUM_ENVS}")
[[ -n "${NUM_SIMS:-}" ]] && EXTRA_ARGS+=(--num-sims "${NUM_SIMS}")
[[ "${RESUME:-0}" == "1" ]] && EXTRA_ARGS+=(--resume)

cd "${TRAIN_DIR}"

echo "=== Splendor ${NUM_PLAYERS}P Gumbel AlphaZero (From Scratch) ==="
echo "    Profile     : ${PROFILE} ${HOURS:+(hours=${HOURS})}"
echo "    Checkpoints : ${CKPT_DIR}/"
echo "    ONNX Output : ${OUT_ONNX}"
echo ""

echo "=== [1/4] Building Rust PyO3 Batched Gumbel MCTS Engine (release) ==="
uv run maturin develop --uv --release --manifest-path "${REPO_ROOT}/crates/engine-py/Cargo.toml"

echo "=== [2/4] Training Entity Transformer via Gumbel AlphaZero (${NUM_PLAYERS}P) ==="
uv run python -m splendor_train.az_train \
  --num-players "${NUM_PLAYERS}" \
  --profile "${PROFILE}" \
  --output-dir "${CKPT_DIR}" \
  --onnx-output "${OUT_ONNX}" \
  "${EXTRA_ARGS[@]}"

echo "=== [3/4] Exporting Final ONNX Model -> ${OUT_ONNX} ==="
uv run python -m splendor_train.export_onnx \
  --checkpoint "${BEST_CKPT}" \
  --output "${OUT_ONNX}"

echo "=== [4/4] Running 4-Layer Benchmark (${NUM_PLAYERS}P) ==="
uv run python -m splendor_train.evaluate \
  --checkpoint "${BEST_CKPT}" \
  --num-players "${NUM_PLAYERS}" \
  --deals 50
