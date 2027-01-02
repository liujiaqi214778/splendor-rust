# Splendor AI — From-Scratch Gumbel AlphaZero + Entity Transformer

Pure self-play RL pipeline for dedicated 2P / 3P / 4P **Splendor** bots (`models/splendor/splendor_az_p{N}_{params}.onnx`), served natively in `boardgame-server` via pure-Rust `tract-onnx` and parallel Determinized Gumbel MCTS.

Zero BC warm-start, zero teacher bots, zero hand-crafted reward shaping.

---

## 1. Architecture

![Splendor AI Training & Inference Pipeline](../../docs/assets/ai_training_pipeline.svg)

| Component | Source | Design |
|---|---|---|
| **Single-Source Rules & Obs** | `crates/games/splendor/{cards,rules,encoding}.rs` | Compile-time static card catalog, `Copy` `SplendorState`, `541`-dim viewer-isolated obs, `72` discrete actions, `determinize_by_idx`, exact $5!=120$ color symmetry, and minimal `SPLENDOR_SPEC` struct exposed via PyO3. |
| **Batched Gumbel MCTS** | `crates/engine/{gumbel_mcts,training}.rs` | Game-agnostic Rayon-parallel Determinized Gumbel AlphaZero (Sequential Halving + completed-Q `v_mix`, stack buffers + node slab reuse, configurable `GumbelConfig` decay), exposed via thin PyO3 glue (`crates/engine-py`). |
| **Replay Buffer** | `training/splendor/train.py` | Circular sliding-window ring buffer storing 5 aligned tensors (`obs` fp16, `mask` bool, `pi`/`val`/`aux` fp32); resides directly in CUDA VRAM for zero-H2D sampling (with pinned-host DMA fallback). |
| **Entity Transformer** | `training/common/model.py` & `training/splendor/model.py` | Reusable Pre-Norm Transformer + fused SDPA + SwiGLU blocks in `training/common/`; 39 entity tokens derived from Rust `SPLENDOR_SPEC` -> action-aligned heads + 4-seat value + game-end aux. Exports explicit `MatMul+Softmax` ONNX opset-17. |
| **Serving Inference** | `crates/engine/gumbel_mcts.rs` & `crates/server/bot.rs` | Pure-Rust `tract-onnx` + single-flight `OnceCell` shared `Arc` weight cache + lock-free `ComputePool` offload + Determinized Gumbel MCTS. |

### 1.1 Self-Play Engine

![Self-Play Engine](../../docs/assets/ai_self_play.svg)

### 1.2 Replay Buffer

![Replay Buffer](../../docs/assets/ai_replay_buffer.svg)

### 1.3 Entity Transformer & Trainer

![Entity Transformer & Trainer](../../docs/assets/ai_entity_transformer.svg)

### 1.4 Online Inference & Serving

![Online Inference & Serving](../../docs/assets/ai_online_inference.svg)

---

## 2. Model Profiles & Naming

| Profile | Architecture | Params / ONNX | Envs × Sims | Buffer | Default Budget | ONNX Output (2P example) |
|---|---|---|---:|---:|---:|---|
| **`1m`** | `d=128, L=4, H=4, ffn=352` | 964k (~3.7 MB) | `256 (2×128) × 24` | 300K | **2h** | `models/splendor/splendor_az_p2_964k.onnx` |
| **`3m`** | `d=192, L=6, H=6, ffn=512` | 3.0M (~11.6 MB) | `1024 (2×512) × 64` | 1.0M | **24h** | `models/splendor/splendor_az_p2_3m.onnx` |
| **`8m`** | `d=256, L=9, H=8, ffn=768` | 8.27M (~31.4 MB) | `2048 (2×1024) × 64` | 1.5M | **24h** | `models/splendor/splendor_az_p2_8m.onnx` |

- **Checkpoints**: auto-incremented per run as `checkpoints/az_p{N}_{id}/` (e.g., `checkpoints/az_p2_1/`, `checkpoints/az_p2_2/`).
- **ONNX**: named `models/splendor/splendor_az_p{N}_{param_size}.onnx` (overwritten in place per player count & parameter size).

---

## 3. Training Commands

```bash
cd training/splendor
uv sync --python 3.13

# Auto-detects hardware (CUDA -> 3m, MPS -> 1m); creates checkpoints/az_p{N}_{next_id}/:
uv run python train.py 2
uv run python train.py 4

# Explicit model scale / hours / resume (macOS, Linux, Windows):
uv run python train.py 2 1m --hours 2
uv run python train.py 2 3m --hours 24
uv run python train.py 2 8m --hours 24
uv run python train.py 2 8m --resume             # resume latest id (az_p2_<latest>)
uv run python train.py 2 8m --resume 2           # resume specific id (az_p2_2)
uv run python train.py 2 8m --hours 12 --resume 1

# Manual ONNX export:
uv run python export_onnx.py --checkpoint checkpoints/az_p2_1/best.pt
```

---

## 4. 4-Layer Benchmark Suite & ONNX Head-to-Head Evaluation

All evaluations use **Duplicate Deals** (identical shuffled deck rotated across all seats) to cut card-luck variance.

![BatchedEvalPool Cross-Game GPU Evaluation](../../docs/assets/batched_eval_pool.svg)

`BatchedEvalPool` (`crates/engine/training.rs::BatchedEvalEngine`, exposed via PyO3) runs `deals × players` games concurrently in Rust and pauses every game's `GumbelTree` whenever a leaf needs neural evaluation, packing all active observations into one `[M, 541]` GPU batch per step.

1. **Sanity Floor (`0-sim`)**: `vs Random`, `vs Heuristic (0-ply)`, `vs Strong1Ply (1-ply)`
2. **Strong Search Baseline**: `vs HeuristicMCTS-128` (pure-Rust lookahead search)
3. **Elo Ladder**: Bradley-Terry Elo across saved milestones (`checkpoints/az_p{N}_{id}/milestones/*.pt`, anchored at `Strong1Ply = 1000`)
4. **MCTS Scaling & Calibration**: `32-sim vs 0-sim` and `128-sim vs 32-sim` self-duels, average winning rounds (top human 2P ≈ 22–24), and Value Brier/MSE

```bash
# 1. Python 4-layer benchmark on a .pt checkpoint (GPU-batched via PyO3 BatchedEvalPool):
cd training/splendor
uv run python evaluate.py --checkpoint checkpoints/az_p2_1/best.pt --deals 50

# 2. Deployed Rust ONNX head-to-head benchmark (pure-Rust `tract-onnx` CPU multi-threaded, from repo root):
#    Tests exact production serving (`OnnxMctsBot` + K-world determinized Gumbel MCTS, one game per CPU thread).
TEST_ONNX_MODEL=models/splendor/splendor_az_p2_3m.onnx BENCH_OPP=models/splendor/splendor_ppo_2.onnx \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server --lib onnx_tests -- --nocapture

TEST_ONNX_MODEL=models/splendor/splendor_az_p2_3m.onnx BENCH_OPP=heuristic_mcts \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server --lib onnx_tests -- --nocapture

# 3. Fast Rust `ort_bench` (`--features ort-coreml`: optional ONNX Runtime + Apple CoreML GPU/ANE, from repo root):
#    drives `BatchedEvalEngine` cross-game batching on CoreML (~5–6x faster at 100g × 128-sim;
#    Optional `ORT_COREML_CACHE=<dir>` persists compiled CoreML models (omit to keep compilation in-memory only).
#    Prebuilt `libonnxruntime` downloads into `target/ort-cache` (via `.cargo/config.toml`), cleaned by `cargo clean`.
TEST_ONNX_MODEL=~/.cache/boardgame-server/models/splendor/splendor_az_p2_3m.onnx \
  BENCH_OPP=~/.cache/boardgame-server/models/splendor/splendor_az_p2_1m.onnx \
  BENCH_PLAYERS=2 BENCH_GAMES=100 TEST_MCTS_SIMS=128 \
  ORT_COREML_CACHE=target/ort-coreml-cache \
  cargo test --release -p boardgame-server --features ort-coreml --lib ort_bench -- --nocapture

# Clean downloaded ONNX Runtime lib & CoreML cache (all under `target/`, or just run `cargo clean`):
cargo clean --release -p ort -p ort-sys && rm -rf target/ort-cache target/ort-coreml-cache
```

---

## 5. References

- **Gumbel AlphaZero** — I. Danihelka et al., *"Policy improvement by planning with Gumbel,"* ICLR 2022.
- **AlphaZero** — D. Silver et al., *"A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play,"* Science 2018.
- **KataGo Auxiliary Targets** — D. J. Wu, *"Accelerating Self-Play Learning in Go,"* arXiv:1902.10565, 2019.
- **IS-MCTS (Determinization)** — P. I. Cowling et al., *"Information Set Monte Carlo Tree Search,"* IEEE TCIAIG 2012.
