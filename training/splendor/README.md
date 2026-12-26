# Splendor AI — BC Warm-Start + Maskable PPO + Online Determinized MCTS

Offline RL training pipeline for the dedicated **Splendor** neural bot (`models/splendor_ppo_{2,4}.onnx`), served natively in `boardgame-server` via pure-Rust `tract-onnx` and generic Determinized PUCT MCTS (`crates/engine/src/mcts.rs`).

![AI Training & Serving Pipeline](../../docs/assets/ai_training_pipeline.svg)

---

## 1. Core Design

| Component | Source | Key Idea |
|---|---|---|
| **Single-Source Encoder & Rules** | `crates/engine/src/splendor/ai.rs` & `rules.rs` | `541`-dim canonical viewer-isolated observation, `72`-dim action mask, exact $5!=120$ color-permutation bijection, zero-JSON rules — linked by both PyO3 training and Rust serving (**zero train/serve drift**). |
| **Vectorized Self-Play Env** | `crates/engine-py/src/lib.rs` | Rayon-parallel `SplendorVecEnv` (~3,500 Hero steps/s on Apple M5; ~500K BC samples in <1 s), supporting 2–4 players, per-seat heterogeneous opponents, and annealed PBRS + rank shaping. |
| **Entity-Aligned Actor-Critic** | `splendor_train/model.py` | 825K-param network sharing weights across 15 cards, 5 nobles, 3 opponent seats (DeepSets masked mean/max), and 5 gem colors (incidence-matrix equivariant pair/triple heads) + 4-seat clockwise value head `[v_self, v_opp1, v_opp2, v_opp3]`. |
| **Stage 1: BC Warm-Start** | `splendor_train/bc_pretrain.py` | DAgger-style imitation of 1-ply teacher ($\epsilon=0.08$ exploration, clean teacher labels) supervising policy, 4-seat value, and KataGo auxiliary targets (score margin, turns left). Eliminates RL cold-start collapse. |
| **Stage 2: Maskable PPO + PFSP** | `splendor_train/ppo_selfplay.py` | Synchronized Hero-turn macro-stepping (exact single-agent GAE $\gamma=0.99, \lambda=0.95$), invalid-action logit masking (`-1e9`), per-seat PFSP historical pool + 1-ply/0-ply mix, zero-mean terminal payoffs with annealed shaping. |
| **Stage 3: Online Determinized MCTS** | `crates/engine/src/mcts.rs` & `crates/server/src/bot.rs` | Pure-Rust `tract-onnx` (~0.8 ms/forward) + 2 worlds × 32 PUCT sims (~44 ms/move) with dynamic FPU (`parent_q - 0.25`), prior temperature `T=1.5`, and zero-sum per-seat value backpropagation. |

### Why BC + Maskable PPO + Online MCTS (vs. Gumbel AlphaZero)?
- **1× vs. 16–32× inference per training step**: trains to strong play in **13–25 min on a laptop CPU** (~3,500 Hero steps/s).
- **Natural handling of hidden info & random draws**: PPO learns expectation over stochastic card flips; online Determinized MCTS handles tactical lookahead and hidden decks at serving time.

---

## 2. Benchmarks (Apple M5, 10-Core CPU, 16 GB)

Fair seat rotation, `color_augment = False`, official 15-point Splendor:

### 2-Player (`models/splendor_ppo_2.onnx`, equal baseline = 50%)

| Bot | Search | Latency / Move | vs `HeuristicBot` (0-ply) | vs `Strong1Ply` (1-ply) | Avg Rounds |
|---|---|---:|---:|---:|---:|
| `HeuristicBot` (`id=0`) | 0-ply | < 0.05 ms | 47.7% | 33.0% | 28.8 |
| *Ablation:* Flat Residual MLP | 0-sim | ~0.5 ms | 49.0% | 33.0% | 28.4 |
| Entity-Aligned BC Warm-Start | 0-sim | ~0.8 ms | 47.5% | 34.4% | 28.1 |
| **`splendor_ppo_2` (Pure Policy)** | 0-sim | **0.7 ms** | **82.0%** | **75.0%** | **27.0** |
| **`splendor_ppo_2` (ONNX + MCTS)** | **64-sim** | **44.0 ms** | **~90%** | **84.0%** | **26.3** |

### 4-Player (`models/splendor_ppo_4.onnx`, equal baseline = 25%)

| Bot (4P) | Search | Latency / Move | vs 3× `HeuristicBot` | vs 3× `Strong1Ply` | Avg Rounds |
|---|---|---:|---:|---:|---:|
| *Cross-mode:* `splendor_ppo_2` | 64-sim | 46.2 ms | — | 25.0% | 27.4 |
| **`splendor_ppo_4` (Pure Policy)** | 0-sim | **0.9 ms** | **83.0%–90.5%** | **72.0%–80.5%** | **25.4** |
| **`splendor_ppo_4` (ONNX + MCTS)** | **64-sim** | **45.2 ms** | — | **74.0%** | **25.8** |

---

## 3. Reproducing Training & Export

Prerequisites: Rust (2024 edition) and [`uv`](https://docs.astral.sh/uv/).

```bash
cd training/splendor
uv sync --python 3.13

# End-to-end 2P, 3P, or 4P training (PyO3 build -> BC -> PPO -> ONNX -> eval):
./scripts/train_all.sh 2    # -> models/splendor_ppo_2.onnx
./scripts/train_all.sh 4    # -> models/splendor_ppo_4.onnx
```

Run individual stages:

```bash
uv run maturin develop --uv --release --manifest-path ../../crates/engine-py/Cargo.toml
uv run python -m splendor_train.bc_pretrain --num-players 4 --games 7000 --epochs 14
uv run python -m splendor_train.ppo_selfplay --num-players 4 --updates 260
uv run python -m splendor_train.export_onnx --checkpoint checkpoints/p4/best_ppo.pt
uv run python -m splendor_train.evaluate --checkpoint checkpoints/p4/best_ppo.pt --games 200

# Benchmark deployed ONNX + MCTS directly in Rust:
cd ../..
TEST_ONNX_MODEL=models/splendor_ppo_4.onnx BENCH_PLAYERS=4 BENCH_GAMES=100 BENCH_OPP=strong TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server onnx_tests -- --nocapture
```

---

## 4. Referenced Open-Source Frameworks & Tools

Our implementation combines proven design patterns and engineering primitives from the following open-source projects:

- **[CleanRL](https://github.com/vwxyzjn/cleanrl)** — Single-file, transparent PPO implementation details (orthogonal initialization, GAE, minibatch advantage normalization, value clipping, KL early stopping, and invalid action masking).
- **[KataGo](https://github.com/lightvector/KataGo)** — Multi-task auxiliary prediction heads (score margin and game length) for dramatically higher value-learning sample efficiency.
- **[OpenSpiel](https://github.com/google-deepmind/open_spiel)** — Reference design for canonical board-game observation/action abstractions, IS-MCTS, and self-play evaluation ladders.
- **[PufferLib](https://github.com/PufferAI/PufferLib)** & **[Sample Factory](https://github.com/alex-petrenko/sample-factory)** — High-throughput native vectorized environment architecture decoupling fast simulation from batched neural updates.
- **[sb3-contrib (`MaskablePPO`)](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)** — Canonical reference for invalid action masking inside PPO actor-critic updates.
- **[PyO3](https://github.com/PyO3/pyo3)** & **[Maturin](https://github.com/PyO3/maturin)** — Zero-overhead Rust-to-Python extension bindings enabling direct reuse of `boardgame-engine` during training.
- **[tract (`tract-onnx`)](https://github.com/sonos/tract)** — Pure-Rust ONNX neural network inference engine enabling zero-C++-dependency, single-binary deployment inside `boardgame-server`.

---

## 5. Academic References

1. **PPO** — J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, *"Proximal Policy Optimization Algorithms,"* arXiv:1707.06347, 2017. *(Core Stage-2 policy optimization objective.)*
2. **GAE** — J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, *"High-Dimensional Continuous Control Using Generalized Advantage Estimation,"* ICLR 2016, arXiv:1506.02438. *(Variance-reduced advantage estimation on synchronized Hero trajectories.)*
3. **Invalid Action Masking** — S. Huang and S. Ontañón, *"A Closer Look at Invalid Action Masking in Policy Gradient Algorithms,"* FLAIRS 2022 / arXiv:2006.14171. *(Exact logit masking before softmax/log-prob and theoretical justification of zero-gradient masking.)*
4. **AlphaStar (Entity Architecture & PFSP)** — O. Vinyals et al., *"Grandmaster level in StarCraft II using multi-agent reinforcement learning,"* Nature 575, 350–354, 2019. *(Entity-aligned action heads and Prioritized Fictitious Self-Play historical opponent pool.)*
5. **Deep Sets** — M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Poczos, R. Salakhutdinov, and A. Smola, *"Deep Sets,"* NeurIPS 2017, arXiv:1703.06114. *(Permutation-invariant card/noble pooling and equivariant color-sum gem-taking heads.)*
6. **AlphaGo Zero / AlphaZero** — D. Silver et al., *"Mastering the game of Go without human knowledge,"* Nature 550, 354–359, 2017; and *"A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play,"* Science 362(6419), 1140–1144, 2018. *(Neural Policy+Value guided PUCT Monte Carlo Tree Search.)*
7. **KataGo Auxiliary Targets** — D. J. Wu, *"Accelerating Self-Play Learning in Go,"* arXiv:1902.10565, 2019. *(Auxiliary score-margin and game-length prediction heads for denser trunk supervision.)*
8. **Potential-Based Reward Shaping (PBRS)** — A. Y. Ng, D. Harada, and S. Russell, *"Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping,"* ICML 1999. *(Policy-preserving early shaping annealed to pure terminal payoff.)*
9. **DAgger (Off-Policy State Coverage)** — S. Ross, G. J. Gordon, and J. A. Bagnell, *"A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning,"* AISTATS 2011, arXiv:1011.0686. *(Motivation for injecting $\epsilon$-exploration transitions while keeping clean teacher labels in Stage-1 BC.)*
10. **Information Set MCTS (Determinization)** — P. I. Cowling, E. J. Powley, and D. Whitehouse, *"Information Set Monte Carlo Tree Search,"* IEEE Transactions on Computational Intelligence and AI in Games (TCIAIG), 4(2):120–143, 2012. *(Root determinization for hidden decks and opponents' blind-reserved cards at inference time.)*
11. **Gumbel AlphaZero** — I. Danihelka, A. Guez, J. Schrittwieser, and D. Silver, *"Policy improvement by planning with Gumbel,"* ICLR 2022. *(Low-simulation AlphaZero baseline compared in Section 2's compute trade-off analysis.)*
