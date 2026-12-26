# Splendor Dedicated AI Training Pipeline (`BC Warm-Start + Maskable PPO Self-Play + Online Determinized MCTS`)

This directory contains the offline reinforcement learning training pipeline for the dedicated **Splendor** neural bot deployed inside `boardgame-server` via pure-Rust ONNX inference (`tract-onnx`) and online **Determinized PUCT MCTS**.

On an **Apple M5 (10-core CPU, 16 GB unified memory)**, the full pipeline trains from scratch in **~13 minutes** and produces a **3.1 MB** ONNX model (`models/splendor_ppo.onnx`) that executes in **~0.8 ms/forward** (**~46 ms/move** with 64-simulation Determinized MCTS) and achieves **~90% win rate vs. the built-in `HeuristicBot`** and **~82% win rate vs. a 1-ply lookahead tactical heuristic (`Strong1Ply`)**.

---

## 1. End-to-End Architecture (Single Source of Truth)

Both offline training and online serving link the exact same Rust encoder (`crates/engine/src/splendor/ai.rs`), guaranteeing **zero train/serve feature drift**:

```text
+=============================================================================+
|             OFFLINE TRAINING (training/splendor/, Python + PyTorch)         |
|                                                                             |
|  crates/engine/src/splendor/ai.rs (Single Source of Truth)                  |
|    - 541-dim canonical viewer-isolated observation encoder                  |
|    - 72-dim fixed discrete action space & exact legal mask                  |
|    - Exact 5! = 120 color-permutation bijection (state & action equivariant)|
|    - Zero-JSON fast transition kernel & 1-ply tactical teacher              |
|            │                                                                |
|            ▼ PyO3 + Rayon GIL-free parallel VecEnv (crates/engine-py)       |
|  [Stage 1] BC Warm-Start (~516K transitions generated in 0.9s)              |
|            Supervised policy + value + KataGo aux heads (score margin/len)  |
|            │                                                                |
|            ▼                                                                |
|  [Stage 2] Maskable PPO + PFSP Self-Play (1.64M Hero decisions in 8.4 min)  |
|            - Entity-Aligned Color-Equivariant Actor-Critic (800K params)    |
|            - Synchronized Hero-turn macro-stepping (exact single-agent GAE) |
|            - Prioritized Fictitious Self-Play (PFSP) snapshot pool          |
|            - Annealed Potential-Based Reward Shaping (PBRS -> 0.0)          |
|            │                                                                |
|            ▼ torch.onnx.export (Opset 17, static batch=1)                   |
|  models/splendor_ppo.onnx (3.1 MB) + models/splendor_ppo.meta.json          |
+====================================│========================================+
                                     │ Zero C++ deps, drop-in auto-discovery
                                     ▼
+=============================================================================+
|              ONLINE SERVING (crates/server, Pure Rust + Tokio)              |
|                                                                             |
|  BotCatalog scans `--models-dir models` -> exposes `splendor_ppo` via       |
|  `bot list` / `bot add` / `auto` seamlessly alongside Heuristic & Ollama    |
|            │                                                                |
|            ▼ OnnxMctsBot::decide() offloaded onto ComputePool (Rayon)       |
|  tract-onnx runnable plan (~0.8 ms/eval) + Determinized PUCT MCTS           |
|    - Uniformly resamples hidden decks & opponents' blind reserved cards     |
|    - 4 determinized worlds x 16 sims = 64 sims (~46 ms/move)                |
|    - Per-seat value-vector backprop (exact for DiscardGems & 2-4 players)   |
+=============================================================================+
```

---

## 2. Why Route B (`BC + Maskable PPO + Online MCTS`) Instead of Gumbel AlphaZero?

For imperfect-information economic engine-building board games like *Splendor* running on consumer laptop hardware (e.g. fanless Apple Silicon):

| Criterion | Pure / Gumbel AlphaZero | Route B: BC + Maskable PPO + Online MCTS (Chosen) |
|---|---|---|
| **Training Inference Multiplier** | 16–32× forward passes + tree copies **per env step** | **1×** forward pass per env step (batch=128) |
| **Sample Throughput on Apple M5** | ~150–400 steps/s | **~3,500 Hero steps/s** (555K steps/s BC data gen) |
| **Cold-Start Stability** | Prone to random-play value collapse without large compute | **Eliminated** by 5-min BC warm-start (starts at 47.5% vs Heuristic) |
| **Stochasticity & Hidden Info** | Requires chance nodes / open-loop tree modifications during training | PPO directly learns expectation over stochastic card draws; **Determinized MCTS** handles tactical lookahead & hidden info cleanly at inference time |
| **Time to Strong Play (M5 Air)** | Hours | **~13 minutes** |

---

## 3. Algorithm Walkthrough

### 3.1 Canonical Observation (`OBS_DIM = 541`) & Action Space (`ACTION_DIM = 72`)

Defined once in [crates/engine/src/splendor/ai.rs](../../crates/engine/src/splendor/ai.rs):

- **Canonical Perspective**: The acting player is always placed in Seat 0; opponents follow in clockwise turn order (supporting 2–4 players with zero-padded empty opponent slots).
- **Strict Hidden-Information Isolation**: Opponents' blind-reserved cards expose only `present=1, visible=0, tier/3`; their cost, bonus, and points remain zeroed so training matches live server visibility 100%.
- **Explicit Affordability & Shortfall Signals**: Every board card and self-reserved card includes exact per-color gem shortfall after permanent bonuses and a binary `can_afford` bit, avoiding wasted MLP capacity on arithmetic subtraction.
- **Complete 72-Action Discrete Space**:
  - `0..12`: `buy_board` (3 tiers × 4 slots)
  - `12..15`: `buy_reserved` (3 slots)
  - `15..27`: `reserve` face-up board card (3 × 4)
  - `27..30`: `reserve` blind from deck (3 tiers)
  - `30..35`: `take_gems` 2 identical (5 colors)
  - `35..45`: `take_gems` 3 distinct ($\binom{5}{3} = 10$ triples)
  - `45..55`: `take_gems` 2 distinct ($\binom{5}{2} = 10$ pairs, legal only when 2 piles remain)
  - `55..60`: `take_gems` 1 gem (5 colors, legal only when 1 pile remains)
  - `60`: `pass` (legal only if no other main action exists)
  - `61..66` / `66`: `discard_gems` 1 color / 1 gold (`DiscardGems` sub-phase)
  - `67..72`: `choose_noble` (up to 5 nobles, `ChooseNoble` sub-phase)
- **Strict Invalid Action Masking**: Before every softmax/sampling step, illegal logits are masked to `-1e9` (Huang & Ontañón, 2022), ensuring 0% illegal move generation and zero wasted gradient on invalid moves.

### 3.2 Exact $5! = 120$ Color-Permutation Symmetry Augmentation

Because Splendor's five gem colors (`W, U, G, R, B`) are completely symmetric under the rules, every episode in `SplendorVecEnv` and every BC transition samples a random bijection $\pi \in S_5$:
- State tensors are encoded directly under $\pi$ via `encode_observation_with_perm`;
- Actions and legal masks are bijectively remapped via `permute_action_id` (card/noble slot indices stay invariant while `take_gems` triples/pairs and `discard` colors permute closed-form).
- Verified by exact unit tests asserting `encode_with_perm(S, pi) == encode(physically_permute(S, pi))`.

### 3.3 Entity-Aligned Color-Equivariant Actor-Critic (`splendor_train/model.py`)

A critical finding from our ablation study (see Section 4) is that a flat MLP struggles in Splendor (~49% win ceiling) because it must learn 27 independent card evaluators and 35 independent gem-combination classifiers from flattened slot coordinates.

Our upgraded **Entity-Aligned Color-Equivariant Actor-Critic** (799,601 parameters) slices the 541-dim tensor into structured entities inspired by **AlphaStar** (Vinyals et al., 2019) and **Deep Sets** (Zaheer et al., 2017):
1. **Shared `CardEncoder`** processes all 15 cards (12 board + 3 self-reserved) with shared weights;
2. **Shared `NobleEncoder`** processes all 5 noble slots;
3. **Global Strategic Trunk** aggregates mean+max entity pools with bank/player summaries through 2 Pre-LayerNorm Residual Blocks (`H ∈ R^256`);
4. **Per-Color Equivariant Encoder** builds 5 color embeddings `color_emb[c]` from exact per-color bank supply, player holdings, urgency-weighted board/reserved shortfalls, and noble requirements;
5. **Action-Aligned Policy Heads**:
   - `buy_board[0..12]`, `buy_reserved[12..15]`, `reserve_board[15..27]`, and `choose_noble[67..72]` score each slot by applying a **shared** head to `[entity_emb[i], H]`;
   - `take_3_diff` and `take_2_diff` score each combination by summing the corresponding per-color embeddings via static incidence matrices (`triple_mat @ color_emb`, `pair_mat @ color_emb`), making gem selection structurally permutation-equivariant!
6. **Multi-Task Value & Auxiliary Heads** (inspired by KataGo): predicts terminal value $v \in [-1, 1]$ alongside auxiliary targets `[final_score_margin_norm, remaining_turns_norm]` during pretraining (dropped at ONNX export for zero serving overhead).

### 3.4 Stage 1: DAgger-Style Behavior Cloning Warm-Start (`bc_pretrain.py`)

- Generates **8,000 full games (~516K transitions)** in **0.93 seconds** across Rust Rayon worker threads using a 1-ply lookahead teacher (`strong_heuristic_action_id`).
- Executes $\epsilon = 0.08$ random exploration moves to visit off-policy recovery states while recording **clean teacher labels** (DAgger-style coverage; Ross et al., 2011).
- Trains with `CrossEntropy + 0.5 * ValueMSE + 0.25 * AuxMSE - 0.01 * Entropy` (the mild entropy term prevents overconfident logits before PPO starts).

### 3.5 Stage 2: Synchronized Maskable PPO + PFSP + Annealed PBRS (`ppo_selfplay.py`)

- **Synchronized Hero-Turn Macro-Stepping**: In multi-agent turn-based self-play, naive rollout buffers corrupt GAE when opponent transitions interleave with Hero transitions. Our `SplendorVecEnv::step_indices` advances all external opponent turns in batched `torch.no_grad()` loops until every environment returns to a Hero decision point, folding any opponent-turn terminal outcomes back into the originating Hero step. Every rollout transition $(s_t, a_t, r_t, s_{t+1})$ strictly connects consecutive decisions of the **same player**, guaranteeing exact GAE ($\gamma=0.99, \lambda=0.95$).
- **Mixed PFSP Opponent Pool**: 45% frozen historical neural checkpoints (45% latest frontier + 55% prioritized by $(1 - \text{win\_rate})^2 + 0.05$, inspired by AlphaStar PFSP), 40% 1-ply `StrongHeuristic`, and 15% 0-ply `HeuristicBot` to prevent catastrophic forgetting and strategy cycles.
- **Annealed Potential-Based Reward Shaping (PBRS)**: Adds potential difference $\alpha \cdot (\Phi(s') - \Phi(s))$ (Ng et al., 1999) decaying linearly from $\alpha = 0.12$ to $0.0$ over the first 70% of updates, so the final 30% optimizes pure win probability (plus a tiny decisive-win speed tie-breaker).
- **CleanRL Stabilization**: Orthogonal initialization, advantage normalization, clipped surrogate & value losses ($\epsilon = 0.2$), linear LR & entropy decay, gradient clipping (`0.5`), and KL early stopping (`target_kl = 0.035`).

### 3.6 Stage 3: Online Determinized PUCT MCTS (`crates/engine/src/splendor/ai.rs` & `crates/server/src/bot.rs`)

At serving time, `OnnxMctsBot` offloads tree search onto `ComputePool` (Rayon):
- **Root Determinization (IS-MCTS)**: Samples `K = 4` independent determinized worlds (`determinize_for_player`) that uniformly reshuffle unseen deck cards and opponents' blind-reserved cards while keeping all public facts fixed.
- **Per-Seat Value-Vector Backpropagation**: Because Splendor allows same-player multi-step turns (`TakeGems -> DiscardGems`, `Buy -> ChooseNoble`) and 2–4 players, leaf evaluations propagate a full per-seat value vector rather than naively negating values at every ply.
- **Visit-Count Aggregation**: Sums root edge visit counts across all determinized trees (default **64 total simulations** = 4 × 16, **~46 ms/move** on Apple M5) and converts the winning action ID directly to engine JSON.

---

## 4. Benchmarks & Ablation Study (Apple M5, 10-Core CPU, 16 GB)

All win rates are evaluated with fair seat alternation (`color_augment = False`) across 2-player official 15-point Splendor:

| Model / Bot | Search | Latency / Move | vs `Random` | vs `HeuristicBot` (0-ply) | vs `Strong1Ply` (1-ply) | Avg Rounds (vs Heuristic) |
|---|---|---:|---:|---:|---:|---:|
| `Random` | None | < 0.01 ms | 50.0% | 1.0% | — | 29.4 |
| `HeuristicBot` (built-in `id=0`) | 0-ply | < 0.05 ms | 99.0% | 47.7% | 33.0% | 28.8 |
| `Strong1Ply` (BC teacher) | 1-ply | ~0.2 ms | — | 66.7% | ~50.0% | 28.2 |
| *Ablation:* Flat Residual MLP (2.0M PPO steps) | 0-sim | ~0.5 ms | — | 49.0% | 33.0% | 28.4 |
| **Entity-Aligned BC Warm-Start (Stage 1, 5 min)** | 0-sim | ~0.8 ms | — | **47.5%** | **34.4%** | 28.1 |
| **Entity-Aligned Maskable PPO (Stage 2, 8.4 min, 400 games)** | 0-sim | **0.8 ms** | **99.8%** | **82.0%** | **75.0%** | **26.5** |
| **Deployed Rust `OnnxMctsBot` (`tract-onnx`, 0-sim, 100 games)** | 0-sim | **0.7 ms** | — | **82.0%** | — | 27.0 |
| **Deployed Rust `OnnxMctsBot` (`tract-onnx`, 64-sim MCTS, 200 games)** | **64-sim** | **46.3 ms** | — | **86%–94% (~90%)** | **81.5%** | **26.3–27.0** |

**Key Takeaways**:
1. **Architecture matters most**: Switching from a flat MLP to an **Entity-Aligned Color-Equivariant** network jumped Stage-1 BC from 22.5% to 47.5% and Stage-2 PPO from 49.0% to **82.0% vs Heuristic / 75.0% vs 1-ply teacher**.
2. **Zero train/serve drift**: Rust `tract-onnx` (0-sim) reproduces PyTorch's exact **82.0%** win rate in 0.3 seconds for 100 games.
3. **Online MCTS gives a clear tactical boost**: Adding 64-simulation Determinized PUCT MCTS lifts win rates another **+6.5% to +8%** (**~90% vs HeuristicBot, ~81.5% vs Strong1Ply**) at just **~46 ms per move**.

---

## 5. Quick Start: Reproducing Training & Deployment

### Prerequisites
- Rust toolchain (`cargo` / `rustc`, 2024 edition)
- [`uv`](https://docs.astral.sh/uv/) (manages Python 3.13 + PyTorch automatically)

### One-Command Full Pipeline

```bash
cd <path/to/splendor-rust>/training/splendor
uv sync --python 3.13
./scripts/train_all.sh
```

### Step-by-Step Commands

```bash
cd <path/to/splendor-rust>/training/splendor

# 1. Sync Python 3.13 training environment
uv sync --python 3.13

# 2. Build & install the Rust PyO3 vectorized engine (release mode)
uv run maturin develop --uv --release --manifest-path ../../crates/engine-py/Cargo.toml

# 3. Stage 1: Behavior Cloning warm-start (~5 min on Apple M5)
uv run python -m splendor_train.bc_pretrain \
  --games 8000 --teacher strong --epsilon 0.08 --epochs 12 \
  --device cpu --output checkpoints/bc_warmstart.pt

# 4. Stage 2: Maskable PPO + PFSP Self-Play (~8.5 min on Apple M5)
uv run python -m splendor_train.ppo_selfplay \
  --bc-checkpoint checkpoints/bc_warmstart.pt \
  --output-dir checkpoints --updates 200 --num-envs 128 --rollout-steps 64 \
  --device cpu

# 5. Export ONNX model + server metadata to repo models/ directory
uv run python -m splendor_train.export_onnx \
  --checkpoint checkpoints/best_ppo.pt \
  --output ../../models/splendor_ppo.onnx

# 6. Evaluate pure policy (Python) and deployed ONNX+MCTS (Rust)
uv run python -m splendor_train.evaluate --checkpoint checkpoints/best_ppo.pt --games 400 --device cpu

cd ../..
BENCH_GAMES=100 BENCH_OPP=heuristic TEST_MCTS_SIMS=64 \
  cargo test --release -p boardgame-server test_onnx_mcts_bot_loads_and_plays_legal_moves -- --nocapture
```

### Playing Against Your Trained Bot

Once `models/splendor_ppo.onnx` is present, start `boardgame-server` normally:

```bash
cargo run --release -p boardgame-server -- --host 127.0.0.1 --port 26104 --models-dir models --mcts-sims 64
```

Then in any Rust CLI, Rust `iced` GUI, or Python CLI/TUI client:

```text
[Lobby | alice] > bot list               # Shows 0: heuristic, 1: splendor_ppo, plus any Ollama LLMs
[Lobby | alice] > cd 0
[Room #0 | alice (WAITING)] > bot add 1  # Add splendor_ppo (or `bot add splendor_ppo`)
[Room #0 | alice (WAITING)] > ready
```

---

## 6. Referenced Open-Source Frameworks & Tools

Our implementation combines proven design patterns and engineering primitives from the following open-source projects:

- **[CleanRL](https://github.com/vwxyzjn/cleanrl)** — Single-file, transparent PPO implementation details (orthogonal initialization, GAE, minibatch advantage normalization, value clipping, KL early stopping, and invalid action masking).
- **[KataGo](https://github.com/lightvector/KataGo)** — Multi-task auxiliary prediction heads (score margin and game length) for dramatically higher value-learning sample efficiency.
- **[OpenSpiel](https://github.com/google-deepmind/open_spiel)** — Reference design for canonical board-game observation/action abstractions, IS-MCTS, and self-play evaluation ladders.
- **[PufferLib](https://github.com/PufferAI/PufferLib)** & **[Sample Factory](https://github.com/alex-petrenko/sample-factory)** — High-throughput native vectorized environment architecture decoupling fast simulation from batched neural updates.
- **[sb3-contrib (`MaskablePPO`)](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)** — Canonical reference for invalid action masking inside PPO actor-critic updates.
- **[PyO3](https://github.com/PyO3/pyo3)** & **[Maturin](https://github.com/PyO3/maturin)** — Zero-overhead Rust-to-Python extension bindings enabling direct reuse of `boardgame-engine` during training.
- **[tract (`tract-onnx`)](https://github.com/sonos/tract)** — Pure-Rust ONNX neural network inference engine enabling zero-C++-dependency, single-binary deployment inside `boardgame-server`.

---

## 7. Academic References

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
