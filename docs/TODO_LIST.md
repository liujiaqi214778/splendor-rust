# TODO List

## 1. Stateless GPU Dynamic-Batching Inference Service (`--infer-url`)

> **Why deferred**: In realistic human-vs-bot matches, humans spend ~95% of wall time thinking. Under that duty cycle, the existing in-process pure-Rust `tract-onnx` + partitioned `Tokio / Rayon` (`ComputePool`) architecture already handles hundreds to thousands of concurrent tables with zero external service overhead. Implement this when scaling to bot-heavy / high-delegation / massive concurrent workloads.

![Stateless GPU Dynamic-Batching Inference Architecture](assets/remote_inference_flow.svg)

See diagram source: [remote_inference_flow.svg](assets/remote_inference_flow.svg)

### Design Summary

1. **Async MCTS Foundation (Ready)**:
   - `crates/engine/gumbel_mcts.rs` already exposes zero-`tokio` `run_determinized_gumbel_mcts_async` and `run_lockstep_world_expansion_async` (pure `std::future::Future`, keeping `crates/engine-py` free of any async runtime dependency).
2. **Gateway Mode Thread Partition (`--infer-url`)**:
   - When `--infer-url` (or `$BOARDGAME_INFER_URL`) is enabled, `boardgame-server` skips local `tract-onnx` loading and allocates all logical cores to Tokio workers (no local Rayon inference pool needed; MCTS tree steps take ~10–20 µs per `.await` slice directly inside Tokio tasks).
   - When `--infer-url` is omitted, retain the default local CPU path (`Tokio IO + Rayon ComputePool` + `tract-onnx`).
3. **Two-Level Dynamic Batching & Binary Wire Protocol**:
   - **Game server (`RemoteInferClient` + `RemoteOnnxBot`)**: Coalesces concurrent rooms' flat `obs` vectors (`[B, obs_dim]`, raw un-tokenized floats) over a small micro-batch window (`≤ 2ms` / `64 rows`) into binary FP16 HTTP/1.1 keep-alive `POST /v1/infer/<model>` requests; falls back immediately to `HeuristicBot` on timeout / outage / HTTP `503`.
   - **Stateless inference service**: Pure neural-network process (no game rules, no MCTS, no room state) with per-model `DynamicBatcher` (`≤ 2ms` / `256 rows`, bounded queue → `503` backpressure) feeding a dynamic-batch GPU ONNX backend (in-graph tokenization + Transformer/MLP forward) and returning binary FP16 `[B, action_dim + value_dim]`.
4. **Built-in Meta Sync & Admin Forwarding**:
   - Because built-in `models/<game>/*.meta.json` manifests are embedded directly into `boardgame-server`, the game server pushes built-in model metadata to the inference service on startup/reconnect and forwards admin `model pull / add / rm / status` commands to the inference service (which handles cache verification, HF downloads, GPU loading, and optional LRU eviction).
