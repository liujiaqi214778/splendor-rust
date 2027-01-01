# Contributing

## Prerequisites
- **Rust** (stable, Edition 2024)
- **Python & `uv`** (optional, for RL training under `training/` and `crates/engine-py`)

## Local Verification

```bash
cargo clippy --workspace --all-targets
cargo check -p boardgame-client --features gui
cargo test --workspace
```

## Guidelines
- Keep `crates/engine` pure, synchronous, and IO-free; keep `crates/server` 100% game-agnostic.
- Follow [docs/ADDING_A_GAME.md](docs/ADDING_A_GAME.md) when adding a new game.
- Never commit local paths, credentials, build outputs, or `.log` files.
