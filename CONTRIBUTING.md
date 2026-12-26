# Contributing

## Prerequisites
- **Rust** (stable, Edition 2024)
- **Python & `uv`** (for `client-py` tests and `training/splendor`)

## Local Verification

```bash
cargo clippy --workspace --all-targets
cargo test --workspace
cargo build -p boardgame-server && cd client-py && uv sync && uv run pytest -v
```

## Guidelines
- Keep `crates/engine` pure, synchronous, and IO-free; keep `crates/server` 100% game-agnostic.
- Follow [ADDING_A_GAME.md](ADDING_A_GAME.md) when adding a new game.
- Never commit local paths, credentials, build outputs, or `.log` files.
