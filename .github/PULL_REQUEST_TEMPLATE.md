## Summary
Briefly describe what this PR changes and why.

## Changes
- [ ] Engine (`crates/engine`)
- [ ] Protocol (`crates/protocol` / `client-py/protocol`)
- [ ] Server / Bots (`crates/server`)
- [ ] Rust CLI (`crates/client-rs`)
- [ ] Python CLI / Textual TUI / MCP (`client-py`)
- [ ] Documentation / CI

## Verification
- [ ] `cargo clippy --workspace --all-targets`
- [ ] `cargo test --workspace`
- [ ] `cargo build -p boardgame-server && cd client-py && uv run pytest -v`
- [ ] Verified no personal paths or secrets were committed
