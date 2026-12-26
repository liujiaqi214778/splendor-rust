# Contributing to `splendor-rust`

Thank you for your interest in contributing! Whether you want to fix a bug, improve bot strategy, polish the Textual TUI, or implement a brand-new board game, pull requests are welcome.

## Development Setup

### Prerequisites
- **Rust** (stable toolchain, Edition 2024): install via [rustup](https://rustup.rs/)
- **Python 3.14+ & `uv`** (for `client-py` CLI/TUI/MCP & cross-language E2E tests): install via [uv](https://docs.astral.sh/uv/)
- **Ollama** (optional, for testing local LLM bots): see [LLM/Ollama/README.md](LLM/Ollama/README.md)

### Running All Checks Locally

```bash
# 1. Rust lint & unit/integration tests
cargo clippy --workspace --all-targets
cargo test --workspace

# 2. Cross-language E2E tests (Python CLI / Textual TUI / MCP <-> Rust Server)
cargo build -p boardgame-server
cd client-py && uv sync && uv run pytest -v
```

## Adding a New Board Game

Please follow **[ADDING_A_GAME.md](ADDING_A_GAME.md)** for the full checklist:
1. Implement `GameMatch` + `GameFactory` in `crates/engine/src/<your_game>/` (keeping rules pure and transport-agnostic).
2. Implement `legal_actions` (and optionally override `bot_rules_prompt`, `bot_prompt_summary`, and `heuristic_pick`).
3. Offload any compute-heavy logic (>2ms) via `ComputePool::spawn_cpu`.
4. Register your factory in `crates/engine/src/registry.rs`.
5. Add unit tests verifying `legal_actions` executability, hidden-information redaction, and timeout/forfeit handling.

## Pull Request Guidelines
- Keep PRs focused and well-scoped; use clear commit messages (e.g. `feat:`, `fix:`, `docs:`, `refactor:`).
- Ensure every new CLI command supports `<cmd> -h` / `--help`.
- Never commit personal local paths, API keys, build artifacts, or `.log` files.
- Verify all Rust and Python tests pass before opening a PR.
