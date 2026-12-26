# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions CI workflow (Rust `clippy` + `cargo test`, Python `uv` + `pytest` cross-language E2E).
- Automated multi-platform Release workflow (`v*` tags -> Linux/macOS/Windows standalone binaries).
- Community documentation: `CONTRIBUTING.md`, `CHANGELOG.md`, `ADDING_A_GAME.md`, Issue & PR templates, and MIT `LICENSE`.
- English-first README structure across all directories with `README.zh-CN.md` at repository root.

## [0.1.0] - 2026-12-26

### Added
- **Rust Async Server (`crates/server`)**: Tokio multi-threaded TCP server with per-room fine-grained locking, non-blocking client write queues, turn timeout timers, and interactive Admin Console (`report [-h|p|b|r|a]`, `ollama <args>`, `lock`, `unlock`, `kick`).
- **Pure Game Engine (`crates/engine`)**: Complete official 2–4 player **Splendor** rules with embedded card data, sub-phases (`DISCARD_GEMS`, `CHOOSE_NOBLE`), hidden-info view cropping, `legal_actions`, and `ComputePool` (Rayon) CPU offload API.
- **Game-Agnostic Server-Hosted Bots**:
  - `BotCatalog` auto-discovering local Ollama models via `/api/tags` + built-in `0: heuristic`.
  - `OllamaBot` with native JSON Schema constraints, `num_predict` cap, rolling 1-sentence `plan` micro-context, 1-shot retry, and automatic `HeuristicBot` fallback.
  - Two-phase lock-free bot turn dispatch and automatic empty-room bot cleanup.
- **Dual Interoperable Clients (Protocol v2.0)**:
  - Standalone Rust CLI client (`crates/client-rs`) with universal `<cmd> -h` help.
  - Standalone Python thin client (`client-py/`) with CLI, interactive **Textual TUI** (`--tui`), and **MCP Server** (`boardgame-mcp`).
