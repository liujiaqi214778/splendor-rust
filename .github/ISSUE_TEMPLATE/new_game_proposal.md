---
name: New Game / Feature Proposal
about: Propose a new board game engine or framework feature
title: "[Feature]: "
labels: enhancement
assignees: ""
---

## Summary
Describe the new board game or framework feature you'd like to propose.

## Game / Feature Details
- **Player count** (if a new game): e.g. 2–4 players
- **Hidden information**: Does the game require viewer-specific state cropping (`get_view`)?
- **Bot compatibility**: Can moves be enumerated via `GameMatch::legal_actions`? Does it need custom `bot_prompt_summary` / `heuristic_pick` or `ComputePool` offloading?
- **Client UI**: CLI commands and/or Textual TUI interactions envisioned.

## Additional Context
Add links to rules, mockups, or related discussions.
