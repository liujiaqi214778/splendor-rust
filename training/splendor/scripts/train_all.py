#!/usr/bin/env python3
"""Cross-platform (macOS / Linux / Windows) end-to-end Splendor Gumbel AlphaZero runner.

Usage (from `training/splendor/`):
  uv run python scripts/train_all.py 2                    # Auto profile (CUDA -> 3m, MPS -> 1m)
  uv run python scripts/train_all.py 4                    # 4P specialist -> models/splendor_az_p4_<params>.onnx
  uv run python scripts/train_all.py 2 1m                 # ~0.96M Transformer (Apple M5 16GB, default 2h)
  uv run python scripts/train_all.py 2 3m                 # ~3M Transformer (GPU ~4GB VRAM, default 24h)
  uv run python scripts/train_all.py 2 8m                 # ~8M Transformer (16GB GPU e.g. 5070 Ti, default 24h)
  uv run python scripts/train_all.py 2 8m --resume        # Resume latest run id (checkpoints/az_p2_<latest>)
  uv run python scripts/train_all.py 2 8m --resume 2      # Resume specific run id (checkpoints/az_p2_2)

Environment overrides:
  NUM_PLAYERS, PROFILE, HOURS, MAX_ITERS, NUM_ENVS, NUM_SIMS, RESUME (latest or <id>)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = SCRIPT_DIR.parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from splendor_train.model import (  # noqa: E402
    SplendorTransformer,
    default_onnx_filename,
    detect_hardware_profile,
    resolve_run_dir,
)


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else None


def _env_resume() -> str | None:
    raw = os.environ.get("RESUME", "").strip()
    if not raw or raw == "0":
        return None
    if raw.lower() in ("latest", "true"):
        return "latest"
    return raw


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    home = Path.home()
    extra_bins = [str(p) for p in (home / ".cargo" / "bin", home / ".local" / "bin") if p.is_dir()]
    if extra_bins:
        cur = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(extra_bins + ([cur] if cur else []))
    return env


def _find_maturin(env: dict[str, str]) -> list[str]:
    py_dir = Path(sys.executable).resolve().parent
    for name in ("maturin", "maturin.exe"):
        candidate = py_dir / name
        if candidate.is_file():
            return [str(candidate)]
    found = shutil.which("maturin", path=env.get("PATH"))
    if found:
        return [found]
    return ["uv", "run", "maturin"]


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    default_players = int(os.environ.get("NUM_PLAYERS", "2"))
    default_profile = os.environ.get("PROFILE", "auto")

    p = argparse.ArgumentParser(
        description="End-to-end Splendor Gumbel AlphaZero training + ONNX export + 4-layer benchmark"
    )
    p.add_argument(
        "num_players",
        nargs="?",
        type=int,
        default=default_players,
        choices=[2, 3, 4],
        help="Player count specialist (2, 3, or 4; default: 2)",
    )
    p.add_argument(
        "profile",
        nargs="?",
        type=str,
        default=default_profile,
        choices=["auto", "1m", "3m", "8m"],
        help="Model scale preset (auto, 1m, 3m, 8m; default: auto)",
    )
    p.add_argument("--hours", type=float, default=_env_float("HOURS"), help="Wall-clock budget in hours")
    p.add_argument("--max-iters", type=int, default=_env_int("MAX_ITERS"), help="Stop after N iterations")
    p.add_argument("--num-envs", type=int, default=_env_int("NUM_ENVS"), help="Override parallel self-play envs")
    p.add_argument("--num-sims", type=int, default=_env_int("NUM_SIMS"), help="Override Gumbel MCTS sims/move")
    p.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=_env_resume(),
        help="Resume latest run id (no value) or specific run id (e.g. --resume 2 -> checkpoints/az_p<N>_2)",
    )
    p.add_argument("--deals", type=int, default=50, help="Duplicate deals for final 4-layer benchmark")
    p.add_argument("--skip-build", action="store_true", help="Skip Rust PyO3 maturin build step")
    args = p.parse_args()

    repo_root = TRAIN_DIR.parent.parent
    ckpt_dir, run_id, is_resuming = resolve_run_dir(
        TRAIN_DIR / "checkpoints", args.num_players, args.resume
    )
    best_ckpt = ckpt_dir / "best.pt"
    manifest = repo_root / "crates" / "engine-py" / "Cargo.toml"

    resolved_profile = detect_hardware_profile(args.profile)
    preview_params = SplendorTransformer.from_preset(resolved_profile).count_parameters()
    out_onnx = repo_root / "models" / default_onnx_filename(args.num_players, preview_params)

    env = _build_env()
    py = sys.executable

    budget_tag = f" (hours={args.hours})" if args.hours is not None else ""
    if args.max_iters is not None:
        budget_tag = f" (max_iters={args.max_iters})"
    resume_tag = f" [resume id={run_id}]" if is_resuming else f" [new run id={run_id}]"

    print(f"=== Splendor {args.num_players}P Gumbel AlphaZero (From Scratch) ===")
    print(f"    Profile     : {resolved_profile}{budget_tag}{resume_tag}")
    print(f"    Checkpoints : {ckpt_dir}")
    print(f"    ONNX Output : {out_onnx}")
    print()

    if not args.skip_build:
        print("=== [1/4] Building Rust PyO3 Batched Gumbel MCTS Engine (release) ===")
        maturin_cmd = _find_maturin(env) + [
            "develop",
            "--uv",
            "--release",
            "--manifest-path",
            str(manifest),
        ]
        _run(maturin_cmd, cwd=TRAIN_DIR, env=env)

    print(f"=== [2/4] Training Entity Transformer via Gumbel AlphaZero ({args.num_players}P) ===")
    train_cmd = [
        py,
        "-m",
        "splendor_train.az_train",
        "--num-players",
        str(args.num_players),
        "--profile",
        args.profile,
        "--output-dir",
        str(ckpt_dir),
    ]
    if args.hours is not None:
        train_cmd += ["--hours", str(args.hours)]
    if args.max_iters is not None:
        train_cmd += ["--max-iters", str(args.max_iters)]
    if args.num_envs is not None:
        train_cmd += ["--num-envs", str(args.num_envs)]
    if args.num_sims is not None:
        train_cmd += ["--num-sims", str(args.num_sims)]
    if is_resuming:
        train_cmd += ["--resume", str(run_id)]
    _run(train_cmd, cwd=TRAIN_DIR, env=env)

    print("=== [3/4] Exporting Final ONNX Model ===")
    _run(
        [
            py,
            "-m",
            "splendor_train.export_onnx",
            "--checkpoint",
            str(best_ckpt),
        ],
        cwd=TRAIN_DIR,
        env=env,
    )

    print(f"=== [4/4] Running 4-Layer Benchmark ({args.num_players}P) ===")
    _run(
        [
            py,
            "-m",
            "splendor_train.evaluate",
            "--checkpoint",
            str(best_ckpt),
            "--num-players",
            str(args.num_players),
            "--deals",
            str(args.deals),
        ],
        cwd=TRAIN_DIR,
        env=env,
    )


if __name__ == "__main__":
    main()
