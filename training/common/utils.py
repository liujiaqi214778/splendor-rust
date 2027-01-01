"""Shared training utilities for all game RL pipelines (`training/splendor`, `training/holdem`, ...).

Centralizes:
- Rust PyO3 extension (`boardgame_engine_py`) maturin release build helper
- Cross-platform device/autocast selection (CUDA BF16 / Apple Silicon MPS FP16 / CPU)
- Hardware profile auto-detection, parameter size formatting, checkpoint run-dir resolution, and env parsers
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch

COMMON_DIR = Path(__file__).resolve().parent
TRAINING_ROOT = COMMON_DIR.parent
REPO_ROOT = TRAINING_ROOT.parent
ENGINE_PY_MANIFEST = REPO_ROOT / "crates" / "engine-py" / "Cargo.toml"


def file_sha256(path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def atomic_write_via_temp(path: str | Path) -> Iterator[Path]:
    """Yield a same-directory temp path and atomically replace `path` on clean exit.

    Guarantees `path` is never left half-written or corrupted on crash, OOM, or Ctrl-C.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=f".{out.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, out)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text via same-directory temp file + fsync + os.replace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(out.parent),
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out)
        return out
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def atomic_torch_save(payload: Any, path: str | Path) -> Path:
    """Atomically persist a PyTorch payload via same-directory temp file + fsync + os.replace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(out.parent),
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out)
        return out
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def compute_step_cosine_lr(
    grad_steps: int,
    total_grad_steps: int,
    peak_lr: float,
    min_lr: float,
    *,
    warmup_frac: float = 0.02,
    resume_iter: int | None = None,
    resume_warmup_iters: int = 5,
    resume_lr_cap: float | None = None,
) -> float:
    """Deterministic step-based cosine LR schedule with optional post-resume ramp.

    - Progress depends strictly on cumulative gradient steps, avoiding LR jumps caused
      by wall-clock pauses, eval overhead, hardware speed changes, or changing `--hours`.
    - When resuming, caps LR at `resume_lr_cap` (`last_lr`) so LR never jumps upward,
      and ramps `0.25 -> 1.0` over the first `resume_warmup_iters` resumed iterations.
    """
    denom = max(int(total_grad_steps), 1)
    p = min(max(grad_steps / denom, 0.0), 1.0)
    if warmup_frac > 0.0 and p < warmup_frac:
        lr = peak_lr * max(0.1, p / warmup_frac)
    else:
        cos_p = (p - warmup_frac) / max(1.0 - warmup_frac, 1e-6)
        lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * cos_p))
        if resume_lr_cap is not None:
            lr = min(lr, max(resume_lr_cap, min_lr))

    if resume_iter is not None and resume_warmup_iters > 0 and 0 < resume_iter <= resume_warmup_iters:
        scale = 0.25 + 0.75 * (resume_iter / resume_warmup_iters)
        lr = max(min_lr * 0.5, lr * scale)

    return lr


def build_rust_engine(train_dir: Path) -> None:
    """Build and install `crates/engine-py` (`boardgame_engine_py`) in release mode via maturin."""
    env = os.environ.copy()
    home = Path.home()
    extra_bins = [str(p) for p in (home / ".cargo" / "bin", home / ".local" / "bin") if p.is_dir()]
    if extra_bins:
        cur = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(extra_bins + ([cur] if cur else []))

    py_dir = Path(sys.executable).resolve().parent
    maturin_cmd: list[str] | None = None
    for name in ("maturin", "maturin.exe"):
        candidate = py_dir / name
        if candidate.is_file():
            maturin_cmd = [str(candidate)]
            break
    if maturin_cmd is None:
        found = shutil.which("maturin", path=env.get("PATH"))
        maturin_cmd = [found] if found else ["uv", "run", "maturin"]

    cmd = maturin_cmd + ["develop", "--uv", "--release", "--manifest-path", str(ENGINE_PY_MANIFEST)]
    subprocess.run(cmd, cwd=str(train_dir), env=env, check=True)


def infer_autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return contextlib.nullcontext()


def train_autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    # Keep MPS backward in FP32 for exact numerical stability; inference stays FP16
    return contextlib.nullcontext()


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_hardware_profile(
    preferred: str = "auto",
    valid_profiles: Iterable[str] | None = None,
) -> str:
    if preferred != "auto":
        if valid_profiles is not None and preferred not in valid_profiles:
            opts = ", ".join(valid_profiles)
            raise ValueError(f"Unknown profile '{preferred}' (expected: auto, {opts})")
        return preferred
    return "3m" if torch.cuda.is_available() else "1m"


def format_param_size(num_params: int) -> str:
    """Format parameter count as integer + unit (e.g., 964k, 3m, 8b)."""
    if num_params >= 1_000_000_000:
        return f"{round(num_params / 1_000_000_000)}b"
    if num_params >= 1_000_000:
        return f"{round(num_params / 1_000_000)}m"
    if num_params >= 1_000:
        return f"{round(num_params / 1_000)}k"
    return str(num_params)


def resolve_run_dir(
    checkpoints_root: str | Path,
    prefix: str,
    resume: str | int | None = None,
    *,
    require_existing_on_latest: bool = False,
) -> tuple[Path, int, bool]:
    """Resolve `checkpoints/{prefix}{id}` directory.

    - `resume=None`: creates next sequential run id (`max_existing + 1`, starting at 1).
    - `resume="latest"` / `"true"`: picks highest existing id.
    - `resume=<int>`: picks `{prefix}{id}`.
    Returns `(run_dir, run_id, is_resuming)`.
    """
    root = Path(checkpoints_root)
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    existing_ids: list[int] = []
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir():
                m = pat.match(child.name)
                if m:
                    existing_ids.append(int(m.group(1)))
    existing_ids.sort()

    if resume is None:
        next_id = (existing_ids[-1] + 1) if existing_ids else 1
        return root / f"{prefix}{next_id}", next_id, False

    if str(resume).lower() in ("latest", "true"):
        if not existing_ids:
            if require_existing_on_latest:
                raise FileNotFoundError(f"No checkpoints found matching {root / f'{prefix}<id>'}")
            return root / f"{prefix}1", 1, False
        latest_id = existing_ids[-1]
        return root / f"{prefix}{latest_id}", latest_id, True

    try:
        target_id = int(resume)
    except ValueError as exc:
        raise ValueError(f"--resume expects an integer run id or 'latest' (got '{resume}')") from exc
    if target_id < 1:
        raise ValueError(f"--resume run id must be >= 1 (got {target_id})")
    return root / f"{prefix}{target_id}", target_id, True


def env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else None


def env_resume() -> str | None:
    raw = os.environ.get("RESUME", "").strip()
    if not raw or raw == "0":
        return None
    return "latest" if raw.lower() in ("latest", "true") else raw
