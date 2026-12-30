#!/usr/bin/env python3
"""Download & verify pre-trained ONNX models listed in `models/<game>/*.meta.json`.

Zero external dependencies (Python 3 standard library only).

Layout:
  models/<game>/<model_stem>.meta.json   (tracked in Git; includes download_url, sha256, size_bytes)
  models/<game>/<model_stem>.onnx        (gitignored; downloaded alongside its .meta.json)

Examples:
  python3 models/download.py                       # Download all missing/corrupted models
  python3 models/download.py --list                # List available models & local status
  python3 models/download.py --verify              # Verify SHA-256 checksums of local models
  python3 models/download.py splendor              # Download all models under models/splendor/
  python3 models/download.py splendor_az_p2_8m_3h  # Download specific model(s)
  HF_ENDPOINT=https://hf-mirror.com python3 models/download.py  # Use HF mirror
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent
HF_ORIGIN = "https://huggingface.co"


def resolve_url(url: str) -> str:
    mirror = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if mirror and url.startswith(HF_ORIGIN):
        return mirror + url[len(HF_ORIGIN) :]
    return url


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, data: dict) -> tuple[bool, str]:
    """Verify local file against `size_bytes` and `sha256` from meta.json (if present)."""
    if not path.is_file():
        return False, "missing"
    expected_size = data.get("size_bytes")
    actual_size = path.stat().st_size
    if isinstance(expected_size, int) and expected_size > 0 and actual_size != expected_size:
        return False, f"size mismatch (got {actual_size}, expected {expected_size})"
    expected_sha = str(data.get("sha256") or "").strip().lower()
    if expected_sha:
        actual_sha = compute_sha256(path)
        if actual_sha != expected_sha:
            return False, f"sha256 mismatch (got {actual_sha[:12]}..., expected {expected_sha[:12]}...)"
    return True, "ok"


def load_entries() -> list[tuple[str, str, Path, dict]]:
    """Return `(game_dir, stem, onnx_path, meta_dict)` sorted by `(game_dir, stem)`."""
    entries: list[tuple[str, str, Path, dict]] = []
    for meta_path in sorted(MODELS_DIR.glob("*/*.meta.json")):
        game_dir = meta_path.parent.name
        if game_dir.startswith("."):
            continue
        stem = meta_path.name[: -len(".meta.json")]
        onnx_path = meta_path.with_name(f"{stem}.onnx")
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        entries.append((game_dir, stem, onnx_path, data))
    entries.sort(key=lambda item: (item[0], item[1]))
    return entries


def download_file(url: str, dest: Path, expected_sha: str = "", expected_size: int | None = None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "splendor-rust-downloader/2.0"})
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            done = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total > 0:
                    pct = done * 100.0 / total
                    print(
                        f"\r  -> {dest.relative_to(MODELS_DIR)}: {done / 1e6:5.1f} / {total / 1e6:5.1f} MB ({pct:5.1f}%)",
                        end="",
                        flush=True,
                    )
            print()
        if isinstance(expected_size, int) and expected_size > 0 and done != expected_size:
            raise ValueError(f"Size mismatch for {dest.name}: got {done} bytes, expected {expected_size}")
        if expected_sha:
            actual_sha = h.hexdigest()
            if actual_sha != expected_sha.lower():
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: got {actual_sha}, expected {expected_sha.lower()}"
                )
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    p = argparse.ArgumentParser(
        description="Download & verify pre-trained ONNX models from models/<game>/*.meta.json"
    )
    p.add_argument(
        "models",
        nargs="*",
        help="Game folder names or model names/prefixes to download (default: all)",
    )
    p.add_argument("--list", action="store_true", help="List available models & local status")
    p.add_argument("--verify", action="store_true", help="Verify SHA-256 checksums of downloaded models")
    p.add_argument("--force", action="store_true", help="Re-download even if local .onnx passes verification")
    args = p.parse_args()

    entries = load_entries()
    if not entries:
        print(f"No metadata files found under {MODELS_DIR}/*/*.meta.json", file=sys.stderr)
        return 1

    selected = entries
    if args.models:
        queries = [q.lower().removesuffix(".onnx").removesuffix(".meta.json") for q in args.models]
        selected = [
            item
            for item in entries
            if any(
                q == item[0].lower()
                or q == item[1].lower()
                or q == f"{item[0]}/{item[1]}".lower()
                or q in item[1].lower()
                for q in queries
            )
        ]
        if not selected:
            avail = ", ".join(f"{g}/{s}" for g, s, _, _ in entries)
            print(f"No models matched {args.models}. Available: {avail}", file=sys.stderr)
            return 1

    if args.list:
        print(f"{'PATH':<34} {'GAME':<12} {'STATUS':<10} {'SHA256':<10} DESCRIPTION")
        print("-" * 100)
        for game_dir, stem, onnx_path, data in selected:
            rel = f"{game_dir}/{stem}"
            status = f"{onnx_path.stat().st_size / 1e6:.1f}MB" if onnx_path.is_file() else "missing"
            game = data.get("game", game_dir)
            sha = str(data.get("sha256") or "-")[:8]
            desc = data.get("description", "")
            print(f"{rel:<34} {game:<12} {status:<10} {sha:<10} {desc}")
        return 0

    if args.verify:
        failures = 0
        for game_dir, stem, onnx_path, data in selected:
            ok, msg = verify_file(onnx_path, data)
            tag = "[ok]  " if ok else "[FAIL]"
            print(f"{tag} {game_dir}/{stem}.onnx: {msg}")
            if not ok:
                failures += 1
        return 1 if failures else 0

    for game_dir, stem, dest, data in selected:
        url = str(data.get("download_url") or "").strip()
        expected_sha = str(data.get("sha256") or "").strip().lower()
        expected_size = data.get("size_bytes")
        rel = f"{game_dir}/{dest.name}"
        if not url:
            print(f"[skip] {rel}: no 'download_url' in meta.json")
            continue
        if dest.is_file() and not args.force:
            ok, reason = verify_file(dest, data)
            if ok:
                sha_note = f", sha256={expected_sha[:8]}..." if expected_sha else ""
                print(f"[ok]   {rel} verified ({dest.stat().st_size / 1e6:.1f} MB{sha_note})")
                continue
            print(f"[warn] {rel} failed verification ({reason}); re-downloading...")
        actual_url = resolve_url(url)
        print(f"[get]  {rel} <- {actual_url}")
        download_file(actual_url, dest, expected_sha=expected_sha, expected_size=expected_size)
        if expected_sha:
            print(f"       verified sha256={expected_sha[:16]}...")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
