#!/usr/bin/env python3
"""Download pre-trained ONNX models listed in `models/meta/*.meta.json` into `models/`.

Zero external dependencies (Python 3 standard library only).

Examples:
  python3 models/download.py                       # Download all missing models
  python3 models/download.py --list                # List available models & status
  python3 models/download.py splendor_az_p2_8m_3h  # Download specific model(s)
  HF_ENDPOINT=https://hf-mirror.com python3 models/download.py  # Use HF mirror
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent
META_DIR = MODELS_DIR / "meta"
HF_ORIGIN = "https://huggingface.co"


def resolve_url(url: str) -> str:
    mirror = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if mirror and url.startswith(HF_ORIGIN):
        return mirror + url[len(HF_ORIGIN) :]
    return url


def load_entries() -> list[tuple[str, dict]]:
    entries: list[tuple[str, dict]] = []
    if not META_DIR.is_dir():
        return entries
    for meta_path in sorted(META_DIR.glob("*.meta.json")):
        stem = meta_path.name[: -len(".meta.json")]
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        entries.append((stem, data))
    return entries


def download_file(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "splendor-rust-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            done = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = done * 100.0 / total
                    print(f"\r  -> {dest.name}: {done / 1e6:5.1f} / {total / 1e6:5.1f} MB ({pct:5.1f}%)", end="", flush=True)
            print()
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    p = argparse.ArgumentParser(description="Download pre-trained ONNX models from models/meta/*.meta.json")
    p.add_argument("models", nargs="*", help="Model names or prefixes to download (default: all)")
    p.add_argument("--list", action="store_true", help="List available models without downloading")
    p.add_argument("--force", action="store_true", help="Re-download even if local .onnx already exists")
    args = p.parse_args()

    entries = load_entries()
    if not entries:
        print(f"No metadata files found in {META_DIR}", file=sys.stderr)
        return 1

    if args.list:
        print(f"{'MODEL':<24} {'GAME':<12} {'STATUS':<10} DESCRIPTION")
        print("-" * 88)
        for stem, data in entries:
            onnx_path = MODELS_DIR / f"{stem}.onnx"
            status = f"{onnx_path.stat().st_size / 1e6:.1f}MB" if onnx_path.is_file() else "missing"
            game = data.get("game", "?")
            desc = data.get("description", "")
            print(f"{stem:<24} {game:<12} {status:<10} {desc}")
        return 0

    selected = entries
    if args.models:
        queries = [q.lower().removesuffix(".onnx") for q in args.models]
        selected = [
            (stem, data)
            for stem, data in entries
            if any(stem.lower() == q or q in stem.lower() for q in queries)
        ]
        if not selected:
            avail = ", ".join(s for s, _ in entries)
            print(f"No models matched {args.models}. Available: {avail}", file=sys.stderr)
            return 1

    for stem, data in selected:
        url = data.get("download_url", "").strip()
        dest = MODELS_DIR / f"{stem}.onnx"
        if not url:
            print(f"[skip] {stem}: no 'download_url' in meta.json")
            continue
        if dest.is_file() and not args.force:
            print(f"[ok]   {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        actual_url = resolve_url(url)
        print(f"[get]  {dest.name} <- {actual_url}")
        download_file(actual_url, dest)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
