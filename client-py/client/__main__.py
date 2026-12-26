"""CLI module entrypoint (`uv run python -m client` / `uv run boardgame-client`)."""

import argparse
import asyncio
import sys

from colorama import just_fix_windows_console

from protocol import DEFAULT_PORT
from .cli import BoardGameCLI


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Online Board Game Client (CLI / Textual TUI)")
    p.add_argument("--host", default="127.0.0.1", help="Server IP/hostname (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Server port (default: {DEFAULT_PORT})")
    p.add_argument("--name", default=None, help="Player username (1-15 chars, no spaces)")
    p.add_argument("--mode", choices=("cli", "tui"), default="cli", help="UI mode: cli or tui")
    p.add_argument("--tui", action="store_true", help="Shortcut for '--mode tui'")
    return p.parse_args()


def main() -> int:
    just_fix_windows_console()
    args = parse_args()
    mode = "tui" if args.tui else args.mode

    name = args.name
    if not name:
        try:
            name = input("Enter your username (1-15 chars): ").strip()
        except EOFError:
            return 1
    name = "_".join(name.split())
    if not name:
        print("Username cannot be empty.")
        return 1

    if mode == "tui":
        from .tui import run_tui

        return run_tui(host=args.host, port=args.port, username=name)

    try:
        return asyncio.run(BoardGameCLI(host=args.host, port=args.port, username=name).run())
    except KeyboardInterrupt:
        print("\nBye!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
