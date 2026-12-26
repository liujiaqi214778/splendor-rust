"""Cross-language end-to-end test: Python CLI & Textual TUI clients <-> Rust boardgame-server."""

import asyncio
import os
import socket
import subprocess
import sys
import unittest

from textual.widgets import Button, ContentSwitcher, Input

from client.net import NetworkClient, ServerError
from client.tui import BoardGameTUIApp

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUST_SERVER_BIN = os.path.join(ROOT_DIR, "target", "debug", "boardgame-server")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class RustServerPythonClientE2ETests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        if not os.path.exists(RUST_SERVER_BIN):
            self.fail(
                f"Rust server binary not found at {RUST_SERVER_BIN}. Run `cargo build` first."
            )
        self.port = _pick_free_port()
        self.proc = subprocess.Popen(
            [
                RUST_SERVER_BIN,
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--rooms",
                "2",
                "--cpu-threads",
                "2",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Wait until Rust TCP listener accepts connections
        for _ in range(50):
            try:
                r, w = await asyncio.open_connection("127.0.0.1", self.port)
                w.close()
                await w.wait_closed()
                break
            except OSError:
                await asyncio.sleep(0.05)
        else:
            self.fail("Rust boardgame-server failed to start in time")
        self.clients = []

    async def asyncTearDown(self) -> None:
        for c in self.clients:
            await c.close()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    async def _connect_py_client(self, name: str) -> NetworkClient:
        c = NetworkClient()
        await c.connect("127.0.0.1", self.port)
        await c.login(name)
        self.clients.append(c)
        return c

    @staticmethod
    async def _wait_event(client: NetworkClient, name: str, timeout: float = 8.0):
        async def _consume():
            while True:
                item = await client.event_queue.get()
                if item["event"] == name:
                    return item["data"]

        return await asyncio.wait_for(_consume(), timeout=timeout)

    @staticmethod
    async def _wait_until(pilot, predicate, timeout: float = 8.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                if predicate():
                    return
            except Exception:
                pass
            if loop.time() >= deadline:
                raise TimeoutError("Timed out waiting for Textual UI condition")
            await pilot.pause(0.05)

    async def test_python_textual_tui_and_net_client_against_rust_server(self) -> None:
        bob = await self._connect_py_client("bob")

        # Duplicate login rejected by Rust server
        dup = NetworkClient()
        await dup.connect("127.0.0.1", self.port)
        self.clients.append(dup)
        with self.assertRaises(ServerError):
            await dup.login("bob")

        # Launch Python Textual TUI for Alice connected directly to Rust server!
        app = BoardGameTUIApp("127.0.0.1", self.port, "alice")
        async with app.run_test(size=(140, 48)) as pilot:
            switcher = app.query_one("#stage-switcher", ContentSwitcher)
            await self._wait_until(
                pilot,
                lambda: switcher.current == "pane-lobby" and bool(app._room_ids_in_table),
            )

            # Alice enters Room #0 (spectator area first), sits at Seat #1, configures target_score=12
            app.query_one("#btn-join-selected", Button).press()
            await self._wait_until(pilot, lambda: switcher.current == "pane-room")
            self.assertIsNone(app.seat)

            app.query_one("#btn-seat-1", Button).press()
            await self._wait_until(pilot, lambda: app.seat == 1)

            app.query_one("#inp-target-score", Input).value = "12"
            app.query_one("#btn-apply-config", Button).press()
            await self._wait_until(
                pilot,
                lambda: (app.current_room or {}).get("config", {}).get("target_score") == 12,
            )

            # Bob joins Room #0, takes Seat #2 & readies; Alice clicks Ready -> Rust server starts Splendor!
            await bob.request("room.join", {"room_id": 0})
            await bob.request("room.seat", {"seat": 2})
            await bob.request("room.ready")
            app.query_one("#btn-ready", Button).press()
            await self._wait_until(
                pilot,
                lambda: switcher.current == "pane-game" and app.game_widget is not None,
            )

            bob_state = await self._wait_event(bob, "game.state")
            self.assertEqual(bob_state["view"]["winning_score"], 12)

            # A 3rd client enters Room #0 mid-game as a live spectator!
            watcher = await self._connect_py_client("watcher")
            watch_res = await watcher.request("room.join", {"room_id": 0})
            self.assertEqual(watch_res["room"]["status"], "PLAYING")
            watcher_init = await self._wait_event(watcher, "game.state")
            self.assertEqual(watcher_init["view"]["winning_score"], 12)
            with self.assertRaises(ServerError):
                await watcher.request("game.action", {"action": {"type": "pass"}})

            if bob_state["view"]["current_player"] == "bob":
                await bob.request("game.action", {"action": {"type": "pass"}})
                bob_state = await self._wait_event(bob, "game.state")
            self.assertEqual(bob_state["view"]["current_player"], "alice")

            # Wait until Alice's TUI has processed game.state showing it's Alice's turn
            await self._wait_until(
                pilot,
                lambda: (
                    app.game_widget is not None
                    and app.game_widget._latest_view.get("current_player") == "alice"
                ),
            )

            # Alice takes 3 gems (W, U, G) via Textual buttons -> Rust server validates & broadcasts
            app.query_one("#btn-gem-0", Button).press()
            app.query_one("#btn-gem-1", Button).press()
            app.query_one("#btn-gem-2", Button).press()
            await self._wait_until(
                pilot,
                lambda: app.game_widget is not None and len(app.game_widget._staged_gems) == 3,
            )
            app.query_one("#btn-take-confirm", Button).press()

            after_take = await self._wait_event(bob, "game.state")
            alice_view = next(
                p for p in after_take["view"]["players"] if p["name"] == "alice"
            )
            self.assertEqual(alice_view["gems"][:3], [1, 1, 1])

            # Bob passes back; Alice blind-reserves Tier 1 -> Bob sees hidden=True
            await bob.request("game.action", {"action": {"type": "pass"}})
            after_bob_pass = await self._wait_event(bob, "game.state")
            expected_round = after_bob_pass["view"]["round"]
            await self._wait_until(
                pilot,
                lambda: (
                    app.game_widget is not None
                    and app.game_widget._latest_view.get("current_player") == "alice"
                    and app.game_widget._latest_view.get("round") == expected_round
                ),
            )

            app.query_one("#btn-blind-1", Button).press()
            after_res = await self._wait_event(bob, "game.state")
            alice_res_for_bob = next(
                p for p in after_res["view"]["players"] if p["name"] == "alice"
            )["reserved"][0]
            self.assertTrue(alice_res_for_bob["hidden"])

            # Spectator also receives blind-reserved card with hidden=True and leaves without forfeiting match
            while True:
                w_ev = await self._wait_event(watcher, "game.state")
                w_alice = next(
                    p for p in w_ev["view"]["players"] if p["name"] == "alice"
                )
                if w_alice["reserved"]:
                    self.assertTrue(w_alice["reserved"][0]["hidden"])
                    break
            await watcher.request("room.leave")

            # Alice leaves via TUI button -> Bob receives forfeit game.ended from Rust server
            app.query_one("#btn-leave-game", Button).press()
            ended = await self._wait_event(bob, "game.ended")
            self.assertEqual(ended["result"]["reason"], "forfeit")

    async def test_python_cli_bot_list_add_rm_and_minus_h_help(self) -> None:
        import io
        from unittest.mock import patch
        from client.cli import BoardGameCLI

        cli = BoardGameCLI("127.0.0.1", self.port, "carol")
        await cli.net.connect("127.0.0.1", self.port)
        self.clients.append(cli.net)
        await cli.net.login("carol")

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            await cli._dispatch_line("bot -h")
            await cli._dispatch_line("take -h")
            await cli._dispatch_line("bot list")
            await cli._dispatch_line("cd 1")
            self.assertIsNone(cli.seat)
            await cli._dispatch_line("cd 2")
            self.assertEqual(cli.seat, 2)
            await cli._dispatch_line("cd 99")
            self.assertIsNone(cli.seat)
            await cli._dispatch_line("bot add 0")
            await cli._dispatch_line("bot rm")
            await cli._dispatch_line("cd ..")
            self.assertIsNone(cli.current_room)

        out = buf.getvalue()
        self.assertIn("bot list", out)
        self.assertIn("Take 3 distinct gems", out)
        self.assertIn("heuristic", out)
        self.assertNotIn("Ollama", out)
        self.assertIn("Seated at Seat #2", out)
        self.assertIn("Moved to the spectator area", out)
        self.assertIn("Added bot Bot_heuristic", out)
        self.assertIn("Removed bot Bot_heuristic", out)


if __name__ == "__main__":
    unittest.main()
