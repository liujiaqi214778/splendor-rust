"""Cross-language end-to-end test: Python CLI & NetworkClient <-> Rust boardgame-server."""

import asyncio
import io
import os
import socket
import subprocess
import unittest
from unittest.mock import patch

from client.cli import BoardGameCLI
from client.net import NetworkClient, ServerError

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

    async def test_python_cli_and_net_client_against_rust_server(self) -> None:
        bob = await self._connect_py_client("bob")

        # Duplicate login rejected by Rust server
        dup = NetworkClient()
        await dup.connect("127.0.0.1", self.port)
        self.clients.append(dup)
        with self.assertRaises(ServerError):
            await dup.login("bob")

        # Connect Alice via pure CLI
        alice = BoardGameCLI("127.0.0.1", self.port, "alice")
        await alice.net.connect("127.0.0.1", self.port)
        self.clients.append(alice.net)
        await alice.net.login("alice")

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            await alice._dispatch_line("cd 0")
            self.assertIsNone(alice.seat)
            await alice._dispatch_line("cd 1")
            self.assertEqual(alice.seat, 1)
            await alice._dispatch_line("set target_score 12")
            self.assertEqual((alice.current_room or {}).get("config", {}).get("target_score"), 12)

            await bob.request("room.join", {"room_id": 0})
            await bob.request("room.seat", {"seat": 2})
            await bob.request("room.ready")
            await alice._dispatch_line("ready")

            bob_state = await self._wait_event(bob, "game.state")
            self.assertEqual(bob_state["view"]["winning_score"], 12)

            # Mid-game spectator joins and cannot act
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

            # Sync Alice's CLI into active_game mode & take 3 gems (W, U, G)
            alice.active_game = "Splendor"
            await alice._dispatch_line("t w u g")
            after_take = await self._wait_event(bob, "game.state")
            alice_view = next(p for p in after_take["view"]["players"] if p["name"] == "alice")
            self.assertEqual(alice_view["gems"][:3], [1, 1, 1])

            # Bob passes back; Alice blind-reserves Tier 1 -> Bob & spectator see hidden=True
            await bob.request("game.action", {"action": {"type": "pass"}})
            await self._wait_event(bob, "game.state")
            await alice._dispatch_line("u 1")
            after_res = await self._wait_event(bob, "game.state")
            alice_res_for_bob = next(
                p for p in after_res["view"]["players"] if p["name"] == "alice"
            )["reserved"][0]
            self.assertTrue(alice_res_for_bob["hidden"])

            while True:
                w_ev = await self._wait_event(watcher, "game.state")
                w_alice = next(p for p in w_ev["view"]["players"] if p["name"] == "alice")
                if w_alice["reserved"]:
                    self.assertTrue(w_alice["reserved"][0]["hidden"])
                    break
            await watcher.request("room.leave")

            # Alice leaves -> Bob receives forfeit game.ended
            await alice._dispatch_line("leave")
            ended = await self._wait_event(bob, "game.ended")
            self.assertEqual(ended["result"]["reason"], "forfeit")

    async def test_python_cli_bot_list_add_rm_and_minus_h_help(self) -> None:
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
