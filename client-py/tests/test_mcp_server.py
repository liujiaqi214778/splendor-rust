"""End-to-end test: MCP Server tools driving a Splendor match against Rust boardgame-server."""

import asyncio
import os
import socket
import subprocess
import unittest

from client.mcp_server import (
    connect_and_login,
    join_or_create_room,
    leave_and_disconnect,
    send_chat,
    submit_move,
    wait_for_turn,
)
from client.net import NetworkClient

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUST_SERVER_BIN = os.path.join(ROOT_DIR, "target", "debug", "boardgame-server")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class MCPServerEndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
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
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(50):
            try:
                _, w = await asyncio.open_connection("127.0.0.1", self.port)
                w.close()
                await w.wait_closed()
                break
            except OSError:
                await asyncio.sleep(0.05)
        self.human = NetworkClient()

    async def asyncTearDown(self) -> None:
        await leave_and_disconnect()
        await self.human.close()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    async def test_mcp_tools_play_turn_against_human_on_rust_server(self) -> None:
        # 1. Human joins Room #0, sits at Seat #1, and readies
        await self.human.connect("127.0.0.1", self.port)
        await self.human.login("human")
        await self.human.request("room.join", {"room_id": 0})
        await self.human.request("room.seat", {"seat": 1})
        await self.human.request("room.ready")

        # 2. Desktop AI (via MCP tools) connects, joins Room #0, readies -> match starts!
        login_out = await connect_and_login(name="MCP_Bot", host="127.0.0.1", port=self.port)
        self.assertIn("Connected", login_out)

        join_out = await join_or_create_room(room_id=0, game="Splendor", ready=True)
        self.assertIn("SPLENDOR", join_out)

        # If human has first turn, human passes so MCP_Bot gets YOUR TURN
        if "Waiting for human's turn" in join_out:
            await self.human.request("game.action", {"action": {"type": "pass"}})

        turn_out = await wait_for_turn(timeout_sec=5)
        self.assertIn("YOUR TURN (MAIN)", turn_out)

        # 3. AI submits a valid Splendor move and sends room chat
        move_out = await submit_move("take r u g")
        self.assertIn("MCP_Bot took gems", move_out)
        self.assertIn("Waiting for human's turn", move_out)

        chat_out = await send_chat("Good luck!")
        self.assertIn("Good luck!", chat_out)

        # 4. AI cleanly leaves
        bye = await leave_and_disconnect()
        self.assertIn("disconnected", bye.lower())


if __name__ == "__main__":
    unittest.main()
