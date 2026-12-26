"""MCP Server exposing Splendor / Board Game client actions to any desktop AI client.

Run via stdio (configured in Antigravity / Claude Desktop / Cursor):
    uv run --directory <path/to/splendor-rust>/client-py boardgame-mcp
"""

import asyncio
import re
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from client.net import NetworkClient, ServerError
from client.renderers import (
    CommandParseError,
    RENDERER_REGISTRY,
    render_lobby_overview,
    render_room_detail,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


class _MCPGameBridge:
    """Maintains one persistent NetworkClient session inside the MCP server process."""

    def __init__(self) -> None:
        self.net: Optional[NetworkClient] = None
        self.username: Optional[str] = None
        self.current_room_id: Optional[int] = None
        self.active_game: Optional[str] = None
        self.latest_view: Optional[Dict[str, Any]] = None
        self.pending_logs: List[str] = []
        self.match_ended_summary: Optional[str] = None
        self._state_changed = asyncio.Event()

    async def _on_event(self, event: str, data: Dict[str, Any]) -> None:
        if event == "room.updated":
            if data.get("notice"):
                self.pending_logs.append(f"[Room] {data['notice']}")
        elif event == "game.started":
            self.active_game = str(data.get("game", "Splendor"))
            self.match_ended_summary = None
            self.pending_logs.append(f"[Game Started] {self.active_game}")
        elif event == "game.state":
            view = data.get("view")
            if isinstance(view, dict):
                self.latest_view = view
                if not self.active_game:
                    self.active_game = str(data.get("game") or view.get("game") or "Splendor")
            for ev in data.get("events") or []:
                if isinstance(ev, dict) and ev.get("message"):
                    self.pending_logs.append(f"* {ev['message']}")
        elif event == "game.ended":
            summary = str((data.get("result") or {}).get("summary", "Match ended."))
            self.match_ended_summary = summary
            self.pending_logs.append(f"[Match Ended] {summary}")
        elif event == "chat.message":
            scope = data.get("scope", "chat")
            sender = data.get("from", "?")
            msg = data.get("message", "")
            self.pending_logs.append(f"[{scope}] {sender}: {msg}")
        elif event == "connection.lost":
            self.pending_logs.append(f"[Disconnected] {data.get('reason', 'Connection closed')}")
        self._state_changed.set()

    def _drain_logs(self) -> List[str]:
        logs = list(self.pending_logs)
        self.pending_logs.clear()
        return logs

    def _require_net(self) -> NetworkClient:
        if self.net is None or not self.net.is_connected:
            raise RuntimeError("Not connected. Call connect_and_login(...) first.")
        return self.net

    def _format_board(self) -> str:
        if not self.latest_view or not self.username:
            return "(No active game board yet)"
        game_name = self.active_game or str(self.latest_view.get("game", "Splendor"))
        renderer = RENDERER_REGISTRY.get(game_name)
        return _strip_ansi(renderer.render_board(self.latest_view, self.username))

    def _turn_hint(self) -> str:
        if not self.latest_view:
            return "Waiting for match to start."
        if self.latest_view.get("is_over"):
            return self.match_ended_summary or "Match is over."
        curr = self.latest_view.get("current_player")
        phase = self.latest_view.get("phase", "MAIN")
        if curr != self.username:
            return f"Waiting for {curr}'s turn."
        if phase == "DISCARD_GEMS":
            ex = self.latest_view.get("excess_gems", 1)
            return f"YOUR TURN (DISCARD_GEMS): discard {ex} token(s), e.g. submit_move('discard r')"
        if phase == "CHOOSE_NOBLE":
            choices = self.latest_view.get("eligible_nobles", [])
            return f"YOUR TURN (CHOOSE_NOBLE): choose from {choices}, e.g. submit_move('noble {choices[0] if choices else 1}')"
        return (
            "YOUR TURN (MAIN): valid commands include "
            "'take <c1> <c2> <c3>', 'take <c> <c>' (bank>=4), "
            "'buy <tier 1-3> <slot 1-4>', 'reserve <tier 1-3> [slot 1-4]', "
            "'redeem <1-3>', 'pass'. Colors: w, u, g, r, b (y=gold)."
        )

    async def connect_and_login(self, name: str, host: str, port: int) -> str:
        if self.net is not None:
            await self.net.close()
        self.net = NetworkClient(on_event=self._on_event)
        self.username = None
        self.current_room_id = None
        self.active_game = None
        self.latest_view = None
        self.match_ended_summary = None
        self.pending_logs.clear()

        await self.net.connect(host, port)
        login_data = await self.net.login(name)
        self.username = str(login_data["name"])
        overview = _strip_ansi(render_lobby_overview(login_data["lobby"], self.username))
        return f"Connected to {host}:{port} as '{self.username}'.\n\n{overview}"

    async def list_lobby(self) -> str:
        net = self._require_net()
        assert self.username is not None
        snap = await net.request("lobby.state")
        return _strip_ansi(render_lobby_overview(snap, self.username))

    async def join_or_create_room(
        self,
        room_id: Optional[int],
        game: str,
        ready: bool,
        seat: Optional[int] = None,
    ) -> str:
        net = self._require_net()
        seat_param: Any = seat if seat is not None else ("auto" if ready else None)
        if room_id is None:
            payload: Dict[str, Any] = {"game": game}
            if seat_param is not None:
                payload["seat"] = seat_param
            res = await net.request("room.create", payload)
        else:
            payload = {"room_id": room_id}
            if seat_param is not None:
                payload["seat"] = seat_param
            res = await net.request("room.join", payload)
        room = res["room"]
        self.current_room_id = int(room["room_id"])
        self.latest_view = None
        self.match_ended_summary = None

        if ready:
            ready_res = await net.request("room.ready")
            room = ready_res["room"]

        # Brief yield so immediate game.started / game.state push events are captured
        await asyncio.sleep(0.05)
        parts = [_strip_ansi(render_room_detail(room))]
        logs = self._drain_logs()
        if logs:
            parts.append("Events:\n" + "\n".join(logs))
        if self.latest_view is not None:
            parts.append(self._format_board())
            parts.append(self._turn_hint())
        return "\n\n".join(parts)

    async def wait_for_turn(self, timeout_sec: int) -> str:
        self._require_net()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1, timeout_sec)

        while True:
            if self.match_ended_summary is not None:
                break
            if self.latest_view is not None:
                if self.latest_view.get("is_over"):
                    break
                if self.latest_view.get("current_player") == self.username:
                    break
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            self._state_changed.clear()
            try:
                await asyncio.wait_for(self._state_changed.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                break

        parts: List[str] = []
        logs = self._drain_logs()
        if logs:
            parts.append("Recent Events:\n" + "\n".join(logs))
        parts.append(self._format_board())
        parts.append(self._turn_hint())
        return "\n\n".join(parts)

    async def submit_move(self, command: str) -> str:
        net = self._require_net()
        if not self.active_game:
            return "Error: Not in an active game."
        tokens = command.strip().split()
        renderer = RENDERER_REGISTRY.get(self.active_game)
        try:
            action = renderer.parse_command(tokens, self.latest_view)
        except CommandParseError as exc:
            return f"Syntax Error: {exc}"

        try:
            res = await net.request("game.action", {"action": action})
        except ServerError as exc:
            return f"Illegal Move Rejected: {exc.message}\n{self._turn_hint()}"

        await asyncio.sleep(0.05)
        parts: List[str] = []
        logs = self._drain_logs()
        if logs:
            parts.append("Events:\n" + "\n".join(logs))
        elif res.get("events"):
            parts.append(
                "Events:\n"
                + "\n".join(f"* {e.get('message', '')}" for e in res["events"])
            )
        parts.append(self._format_board())
        parts.append(self._turn_hint())
        return "\n\n".join(parts)

    async def send_chat(self, message: str, to: Optional[str]) -> str:
        net = self._require_net()
        payload: Dict[str, Any] = {"message": message}
        if to:
            payload["to"] = to
        await net.request("chat.send", payload)
        return f"Sent chat{f' to {to}' if to else ''}: {message}"

    async def leave_and_disconnect(self) -> str:
        if self.net is None:
            return "Already disconnected."
        try:
            if self.current_room_id is not None and self.net.is_connected:
                await self.net.request("room.leave")
        except Exception:
            pass
        await self.net.close()
        self.net = None
        self.current_room_id = None
        self.active_game = None
        self.latest_view = None
        return "Left room and disconnected cleanly."


bridge = _MCPGameBridge()
mcp = MCPServer("splendor-boardgame")


@mcp.tool()
async def connect_and_login(
    name: str = "AI_Bot",
    host: str = "127.0.0.1",
    port: int = 26104,
) -> str:
    """Connect to the online board game server and log in as a player."""
    return await bridge.connect_and_login(name=name, host=host, port=port)


@mcp.tool()
async def list_lobby() -> str:
    """List online players and available game rooms in the lobby."""
    return await bridge.list_lobby()


@mcp.tool()
async def join_or_create_room(
    room_id: Optional[int] = 0,
    game: str = "Splendor",
    ready: bool = True,
    seat: Optional[int] = None,
) -> str:
    """Join a room by ID (or create one if room_id is null), optionally pick a seat (1-4) and mark ready."""
    return await bridge.join_or_create_room(room_id=room_id, game=game, ready=ready, seat=seat)


@mcp.tool()
async def wait_for_turn(timeout_sec: int = 60) -> str:
    """Wait until it is your turn (or match ends) and return the latest board & events."""
    return await bridge.wait_for_turn(timeout_sec=timeout_sec)


@mcp.tool()
async def submit_move(command: str) -> str:
    """Submit a game move command (e.g. 'take r u g', 'buy 1 2', 'reserve 2 1', 'redeem 1', 'discard r', 'noble 1', 'pass')."""
    return await bridge.submit_move(command=command)


@mcp.tool()
async def send_chat(message: str, to: Optional[str] = None) -> str:
    """Send a chat message to the current room/lobby, or whisper to a specific player."""
    return await bridge.send_chat(message=message, to=to)


@mcp.tool()
async def leave_and_disconnect() -> str:
    """Leave the current room/match and disconnect from the server."""
    return await bridge.leave_and_disconnect()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
