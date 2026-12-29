"""Base game renderer interface, ANSI width utilities, and lobby/room ASCII tables."""

from abc import ABC, abstractmethod
import re
from typing import Any, Dict, List, Optional, Type

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class CommandParseError(Exception):
    """Raised when user CLI input cannot be parsed into a game action."""


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    return len(strip_ansi(text))


def pad_right(text: str, width: int) -> str:
    return text + (" " * max(0, width - visible_len(text)))


def box_line(content: str, width: int = 88) -> str:
    return "| " + pad_right(content, width - 4) + " |"


def box_divider(width: int = 88, char: str = "-") -> str:
    return "+" + (char * (width - 2)) + "+"


class GameRenderer(ABC):
    """Client-side view formatter and CLI command translator for one game."""

    game_name: str = "BaseGame"

    @abstractmethod
    def render_board(self, view: Dict[str, Any], viewer_name: str) -> str:
        """Format a server-provided view dictionary as an ANSI terminal string."""

    @abstractmethod
    def parse_command(self, tokens: List[str], view: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Translate user CLI tokens into a structured game.action dict."""

    @abstractmethod
    def help_text(self) -> str:
        """Return concise command instructions for this game."""


class RendererRegistry:
    def __init__(self) -> None:
        self._renderers: Dict[str, GameRenderer] = {}

    def register(self, cls: Type[GameRenderer]) -> Type[GameRenderer]:
        inst = cls()
        self._renderers[inst.game_name.lower()] = inst
        return cls

    def get(self, game_name: str) -> GameRenderer:
        key = game_name.lower()
        if key not in self._renderers:
            raise KeyError(f"No client renderer registered for game '{game_name}'")
        return self._renderers[key]


RENDERER_REGISTRY = RendererRegistry()


def format_room_config(config: Dict[str, Any]) -> str:
    if not config:
        return "(default)"
    parts = [
        f"{k}={'Unlimited' if not v or int(v) <= 0 else f'{v}s'}" if k == "turn_timeout" else f"{k}={v}"
        for k, v in config.items()
    ]
    return ", ".join(parts)


def render_lobby_overview(lobby: Dict[str, Any], viewer_name: str, width: int = 88) -> str:
    players = lobby.get("players") or []
    rooms = lobby.get("rooms") or []
    total_players = int(lobby.get("total_players") or len(players))
    total_rooms = int(lobby.get("total_rooms") or len(rooms))
    players_hdr = (
        f"Online Players ({len(players)}/{total_players}):"
        if total_players > len(players)
        else f"Online Players ({len(players)}):"
    )
    rooms_hdr = (
        f"Game Rooms ({len(rooms)}/{total_rooms}):"
        if total_rooms > len(rooms)
        else f"Game Rooms ({len(rooms)}):"
    )
    lines = [
        box_divider(width, "="),
        box_line(f"ONLINE BOARD GAME LOBBY  |  Logged in as: {viewer_name}", width),
        box_divider(width, "-"),
        box_line(players_hdr, width),
    ]

    if not players:
        lines.append(box_line("  (no players online)", width))
    else:
        col_w = (width - 6) // 2
        cells = [
            pad_right(
                f"{idx}. {p.get('name')}"
                + (" *YOU*" if p.get("name") == viewer_name else "")
                + f" [{p.get('status')}"
                + (f" #{p['room_id']}" if p.get("room_id") is not None else "")
                + "]",
                col_w,
            )
            for idx, p in enumerate(players, 1)
        ]
        for i in range(0, len(cells), 2):
            lines.append(box_line("  ".join(cells[i : i + 2]), width))

    lines.append(box_divider(width, "-"))
    lines.append(box_line(rooms_hdr, width))
    if not rooms:
        lines.append(box_line("  (no rooms available - use 'create' to open one)", width))
    else:
        for r in rooms:
            spec = int(r.get("spectator_count") or 0)
            members = ", ".join(p["name"] for p in r.get("players", [])) or "(empty)"
            spec_tag = f" (+{spec} spec)" if spec > 0 else ""
            lines.append(
                box_line(
                    f"  Room #{r['room_id']:<2} | {r['game']:<10} | {r['status']:<7} | "
                    f"{r['player_count']}/{r['max_players']}{spec_tag} | {members}",
                    width,
                )
            )

    lines.append(box_divider(width, "="))
    return "\n".join(lines)


def _format_occupied_seat(s_num: int, p: Dict[str, Any]) -> str:
    badge = "\033[32;1m[READY]\033[0m" if p.get("ready") else "\033[33m[WAITING]\033[0m"
    bot_tag = f" \033[36m[BOT: {p.get('bot_model') or 'bot'}]\033[0m" if p.get("is_bot") else ""
    return f"  Seat {s_num}: {p['name']:<16} {badge}{bot_tag}"


def render_room_detail(room: Dict[str, Any], width: int = 88) -> str:
    max_p = int(room.get("max_players") or 4)
    spectators = room.get("spectators") or []
    spec_cnt = int(room.get("spectator_count") or len(spectators))
    lines = [
        box_divider(width, "-"),
        box_line(
            f"Room #{room['room_id']} [{room['game']}] - Status: {room['status']} "
            f"({room['player_count']}/{max_p} seats, {spec_cnt} watching, min {room['min_players']} to start)",
            width,
        ),
        box_line(f"Settings: {format_room_config(room.get('config') or {})}  (use 'set <key> <val>' before game)", width),
        box_divider(width, "-"),
    ]

    seat_slots = room.get("seats")
    if isinstance(seat_slots, list) and seat_slots:
        for slot in seat_slots:
            s_num = int(slot.get("seat", 1))
            occ = slot.get("occupant")
            line = (
                _format_occupied_seat(s_num, occ)
                if isinstance(occ, dict)
                else f"  Seat {s_num}: \033[90m(empty)  <- type 'cd {s_num}' to sit\033[0m"
            )
            lines.append(box_line(line, width))
    else:
        for idx, p in enumerate(room.get("players") or [], 1):
            lines.append(box_line(_format_occupied_seat(idx, p), width))

    spec_names = ", ".join(str(s.get("name", "?")) for s in spectators) or "(none)"
    lines += [
        box_divider(width, "-"),
        box_line(f"  Spectators ({len(spectators)}): {spec_names}", width),
        box_line(
            f"  Tip: 'cd 1-{max_p}' sit/switch seat | 'cd 0' (or other number) spectate | 'cd ..' leave",
            width,
        ),
        box_divider(width, "-"),
    ]
    return "\n".join(lines)


def render_bot_list(data: Dict[str, Any], width: int = 88) -> str:
    lines = [
        box_divider(width, "-"),
        box_line("Available Bots", width),
        box_divider(width, "-"),
        box_line(f"  {'ID':<4} {'BOT NAME':<24} DESCRIPTION", width),
    ]
    for b in data.get("bots") or []:
        lines.append(box_line(f"  {b.get('id', 0):<4} {b.get('name', '?'):<24} {b.get('description', '')}", width))
    lines += [
        box_divider(width, "-"),
        box_line("Use 'bot add <id|name>' inside a waiting room (e.g. 'bot add 0' or 'bot add 1').", width),
        box_divider(width, "-"),
    ]
    return "\n".join(lines)
