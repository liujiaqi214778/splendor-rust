"""Event-driven, command-oriented terminal session for the board game client."""

import asyncio
import sys
import threading
from typing import Any, Dict, List, Optional

from .net import NetworkClient, ServerError
from .renderers import (
    CommandParseError,
    GameRenderer,
    RENDERER_REGISTRY,
    render_bot_list,
    render_lobby_overview,
    render_room_detail,
)

_COMMAND_HELP: Dict[str, str] = {
    "refresh": "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
    "ls": "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
    "players": "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
    "rooms": "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
    "groups": "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
    "create": "Usage: create [game_name]\n  Create a new waiting room and auto-join it (default game: Splendor).",
    "join": "Usage:\n  In Lobby: join/cd <room_id>          Enter a room as a spectator (works for WAITING & PLAYING rooms)\n  In Room:  cd <1..4>                  Sit in Seat #1..#4 (or switch seats)\n            cd <other number>          Stand up and return to the spectator area (e.g. 'cd 0' or 'cd 5')\n            cd .. | cd - | cd /        Leave the room and return to lobby",
    "cd": "Usage:\n  In Lobby: cd <room_id>               Enter a room as a spectator (works for WAITING & PLAYING rooms)\n  In Room:  cd <1..4>                  Sit in Seat #1..#4 (or switch seats)\n            cd <other number>          Stand up and return to the spectator area (e.g. 'cd 0' or 'cd 5')\n            cd .. | cd - | cd /        Leave the room and return to lobby",
    "info": "Usage: info [room_id]\n  Show seats, bots, settings, and ready statuses of a room (defaults to current room).",
    "ginfo": "Usage: info [room_id]\n  Show seats, bots, settings, and ready statuses of a room (defaults to current room).",
    "set": "Usage: set [key value] | set <k1>=<v1> ...\n  View or modify pre-game room settings.\n  Examples: 'set', 'set timeout 60', 'set timeout off', 'set target_score 20'.",
    "config": "Usage: set [key value] | set <k1>=<v1> ...\n  View or modify pre-game room settings.",
    "bot": "Usage:\n  bot list              List all server-supported bots (<id, bot_name>)\n  bot add <id|name>     Add a bot to the current waiting room (auto-ready)\n  bot rm [bot_name]     Remove a bot by name (or remove the last added bot)",
    "auto": "Usage (during an active match):\n  auto list             List available bots (<id, bot_name>)\n  auto <id|name>        Delegate your turns to a bot (e.g. 'auto 0', 'auto 1', 'auto qwen3:8b')\n  auto off              Stop auto-play and resume manual control",
    "delegate": "Usage (during an active match):\n  auto list | auto <id|name> | auto off",
    "ready": "Usage: ready | start\n  Seated player: toggle READY / WAITING status.\n  Spectator: if 2+ bots are seated and no humans are seated, starts a Bot-vs-Bot exhibition match.",
    "start": "Usage: ready | start\n  Alias for 'ready'. Starts an all-bot exhibition match when spectating.",
    "leave": "Usage: leave | quit | cd ..\n  Leave the current room back to lobby (spectators leave without affecting an active match; seated players forfeit).",
    "quit": "Usage: leave | quit | cd ..\n  Leave the current room back to lobby (spectators leave without affecting an active match; seated players forfeit).",
    "chat": "Usage: chat <message>\n  Broadcast a chat message to your current room (or lobby if not in a room).",
    "say": "Usage: chat <message>\n  Broadcast a chat message to your current room (or lobby if not in a room).",
    "send": "Usage: send <username> <message>\n  Send a private whisper message to an online player.",
    "whisper": "Usage: send <username> <message>\n  Send a private whisper message to an online player.",
    "w": "Usage: send <username> <message>\n  Send a private whisper message to an online player.",
    "exit": "Usage: exit\n  Disconnect from the server and exit the client.",
    "help": "Usage: help | <cmd> -h\n  Show command reference.",
    "h": "Usage: help | <cmd> -h\n  Show command reference.",
    "take": "Usage: take <c1> <c2> <c3> | take <c> <c>\n  Take 3 distinct gems or 2 identical gems (needs >=4 in bank). Colors: w u g r b.",
    "t": "Usage: take <c1> <c2> <c3> | take <c> <c>\n  Take 3 distinct gems or 2 identical gems (needs >=4 in bank). Colors: w u g r b.",
    "buy": "Usage: buy <tier 1-3> <slot 1-4>\n  Purchase a face-up development card using gems, permanent bonuses, and gold.",
    "b": "Usage: buy <tier 1-3> <slot 1-4>\n  Purchase a face-up development card using gems, permanent bonuses, and gold.",
    "reserve": "Usage: reserve <tier 1-3> [slot 1-4]\n  Reserve a face-up card (or omit slot to blind-draw from deck) and gain 1 Gold (Y).",
    "res": "Usage: reserve <tier 1-3> [slot 1-4]\n  Reserve a face-up card (or omit slot to blind-draw from deck) and gain 1 Gold (Y).",
    "u": "Usage: reserve <tier 1-3> [slot 1-4]\n  Reserve a face-up card (or omit slot to blind-draw from deck) and gain 1 Gold (Y).",
    "redeem": "Usage: redeem [1-3]\n  Purchase one of your reserved cards (default index: 1).",
    "r": "Usage: redeem [1-3]\n  Purchase one of your reserved cards (default index: 1).",
    "discard": "Usage: discard <c1> [c2...]\n  Discard excess tokens down to 10 during DISCARD_GEMS phase. Colors: w u g r b y.",
    "d": "Usage: discard <c1> [c2...]\n  Discard excess tokens down to 10 during DISCARD_GEMS phase. Colors: w u g r b y.",
    "noble": "Usage: noble <index>\n  Choose which visiting noble to claim during CHOOSE_NOBLE phase.",
    "n": "Usage: noble <index>\n  Choose which visiting noble to claim during CHOOSE_NOBLE phase.",
    "pass": "Usage: pass\n  Pass your turn without taking an action.",
    "p": "Usage: pass\n  Pass your turn without taking an action.",
    "board": "Usage: board\n  Re-render the current game board.",
    "show": "Usage: board\n  Re-render the current game board.",
}


class BoardGameCLI:
    """Pure command-driven async CLI managing Lobby, Waiting Room, and In-Game states."""

    def __init__(self, host: str, port: int, username: str) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.net = NetworkClient(on_event=self._on_server_event)

        self.current_room: Optional[Dict[str, Any]] = None
        self.seat: Optional[int] = None
        self.ready: bool = False
        self.active_game: Optional[str] = None
        self.renderer: Optional[GameRenderer] = None
        self.current_view: Optional[Dict[str, Any]] = None

        self._input_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        self._running = False
        self._awaiting_input = False

    @property
    def prompt(self) -> str:
        if self.active_game and self.current_view is not None:
            turn = self.current_view.get("current_player")
            is_seated = any(
                p.get("name") == self.username
                for p in (self.current_view.get("players") or [])
            )
            if not is_seated:
                return f"[{self.active_game} | \033[36;1mSPECTATING\033[0m | turn: {turn}] > "
            if turn == self.username and not self.current_view.get("is_over"):
                phase = self.current_view.get("phase", "MAIN")
                suffix = f" ({phase})" if phase != "MAIN" else ""
                return f"[{self.active_game} | \033[32;1mYOUR TURN{suffix}\033[0m] > "
            return f"[{self.active_game} | turn: {turn}] > "
        if self.current_room is not None:
            rid = self.current_room["room_id"]
            if self.seat is not None:
                st = "READY" if self.ready else "WAITING"
                return f"[Room #{rid} | Seat {self.seat} | {st}] > "
            return f"[Room #{rid} | \033[36mSPECTATING\033[0m] > "
        return f"[Lobby | {self.username}] > "

    def _emit(self, text: str, redraw_prompt: bool = True) -> None:
        if self._awaiting_input:
            sys.stdout.write("\r\033[K")
        sys.stdout.write(text + "\n")
        if redraw_prompt and self._running and self._awaiting_input:
            sys.stdout.write(self.prompt)
        sys.stdout.flush()

    async def run(self) -> int:
        print(f"Connecting to {self.host}:{self.port} as '{self.username}'...")
        try:
            await self.net.connect(self.host, self.port)
            login_data = await self.net.login(self.username)
        except (OSError, ConnectionError, ServerError) as exc:
            print(f"Connection/Login failed: {exc}")
            await self.net.close()
            return 1

        self._running = True
        print(render_lobby_overview(login_data["lobby"], self.username))
        print("Type 'help' to view available commands.")

        cleanup_reader = self._install_stdin_reader()
        try:
            while self._running and self.net.is_connected:
                self._awaiting_input = True
                sys.stdout.write(self.prompt)
                sys.stdout.flush()

                line = await self._input_queue.get()
                self._awaiting_input = False
                if line is None:
                    break
                line = line.strip()
                if not line:
                    continue
                await self._dispatch_line(line)
        finally:
            self._running = False
            self._awaiting_input = False
            cleanup_reader()
            await self.net.close()
        return 0

    def _install_stdin_reader(self):
        loop = asyncio.get_running_loop()
        try:
            fd = sys.stdin.fileno()
            loop.add_reader(fd, self._on_stdin_ready)
            return lambda: loop.remove_reader(fd)
        except (NotImplementedError, OSError, ValueError):
            def _thread_reader() -> None:
                while self._running:
                    line = sys.stdin.readline()
                    if not line:
                        loop.call_soon_threadsafe(self._input_queue.put_nowait, None)
                        break
                    loop.call_soon_threadsafe(self._input_queue.put_nowait, line)

            threading.Thread(target=_thread_reader, daemon=True).start()
            return lambda: None

    def _on_stdin_ready(self) -> None:
        line = sys.stdin.readline()
        if not line:
            self._input_queue.put_nowait(None)
        else:
            self._input_queue.put_nowait(line)

    # ------------------------------------------------------------------
    # Command dispatching
    # ------------------------------------------------------------------

    async def _dispatch_line(self, line: str) -> None:
        tokens = line.split()
        cmd = tokens[0].lower()
        args = tokens[1:]

        # Universal per-command help: `<cmd> -h` or `<cmd> --help`
        if any(a in ("-h", "--help") for a in args):
            msg = _COMMAND_HELP.get(cmd)
            if msg:
                print(msg)
            else:
                print(f"No help entry for '{cmd}'. Type 'help' to list all commands.")
            return

        try:
            # Global commands across all modes
            if cmd in ("help", "h", "?"):
                self._show_help()
                return
            if cmd in ("chat", "say"):
                if not args:
                    print("Usage: chat <message>")
                    return
                await self.net.request("chat.send", {"message": " ".join(args)})
                return
            if cmd in ("send", "whisper", "w"):
                if len(args) < 2:
                    print("Usage: send <username> <message>")
                    return
                await self.net.request(
                    "chat.send",
                    {"to": args[0], "message": " ".join(args[1:])},
                )
                return
            if cmd == "exit":
                self._running = False
                return

            # In-game mode
            if self.active_game is not None and self.renderer is not None:
                await self._handle_game_command(cmd, args, tokens)
                return

            # Lobby & Waiting-room mode
            await self._handle_lobby_command(cmd, args)

        except CommandParseError as exc:
            print(f"[Syntax] {exc}")
        except ServerError as exc:
            print(f"[Rejected] {exc.message}")
        except ConnectionError as exc:
            print(f"[Disconnected] {exc}")
            self._running = False

    async def _handle_game_command(
        self,
        cmd: str,
        args: List[str],
        tokens: List[str],
    ) -> None:
        assert self.renderer is not None
        if cmd in ("board", "show"):
            if self.current_view is not None:
                print(self.renderer.render_board(self.current_view, self.username))
            return
        if cmd in ("auto", "delegate"):
            if not args:
                print(_COMMAND_HELP["auto"])
                return
            sub = args[0].lower()
            if sub in ("list", "ls"):
                data = await self.net.request("bot.list")
                print(render_bot_list(data))
            elif sub in ("off", "stop", "none"):
                res = await self.net.request("game.delegate", {"off": True})
                if res.get("room"):
                    self._sync_room(res["room"])
                print("Auto-play disabled. You are back in manual control.")
            else:
                target = " ".join(args)
                res = await self.net.request("game.delegate", {"target": target})
                if res.get("room"):
                    self._sync_room(res["room"])
                model = res.get("model") or "bot"
                print(
                    f"Auto-play enabled: delegated to '{model}'. Type 'auto off' to take back control."
                )
            return
        if cmd == "bot":
            if args and args[0].lower() == "list":
                data = await self.net.request("bot.list")
                print(render_bot_list(data))
            else:
                print("In-game: use 'auto list' / 'auto <id|name>' / 'auto off' for bot delegation.")
            return
        if cmd in ("leave", "quit") or (
            cmd in ("cd", "join") and args and args[0] in ("..", "-", "/")
        ):
            was_spectating = self.seat is None
            res = await self.net.request("room.leave")
            self._clear_room_and_game()
            if was_spectating:
                print(f"Stopped spectating Room #{res['left_room_id']} and returned to lobby.")
            else:
                print("Left the game and returned to lobby.")
            print(render_lobby_overview(res["lobby"], self.username))
            return

        action = self.renderer.parse_command(tokens, self.current_view)
        await self.net.request("game.action", {"action": action})

    async def _handle_lobby_command(self, cmd: str, args: List[str]) -> None:
        if cmd in ("refresh", "ls", "players", "rooms", "groups"):
            snap = await self.net.request("lobby.state")
            print(render_lobby_overview(snap, self.username))
            return

        if cmd == "create":
            game_name = args[0] if args else "Splendor"
            res = await self.net.request("room.create", {"game": game_name})
            self._sync_room(res["room"])
            print(render_room_detail(res["room"]))
            return

        if cmd in ("join", "cd"):
            if not args:
                if self.current_room is not None:
                    max_p = int(self.current_room.get("max_players") or 4)
                    print(
                        f"Usage: cd <1..{max_p}> (sit) | cd 0 (spectate) | cd .. (leave room)"
                    )
                else:
                    print("Usage: join/cd <room_id>")
                return
            if args[0] in ("..", "-", "/"):
                if self.current_room is not None:
                    await self._leave_current_room()
                else:
                    print("You are already in the lobby.")
                return
            try:
                target = int(args[0])
            except ValueError:
                print(
                    "Seat number must be an integer."
                    if self.current_room is not None
                    else "Room ID must be an integer."
                )
                return
            if self.current_room is not None:
                max_p = int(self.current_room.get("max_players") or 4)
                if 1 <= target <= max_p:
                    res = await self.net.request("room.seat", {"seat": target})
                    self._sync_room(res["room"])
                    print(f"Seated at Seat #{target}.")
                else:
                    res = await self.net.request("room.seat", {"seat": None})
                    self._sync_room(res["room"])
                    print("Moved to the spectator area.")
                print(render_room_detail(res["room"]))
                return
            if target < 0:
                print("You are already in the lobby.")
                return
            res = await self.net.request("room.join", {"room_id": target})
            self._sync_room(res["room"])
            if res["room"].get("status") != "PLAYING":
                print(render_room_detail(res["room"]))
            return

        if cmd in ("leave", "quit"):
            if self.current_room is not None:
                await self._leave_current_room()
            else:
                print("You are not in any room. Use 'exit' to disconnect.")
            return

        if cmd in ("set", "config"):
            await self._handle_room_config(args)
            return

        if cmd == "bot":
            await self._handle_bot_command(args)
            return

        if cmd in ("info", "ginfo"):
            payload: Dict[str, Any] = {}
            if args:
                try:
                    payload["room_id"] = int(args[0])
                except ValueError:
                    print("Room ID must be an integer.")
                    return
            res = await self.net.request("room.info", payload)
            print(render_room_detail(res["room"]))
            return

        if cmd in ("ready", "start"):
            res = await self.net.request("room.ready")
            self._sync_room(res["room"])
            return

        print(f"Unknown command '{cmd}'. Type 'help' for instructions.")

    async def _handle_room_config(self, args: List[str]) -> None:
        if self.current_room is None:
            print("Join a room first before viewing or changing room settings.")
            return

        if not args:
            res = await self.net.request("room.info", {})
            room = res["room"]
            self._sync_room(room)
            cfg = room.get("config") or {}
            help_map = room.get("config_help") or {}
            print(f"Room #{room['room_id']} Settings:")
            for k, v in cfg.items():
                disp = "Unlimited" if k == "turn_timeout" and (not v or int(v) <= 0) else str(v)
                desc = help_map.get(k, "")
                suffix = f"  ({desc})" if desc else ""
                print(f"  {k:<14} = {disp}{suffix}")
            print("Usage: set <key> <value>  (e.g. 'set timeout 60', 'set timeout off', 'set target_score 15')")
            return

        settings: Dict[str, Any] = {}
        if len(args) == 2 and "=" not in args[0]:
            settings[args[0]] = args[1]
        else:
            for token in args:
                if "=" not in token:
                    print("Usage: set <key> <value>  or  set <key1>=<val1> [key2=val2]")
                    return
                k, v = token.split("=", 1)
                settings[k] = v

        res = await self.net.request("room.config", {"settings": settings})
        self._sync_room(res["room"])
        print(render_room_detail(res["room"]))

    async def _handle_bot_command(self, args: List[str]) -> None:
        if not args:
            print(_COMMAND_HELP["bot"])
            return
        sub = args[0].lower()
        if sub in ("list", "ls"):
            data = await self.net.request("bot.list")
            print(render_bot_list(data))
            return
        if sub == "add":
            if len(args) < 2:
                print("Usage: bot add <id|name>  (run 'bot list' first)")
                return
            res = await self.net.request("room.bot_add", {"target": args[1]})
            self._sync_room(res["room"])
            print(f"Added bot {res.get('bot_name')} ({res.get('model')}).")
            if self.active_game is None:
                print(render_room_detail(res["room"]))
            return
        if sub in ("rm", "remove", "del"):
            payload: Dict[str, Any] = {"name": args[1]} if len(args) >= 2 else {}
            res = await self.net.request("room.bot_remove", payload)
            self._sync_room(res["room"])
            print(f"Removed bot {res.get('removed')}.")
            print(render_room_detail(res["room"]))
            return
        print(f"Unknown bot subcommand '{args[0]}'. Run 'bot -h' for usage.")

    async def _leave_current_room(self) -> None:
        res = await self.net.request("room.leave")
        self._clear_room_and_game()
        print(f"Left Room #{res['left_room_id']}.")
        print(render_lobby_overview(res["lobby"], self.username))

    def _show_help(self) -> None:
        if self.active_game and self.renderer:
            print(self.renderer.help_text())
            return
        print(
            "\n".join(
                [
                    "Lobby & Room Commands (append '-h' to any command for detailed usage):",
                    "  refresh / ls           Show online players and rooms",
                    "  create [game]          Create and enter a new room as spectator (default: Splendor)",
                    "  join / cd <room_id>    Enter a room as spectator (works for WAITING & PLAYING rooms)",
                    "  cd <1..4>              (Inside room) Sit in Seat #1..#4 or switch seats",
                    "  cd <other number>      (Inside room) Stand up and return to the spectator area (e.g. 'cd 0')",
                    "  cd .. / leave / quit   Leave current room back to lobby",
                    "  info [room_id]         Show seats, spectators, settings, and ready status",
                    "  set [key value]        View or change room settings before game (e.g. 'set timeout 60')",
                    "  bot list               List available bots (<id, bot_name>) discovered by server",
                    "  bot add <id|name>      Add a bot to the current waiting room",
                    "  bot rm [bot_name]      Remove a bot from the current waiting room",
                    "  ready / start          Toggle ready (or start an all-bot match when spectating)",
                    "  chat <msg>             Chat in current room (or lobby)",
                    "  send <user> <msg>      Send private message to an online player",
                    "  exit                   Disconnect and quit client",
                ]
            )
        )

    # ------------------------------------------------------------------
    # Server push event handling
    # ------------------------------------------------------------------

    async def _on_server_event(self, event: str, data: Dict[str, Any]) -> None:
        if event == "room.updated":
            room = data.get("room")
            if isinstance(room, dict):
                member_names = {p.get("name") for p in room.get("players", [])} | {
                    s.get("name") for s in room.get("spectators", [])
                }
                if self.username in member_names:
                    self._sync_room(room)
            lines = []
            if data.get("notice"):
                lines.append(f"[Room] {data['notice']}")
            if isinstance(room, dict) and self.active_game is None:
                lines.append(render_room_detail(room))
            if lines:
                self._emit("\n".join(lines))
            return

        if event == "game.started":
            game_name = str(data.get("game", "Splendor"))
            self.active_game = game_name
            self.renderer = RENDERER_REGISTRY.get(game_name)
            timeout = int(data.get("turn_timeout_sec") or 0)
            timeout_label = f"{timeout}s" if timeout > 0 else "Unlimited"
            self._emit(
                f"\n\033[36;1m=== {game_name} Match Started! (Turn timeout: {timeout_label}) ===\033[0m",
                redraw_prompt=False,
            )
            return

        if event == "game.state":
            view = data.get("view")
            if not isinstance(view, dict):
                return
            game_name = str(data.get("game") or view.get("game") or "Splendor")
            if self.renderer is None:
                self.active_game = game_name
                self.renderer = RENDERER_REGISTRY.get(game_name)
            self.current_view = view

            out_lines: List[str] = []
            for ev in data.get("events") or []:
                if isinstance(ev, dict) and ev.get("message"):
                    out_lines.append(f"  * {ev['message']}")
            out_lines.append(self.renderer.render_board(view, self.username))
            self._emit("\n".join(out_lines))
            return

        if event == "game.timer_warning":
            secs = data.get("seconds_left", 10)
            self._emit(f"\033[33;1m[Timer] {secs} seconds remaining on your turn!\033[0m")
            return

        if event == "game.ended":
            result = data.get("result") or {}
            summary = result.get("summary", "Match ended.")
            self.active_game = None
            self.renderer = None
            self.current_view = None
            self.ready = False
            self._emit(f"\033[33;1m[Match Ended] {summary}\033[0m")
            return

        if event == "chat.message":
            scope = data.get("scope", "chat")
            sender = data.get("from", "?")
            msg = data.get("message", "")
            if scope == "whisper":
                target = data.get("to", "")
                self._emit(f"\033[35m[Whisper {sender} -> {target}]\033[0m {msg}")
            else:
                self._emit(f"\033[36m[{scope}] {sender}:\033[0m {msg}")
            return

        if event == "connection.lost":
            if self._running:
                reason = data.get("reason", "Connection closed")
                self._running = False
                self._emit(f"\n\033[31;1m[Disconnected] {reason}\033[0m", redraw_prompt=False)
                self._input_queue.put_nowait(None)

    def _sync_room(self, room: Dict[str, Any]) -> None:
        self.current_room = room
        self.seat = None
        self.ready = False
        for p in room.get("players", []):
            if p.get("name") == self.username:
                seat_val = p.get("seat")
                self.seat = int(seat_val) if seat_val is not None else None
                self.ready = bool(p.get("ready", False))
                break

    def _clear_room_and_game(self) -> None:
        self.current_room = None
        self.seat = None
        self.ready = False
        self.active_game = None
        self.renderer = None
        self.current_view = None
