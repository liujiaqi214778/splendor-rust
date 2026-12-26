"""Interactive Textual application frontend reusing NetworkClient."""

import socket
from typing import Any, Dict, List, Optional

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.markup import escape
from textual.widgets import (
    Button,
    ContentSwitcher,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Static,
)

from client.net import NetworkClient, ServerError
from client.renderers import CommandParseError, RENDERER_REGISTRY
from client.renderers.base import format_room_config
from .base import GameActionRequested, GameTUIWidget, TUI_GAME_REGISTRY


class BoardGameTUIApp(App[int]):
    """Full-screen interactive TUI frontend decoupled from BoardGameCLI."""

    TITLE = "Online Board Game TUI"
    BINDINGS = [
        Binding("f5", "refresh_lobby", "Refresh Lobby"),
        Binding("ctrl+q", "quit_app", "Quit"),
    ]

    CSS = """
    #root-layout, #game-mount { height: 1fr; }
    #stage-col { width: 72%; height: 1fr; padding: 0 1; }
    #side-col { width: 28%; height: 1fr; border-left: tall $panel; padding: 0 1; }
    .toolbar { height: auto; margin: 1 0; align: left middle; }
    .toolbar Button, #bot-bar Button { margin-right: 1; }
    #rooms-table { height: 1fr; margin-bottom: 1; }
    #online-players {
        height: auto; max-height: 8; background: $surface;
        border: solid $panel; padding: 0 1; margin-bottom: 1;
    }
    #room-header { background: $panel; padding: 0 1; margin-top: 1; text-style: bold; }
    #room-seats { background: $surface; border: solid $panel; padding: 1; margin: 1 0; }
    #config-bar, #bot-bar { height: auto; align: left middle; margin-bottom: 1; }
    #config-bar Label, #bot-bar Label { padding: 1 1 0 0; }
    #config-bar Input { width: 14; margin-right: 1; }
    #bot-bar Input { width: 18; margin-right: 1; }
    #game-top-bar { height: auto; align: left middle; margin: 0 0 1 0; }
    #game-top-title { width: 1fr; padding: 1 0 0 0; text-style: bold; }
    #event-log { height: 1fr; border: solid $panel; margin-bottom: 1; }
    #chat-input { dock: bottom; }
    """

    def __init__(self, host: str, port: int, username: str, sock: Optional[socket.socket] = None) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self.username = username
        self._injected_sock = sock
        self.net = NetworkClient(on_event=self._on_server_event)

        self.current_room: Optional[Dict[str, Any]] = None
        self.seat: Optional[int] = None
        self.active_game: Optional[str] = None
        self.game_widget: Optional[GameTUIWidget] = None
        self._room_ids_in_table: List[int] = []

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="root-layout"):
            with Vertical(id="stage-col"):
                with ContentSwitcher(initial="pane-lobby", id="stage-switcher"):
                    with Vertical(id="pane-lobby"):
                        with Horizontal(classes="toolbar"):
                            yield Button("Refresh", id="btn-refresh", variant="primary")
                            yield Button("+ New Room", id="btn-create-room", variant="success")
                            yield Button("Enter / Watch", id="btn-join-selected")
                        yield DataTable(id="rooms-table", cursor_type="row")
                        yield Static("Online Players: -", id="online-players")

                    with Vertical(id="pane-room"):
                        yield Static("Room #-", id="room-header")
                        yield Static("", id="room-seats")
                        with Horizontal(classes="toolbar", id="seat-bar"):
                            for i in range(1, 5):
                                yield Button(f"Seat {i}", id=f"btn-seat-{i}")
                            yield Button("Spectate", id="btn-spectate", variant="default")
                        with Horizontal(id="config-bar"):
                            yield Label("Timeout(s):")
                            yield Input(value="0", id="inp-timeout", placeholder="0=off")
                            yield Label("Goal(pt):")
                            yield Input(value="15", id="inp-target-score", placeholder="15")
                            yield Button("Apply Settings", id="btn-apply-config")
                        with Horizontal(id="bot-bar"):
                            yield Label("Bot(id/name):")
                            yield Input(value="0", id="inp-bot-target", placeholder="0 or model")
                            yield Button("List Bots", id="btn-bot-list")
                            yield Button("+ Add Bot", id="btn-bot-add", variant="primary")
                            yield Button("- Rm Bot", id="btn-bot-rm")
                        with Horizontal(classes="toolbar"):
                            yield Button("Ready / Unready", id="btn-ready", variant="success")
                            yield Button("Leave Room", id="btn-leave-room", variant="warning")

                    with Vertical(id="pane-game"):
                        with Horizontal(id="game-top-bar"):
                            yield Static("Active Match", id="game-top-title")
                            yield Button("Leave / Forfeit", id="btn-leave-game", variant="error")
                        yield Vertical(id="game-mount")

            with Vertical(id="side-col"):
                yield Label("Events & Chat")
                yield RichLog(id="event-log", wrap=True, markup=True)
                yield Input(id="chat-input", placeholder="Chat, /w <user> <msg>, or /cmd ...")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#rooms-table", DataTable).add_columns(
            "Room", "Game", "Status", "Seats", "Settings", "Members"
        )
        self.sub_title = f"{self.username} @ {self.host}:{self.port}"
        try:
            if self._injected_sock is not None:
                await self.net.connect_sock(self._injected_sock)
            else:
                await self.net.connect(self.host, self.port)
            login_data = await self.net.login(self.username)
        except (OSError, ConnectionError, ServerError) as exc:
            self._log(f"[bold red]Connection/Login failed:[/] {escape(str(exc))}")
            self.exit(1)
            return

        self._log(f"[bold green]Connected as '{escape(self.username)}'.[/]")
        self._render_lobby(login_data["lobby"])

    async def on_unmount(self) -> None:
        await self.net.close()

    def _log(self, markup_text: str) -> None:
        if self.is_mounted:
            try:
                self.query_one("#event-log", RichLog).write(markup_text)
            except NoMatches:
                pass

    async def _rpc(self, action: str, data: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        try:
            return await self.net.request(action, data)
        except (ServerError, ConnectionError) as exc:
            self._log(f"[red]{escape(str(exc))}[/]")
            return None

    # ------------------------------------------------------------------
    # View rendering
    # ------------------------------------------------------------------

    def _render_lobby(self, lobby: Dict[str, Any]) -> None:
        table = self.query_one("#rooms-table", DataTable)
        table.clear()
        self._room_ids_in_table.clear()

        for r in lobby.get("rooms") or []:
            rid = int(r["room_id"])
            self._room_ids_in_table.append(rid)
            members = ", ".join(p["name"] for p in r.get("players", [])) or "(empty)"
            spec_cnt = int(r.get("spectator_count") or 0)
            seat_col = f"{r['player_count']}/{r['max_players']}" + (f" (+{spec_cnt}s)" if spec_cnt > 0 else "")
            table.add_row(
                f"#{rid}", str(r["game"]), str(r["status"]), seat_col,
                format_room_config(r.get("config") or {}), members, key=str(rid),
            )

        players = lobby.get("players") or []
        p_tags = [
            f"[bold]{escape(str(p['name']))}[/]({p['status']}"
            + (f"#{p['room_id']}" if p.get("room_id") is not None else "")
            + ")"
            for p in players
        ]
        self.query_one("#online-players", Static).update(
            f"[bold]Online Players ({len(players)}):[/] " + (", ".join(p_tags) or "(none)")
        )

    def _format_seat_line(self, s_num: int, p: Dict[str, Any]) -> str:
        badge = "[bold green]READY[/]" if p.get("ready") else "[yellow]WAITING[/]"
        me = " [cyan](you)[/]" if p.get("name") == self.username else ""
        btag = f" [magenta]\\[BOT: {escape(str(p.get('bot_model') or 'bot'))}][/]" if p.get("is_bot") else ""
        return f"Seat {s_num}: [bold]{escape(str(p['name']))}[/]{me}{btag} — {badge}"

    def _enter_room_pane(self, room: Dict[str, Any]) -> None:
        self.current_room = room
        self.seat = next(
            (int(p["seat"]) for p in (room.get("players") or []) if p.get("name") == self.username and p.get("seat") is not None),
            None,
        )

        self.query_one("#stage-switcher", ContentSwitcher).current = "pane-room"
        cfg = room.get("config") or {}
        role_tag = f"Seat #{self.seat}" if self.seat is not None else "SPECTATING"
        self.query_one("#room-header", Static).update(
            f"Room #{room['room_id']} \\[{escape(str(room['game']))}]  |  {room['status']} "
            f"({room['player_count']}/{room['max_players']}, min {room['min_players']})  |  "
            f"[cyan]{role_tag}[/]  |  {escape(format_room_config(cfg))}"
        )

        seat_slots = room.get("seats")
        if isinstance(seat_slots, list) and seat_slots:
            seat_lines = [
                self._format_seat_line(int(slot.get("seat", 1)), slot["occupant"])
                if isinstance(slot.get("occupant"), dict)
                else f"Seat {slot.get('seat', 1)}: [dim](empty — click 'Seat {slot.get('seat', 1)}' to sit)[/]"
                for slot in seat_slots
            ]
        else:
            seat_lines = [self._format_seat_line(i, p) for i, p in enumerate(room.get("players") or [], 1)]

        spectators = room.get("spectators") or []
        spec_names = [
            f"[cyan]{escape(str(s.get('name')))} (you)[/]" if s.get("name") == self.username else escape(str(s.get("name")))
            for s in spectators
        ]
        seat_lines.append(f"[bold cyan]Spectators ({len(spectators)}):[/] " + (", ".join(spec_names) or "(none)"))
        self.query_one("#room-seats", Static).update("\n".join(seat_lines))

        self.query_one("#inp-timeout", Input).value = str(cfg.get("turn_timeout", 0))
        if "target_score" in cfg:
            self.query_one("#inp-target-score", Input).value = str(cfg["target_score"])

    async def _mount_game_widget(self, game_name: str, timeout_sec: int) -> None:
        self.active_game = game_name
        self.query_one("#stage-switcher", ContentSwitcher).current = "pane-game"
        rid = self.current_room["room_id"] if self.current_room else "?"
        t_label = f"{timeout_sec}s" if timeout_sec > 0 else "Unlimited"
        self.query_one("#game-top-title", Static).update(f"Room #{rid} — {game_name} (Turn timeout: {t_label})")

        mount_box = self.query_one("#game-mount", Vertical)
        await mount_box.remove_children()
        self.game_widget = TUI_GAME_REGISTRY.create(game_name)
        await mount_box.mount(self.game_widget)

    # ------------------------------------------------------------------
    # Actions & UI Event Handlers
    # ------------------------------------------------------------------

    async def action_refresh_lobby(self) -> None:
        if self.active_game is None and self.current_room is None:
            if (snap := await self._rpc("lobby.state")) is not None:
                self._render_lobby(snap)

    async def action_quit_app(self) -> None:
        await self.net.close()
        self.exit(0)

    async def _join_room_by_id(self, room_id: int) -> None:
        if (res := await self._rpc("room.join", {"room_id": room_id})) is None:
            return
        room = res["room"]
        self.current_room = room
        if room.get("status") != "PLAYING" or self.game_widget is None:
            self._enter_room_pane(room)
        msg = (
            f"[cyan]Entered Room #{room_id} (spectating live match).[/]"
            if room.get("status") == "PLAYING"
            else f"[cyan]Entered Room #{room_id} (spectating — pick a seat 1-4 to play).[/]"
        )
        self._log(msg)

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key and event.row_key.value is not None:
            await self._join_room_by_id(int(event.row_key.value))

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""

        if bid == "btn-refresh":
            if (snap := await self._rpc("lobby.state")) is not None:
                self._render_lobby(snap)
        elif bid == "btn-create-room":
            if (res := await self._rpc("room.create", {"game": "Splendor"})) is not None:
                self._enter_room_pane(res["room"])
                self._log(f"[cyan]Created and joined Room #{res['room']['room_id']}.[/]")
        elif bid == "btn-join-selected":
            table = self.query_one("#rooms-table", DataTable)
            if self._room_ids_in_table and 0 <= table.cursor_row < len(self._room_ids_in_table):
                await self._join_room_by_id(self._room_ids_in_table[table.cursor_row])
        elif bid == "btn-apply-config":
            t_val = self.query_one("#inp-timeout", Input).value.strip() or "0"
            s_val = self.query_one("#inp-target-score", Input).value.strip() or "15"
            res = await self._rpc("room.config", {"settings": {"turn_timeout": t_val, "target_score": s_val}})
            if res is not None:
                self._enter_room_pane(res["room"])
                self._log("[cyan]Room settings updated.[/]")
        elif bid == "btn-bot-list":
            if (data := await self._rpc("bot.list")) is not None:
                self._log("[bold cyan]=== Available Bots ===[/]")
                for b in data.get("bots") or []:
                    self._log(f"  [bold]{b['id']}[/]: {escape(str(b['name']))} — {escape(str(b.get('description', '')))}")
                self._log("[dim]Enter an ID or name and click '+ Add Bot'.[/]")
        elif bid == "btn-bot-add":
            target = self.query_one("#inp-bot-target", Input).value.strip() or "0"
            if (res := await self._rpc("room.bot_add", {"target": target})) is not None:
                if self.active_game is None:
                    self._enter_room_pane(res["room"])
                self._log(f"[cyan]Added bot {escape(str(res.get('bot_name')))} ({escape(str(res.get('model')))}).[/]")
        elif bid == "btn-bot-rm":
            if (res := await self._rpc("room.bot_remove", {})) is not None:
                self._enter_room_pane(res["room"])
                self._log(f"[yellow]Removed bot {escape(str(res.get('removed')))}[/]")
        elif bid in ("btn-seat-1", "btn-seat-2", "btn-seat-3", "btn-seat-4", "btn-spectate"):
            seat_num = None if bid == "btn-spectate" else int(bid.rsplit("-", 1)[1])
            if (res := await self._rpc("room.seat", {"seat": seat_num})) is not None:
                self._enter_room_pane(res["room"])
                self._log(f"[cyan]Seated at Seat #{seat_num}.[/]" if seat_num is not None else "[cyan]Returned to spectator area.[/]")
        elif bid == "btn-ready":
            await self._rpc("room.ready")
        elif bid in ("btn-leave-room", "btn-leave-game"):
            if (res := await self._rpc("room.leave")) is not None:
                self.current_room = self.seat = self.active_game = self.game_widget = None
                self.query_one("#stage-switcher", ContentSwitcher).current = "pane-lobby"
                self._render_lobby(res["lobby"])
                self._log(f"[yellow]Left Room #{res['left_room_id']}.[/]")

    async def on_game_action_requested(self, message: GameActionRequested) -> None:
        try:
            await self.net.request("game.action", {"action": message.action})
        except (ServerError, ConnectionError) as exc:
            self._log(f"[bold red]\\[Rejected][/] {escape(str(exc))}")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "chat-input":
            return
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return

        try:
            if text.startswith("/w "):
                parts = text.split(maxsplit=2)
                if len(parts) < 3:
                    self._log("[yellow]Usage: /w <username> <message>[/]")
                else:
                    await self.net.request("chat.send", {"to": parts[1], "message": parts[2]})
            elif text.startswith("/auto"):
                arg = text[5:].strip()
                if not arg or arg.lower() == "list":
                    data = await self.net.request("bot.list")
                    self._log("[bold cyan]=== Available Bots for /auto ===[/]")
                    for b in data.get("bots") or []:
                        self._log(f"  [bold]{b['id']}[/]: {escape(str(b['name']))}")
                elif arg.lower() in ("off", "stop", "none"):
                    await self.net.request("game.delegate", {"off": True})
                    self._log("[yellow]Auto-play disabled (manual control resumed).[/]")
                else:
                    res = await self.net.request("game.delegate", {"target": arg})
                    self._log(f"[cyan]Auto-play enabled: delegated to {escape(str(res.get('model')))}.[/]")
            elif text.startswith("/cmd ") and self.active_game:
                action = RENDERER_REGISTRY.get(self.active_game).parse_command(text[5:].split())
                await self.net.request("game.action", {"action": action})
            else:
                await self.net.request("chat.send", {"message": text})
        except (CommandParseError, ServerError, ConnectionError) as exc:
            self._log(f"[red]{escape(str(exc))}[/]")

    # ------------------------------------------------------------------
    # Server push events
    # ------------------------------------------------------------------

    async def _on_server_event(self, event: str, data: Dict[str, Any]) -> None:
        if event == "room.updated":
            if data.get("notice"):
                self._log(f"[cyan]\\[Room][/] {escape(str(data['notice']))}")
            room = data.get("room")
            if isinstance(room, dict) and self.active_game is None:
                members = {p.get("name") for p in room.get("players", [])} | {
                    s.get("name") for s in room.get("spectators", [])
                }
                if self.username in members:
                    self._enter_room_pane(room)
        elif event == "game.started":
            game_name = str(data.get("game", "Splendor"))
            await self._mount_game_widget(game_name, int(data.get("turn_timeout_sec") or 0))
            self._log(f"[bold green]=== {escape(game_name)} Match Started! ===[/]")
        elif event == "game.state":
            view = data.get("view")
            if not isinstance(view, dict):
                return
            game_name = str(data.get("game") or view.get("game") or "Splendor")
            if self.game_widget is None:
                await self._mount_game_widget(game_name, int(data.get("turn_timeout_sec") or 0))
            is_seated = any(p.get("name") == self.username for p in (view.get("players") or []))
            if not is_seated:
                rid = self.current_room["room_id"] if self.current_room else "?"
                self.query_one("#game-top-title", Static).update(
                    f"Room #{rid} — {game_name} [cyan]\\[SPECTATING][/]"
                )
            self.query_one("#btn-leave-game", Button).label = "Leave / Forfeit" if is_seated else "Leave Watch"
            for ev in data.get("events") or []:
                if isinstance(ev, dict) and ev.get("message"):
                    self._log(f"• {escape(str(ev['message']))}")
            if self.game_widget is not None:
                self.game_widget.update_game_view(view, self.username)
        elif event == "game.timer_warning":
            self._log(f"[bold yellow]\\[Timer] {data.get('seconds_left', 10)}s remaining on your turn![/]")
        elif event == "game.ended":
            summary = (data.get("result") or {}).get("summary", "Match ended.")
            self._log(f"[bold gold1]\\[Match Ended] {escape(str(summary))}[/]")
            self.active_game = self.game_widget = None
        elif event == "chat.message":
            scope = escape(str(data.get("scope", "chat")))
            sender = escape(str(data.get("from", "?")))
            msg = escape(str(data.get("message", "")))
            if data.get("scope") == "whisper":
                self._log(f"[magenta]\\[Whisper {sender} -> {escape(str(data.get('to', '')))}][/] {msg}")
            else:
                self._log(f"[cyan]\\[{scope}] {sender}:[/] {msg}")
        elif event == "connection.lost":
            self._log(f"[bold red]\\[Disconnected] {escape(str(data.get('reason', 'Disconnected')))}[/]")


def run_tui(host: str, port: int, username: str) -> int:
    return int(BoardGameTUIApp(host=host, port=port, username=username).run() or 0)
