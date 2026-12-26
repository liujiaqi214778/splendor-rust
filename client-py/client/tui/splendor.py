"""Interactive Textual board widget for Splendor (keyboard + mouse clickable)."""

from typing import Any, Dict, List, Optional, Sequence

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.markup import escape
from textual.widgets import Button, Static

from .base import GameActionRequested, GameTUIWidget, TUI_GAME_REGISTRY

_CODES = ("W", "U", "G", "R", "B", "Y")
_LOWER = ("w", "u", "g", "r", "b", "y")
_RICH_TAGS = (
    "[bold black on white] W [/]",
    "[bold white on blue] U [/]",
    "[bold black on green] G [/]",
    "[bold white on red] R [/]",
    "[bold white on grey23] B [/]",
    "[bold black on gold1] Y [/]",
)
_RICH_INLINE = (
    "[bold white]W[/]",
    "[bold dodger_blue1]U[/]",
    "[bold green]G[/]",
    "[bold red]R[/]",
    "[bold grey70]B[/]",
    "[bold gold1]Y[/]",
)


def _rich_costs(cost: Sequence[int]) -> str:
    return " ".join(f"{amt}{_RICH_INLINE[i]}" for i, amt in enumerate(cost) if amt > 0) or "0"


@TUI_GAME_REGISTRY.register
class SplendorTUIView(GameTUIWidget):
    """Interactive Splendor board supporting gem staging, card buy/reserve, and sub-phases."""

    game_name = "Splendor"

    DEFAULT_CSS = """
    SplendorTUIView { height: 1fr; padding: 0 1; }
    #spl-banner { background: $panel; padding: 0 1; margin-bottom: 1; text-style: bold; }
    #spl-subphase-bar {
        height: auto; background: $warning 20%; border: tall $warning;
        padding: 0 1; margin-bottom: 1; align: left middle;
    }
    #spl-subphase-bar Button { min-width: 10; margin-right: 1; }
    #spl-nobles-bar { padding: 0 1; margin-bottom: 1; background: $surface; }
    #spl-bank-row, #spl-reserved-row { height: auto; margin-bottom: 1; align: left middle; }
    #spl-bank-row Button { min-width: 11; margin-right: 1; }
    #spl-reserved-row Button { min-width: 18; margin-right: 1; }
    #lbl-gold-bank { width: auto; padding: 0 1; content-align: center middle; }
    .tier-row { height: auto; margin-bottom: 1; }
    .card-box {
        width: 1fr; height: auto; border: round $primary-background-lighten-2;
        padding: 0 1; margin-right: 1;
    }
    .deck-box { width: 16; border: dashed $secondary; }
    .card-actions { height: auto; margin-top: 0; }
    .card-actions Button { min-width: 6; width: 1fr; margin-right: 1; }
    #spl-players-table { background: $surface; border: solid $panel; padding: 0 1; margin-bottom: 1; }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._staged_gems: List[int] = []
        self._latest_view: Dict[str, Any] = {}
        self._viewer_name: str = ""

    def compose(self) -> ComposeResult:
        yield Static("Waiting for Splendor game state...", id="spl-banner")

        with Horizontal(id="spl-subphase-bar"):
            yield Static("", id="spl-subphase-hint")
            for c_idx in range(6):
                yield Button(f"Drop {_CODES[c_idx]}", id=f"btn-discard-{c_idx}", variant="warning")
            for n_idx in range(1, 6):
                yield Button(f"Noble #{n_idx}", id=f"btn-noble-{n_idx}", variant="success")

        yield Static("", id="spl-nobles-bar")

        with Horizontal(id="spl-bank-row"):
            for c_idx in range(5):
                yield Button(f"{_CODES[c_idx]}:0", id=f"btn-gem-{c_idx}")
            yield Static("Y:0", id="lbl-gold-bank")
            yield Button("Take", id="btn-take-confirm", variant="primary")
            yield Button("Clear", id="btn-take-clear")
            yield Button("Pass", id="btn-pass")

        for tier in (3, 2, 1):
            with Horizontal(classes="tier-row"):
                with Vertical(classes="card-box deck-box"):
                    yield Static(f"Tier {tier}\n0 left", id=f"lbl-deck-{tier}")
                    yield Button("Blind Rsv", id=f"btn-blind-{tier}")
                for slot in range(1, 5):
                    with Vertical(classes="card-box"):
                        yield Static("", id=f"lbl-card-{tier}-{slot}")
                        with Horizontal(classes="card-actions"):
                            yield Button("Buy", id=f"btn-buy-{tier}-{slot}", variant="success")
                            yield Button("Rsv", id=f"btn-res-{tier}-{slot}")

        yield Static("", id="spl-players-table")

        with Horizontal(id="spl-reserved-row"):
            yield Static("Your Reserved: ", id="lbl-reserved-title")
            for r_idx in range(1, 4):
                yield Button(f"R{r_idx} (empty)", id=f"btn-redeem-{r_idx}", variant="primary")

    def on_mount(self) -> None:
        if self._latest_view:
            self._apply_view_to_dom()

    def update_game_view(self, view: Dict[str, Any], viewer_name: str) -> None:
        self._latest_view = view
        self._viewer_name = viewer_name
        if self.is_mounted:
            self._apply_view_to_dom()

    def _is_main_turn(self, view: Dict[str, Any]) -> bool:
        return (
            view.get("current_player") == self._viewer_name
            and not view.get("is_over")
            and view.get("phase", "MAIN") == "MAIN"
        )

    def _apply_view_to_dom(self) -> None:
        view = self._latest_view
        is_over = bool(view.get("is_over"))
        current = view.get("current_player") or "-"
        phase = str(view.get("phase", "MAIN"))
        is_my_turn = (current == self._viewer_name) and not is_over
        main_turn = is_my_turn and phase == "MAIN"
        if not main_turn:
            self._staged_gems.clear()

        # 1. Banner
        final_tag = " [bold red]\\[FINAL ROUND][/]" if view.get("final_round") else ""
        if is_over and view.get("result"):
            status_tag = f"[bold gold1]{escape(str(view['result'].get('summary', 'Game Over')))}[/]"
        elif is_my_turn:
            status_tag = "[bold green]YOUR TURN[/]"
        else:
            status_tag = f"Turn: [bold]{escape(str(current))}[/]"
        self.query_one("#spl-banner", Static).update(
            f"SPLENDOR  |  Round {view.get('round', 1)}{final_tag}  |  "
            f"Goal: {view.get('winning_score', 15)}pt  |  Phase: {phase}  |  {status_tag}"
        )

        my_player = next((p for p in (view.get("players") or []) if p["name"] == self._viewer_name), None)

        # 2. Sub-phase bar, Nobles, Bank, Market, Players
        self._render_subphase(view, phase, is_over, is_my_turn, my_player)
        nobles = view.get("nobles") or []
        nobles_txt = (
            "   ".join(f"[bold]#{i}[/] [gold1]{n['points']}pt[/]({_rich_costs(n['cost'])})" for i, n in enumerate(nobles, 1))
            if nobles
            else "(none remaining)"
        )
        self.query_one("#spl-nobles-bar", Static).update("Nobles:  " + nobles_txt)
        self._refresh_bank_controls(view, main_turn)
        self._render_market(view, main_turn, my_player)
        self._render_players(view, current, is_over, main_turn, my_player)

    def _render_subphase(
        self,
        view: Dict[str, Any],
        phase: str,
        is_over: bool,
        is_my_turn: bool,
        my_player: Optional[Dict[str, Any]],
    ) -> None:
        sub_bar = self.query_one("#spl-subphase-bar", Horizontal)
        active = phase in ("DISCARD_GEMS", "CHOOSE_NOBLE") and not is_over
        sub_bar.display = active
        if not active:
            return

        hint = (
            f"[bold yellow]Discard {view.get('excess_gems', 0)} token(s): [/]"
            if phase == "DISCARD_GEMS"
            else "[bold green]Choose visiting Noble: [/]"
        )
        self.query_one("#spl-subphase-hint", Static).update(hint)

        for c_idx in range(6):
            btn = self.query_one(f"#btn-discard-{c_idx}", Button)
            btn.display = phase == "DISCARD_GEMS"
            held = (my_player["gold"] if c_idx == 5 else my_player["gems"][c_idx]) if my_player else 0
            btn.label = f"Drop {_CODES[c_idx]} ({held})"
            btn.disabled = not (is_my_turn and held > 0)

        eligible = set(view.get("eligible_nobles") or [])
        for n_idx in range(1, 6):
            btn = self.query_one(f"#btn-noble-{n_idx}", Button)
            btn.display = (phase == "CHOOSE_NOBLE") and (n_idx in eligible)
            btn.disabled = not is_my_turn

    def _render_market(
        self,
        view: Dict[str, Any],
        main_turn: bool,
        my_player: Optional[Dict[str, Any]],
    ) -> None:
        board, decks = view.get("board") or {}, view.get("deck_counts") or {}
        can_rsv = bool(my_player and len(my_player.get("reserved", [])) < 3)
        for tier in (3, 2, 1):
            rem = int(decks.get(str(tier), 0))
            self.query_one(f"#lbl-deck-{tier}", Static).update(f"[bold]Tier {tier}[/]\nDeck: {rem}")
            self.query_one(f"#btn-blind-{tier}", Button).disabled = not (main_turn and rem > 0 and can_rsv)

            cards = board.get(str(tier)) or []
            for slot in range(1, 5):
                lbl = self.query_one(f"#lbl-card-{tier}-{slot}", Static)
                buy_btn = self.query_one(f"#btn-buy-{tier}-{slot}", Button)
                res_btn = self.query_one(f"#btn-res-{tier}-{slot}", Button)
                if slot <= len(cards):
                    c = cards[slot - 1]
                    lbl.update(f"#{slot} {_RICH_TAGS[c['bonus']]} [bold]{c['points']}pt[/]\nCost: {_rich_costs(c['cost'])}")
                    buy_btn.disabled = not main_turn
                    res_btn.disabled = not (main_turn and can_rsv)
                else:
                    lbl.update(f"#{slot} [dim](empty)[/]\n-")
                    buy_btn.disabled = res_btn.disabled = True

    def _render_players(
        self,
        view: Dict[str, Any],
        current: str,
        is_over: bool,
        main_turn: bool,
        my_player: Optional[Dict[str, Any]],
    ) -> None:
        p_lines = ["[bold]Player             W     U     G     R     B     Y    Tokens  Score[/]"]
        for p in view.get("players") or []:
            is_curr = p["name"] == current and not is_over
            name_col = escape(f"{'>' if is_curr else ' '}{p['name']}{'*' if p['name'] == self._viewer_name else ''}".ljust(18))
            cols = "  ".join(f"{p['gems'][i]}+{p['bonuses'][i]}".ljust(4) for i in range(5))
            styled_name = f"[bold green]{name_col}[/]" if is_curr else name_col
            gold_col = f"{p['gold']}+0".ljust(4)
            p_lines.append(
                f"{styled_name} {cols}  {gold_col}  "
                f"{p['total_tokens']:>2}/10   {p['score']:>2}pt ({p['purchased_count']}c)"
            )
            for r_i, r in enumerate(p.get("reserved") or [], 1):
                if r.get("hidden"):
                    p_lines.append(f"   [dim]R{r_i}: \\[Blind Tier-{r['tier']}][/]")
                else:
                    btag = " (blind)" if r.get("blind") else ""
                    p_lines.append(
                        f"   R{r_i}: \\[T{r['tier']} {_RICH_INLINE[r['bonus']]} {r['points']}pt | {_rich_costs(r['cost'])}{btag}]"
                    )
        self.query_one("#spl-players-table", Static).update("\n".join(p_lines))

        my_res = (my_player.get("reserved") or []) if my_player else []
        for r_idx in range(1, 4):
            btn = self.query_one(f"#btn-redeem-{r_idx}", Button)
            if r_idx <= len(my_res):
                r = my_res[r_idx - 1]
                btn.label = f"Redeem R{r_idx} (T{r['tier']} {_CODES[r['bonus']]} {r['points']}pt)"
                btn.disabled = not main_turn
            else:
                btn.label = f"R{r_idx} (empty)"
                btn.disabled = True

    def _refresh_bank_controls(self, view: Dict[str, Any], main_turn: bool) -> None:
        bank = view.get("bank") or {"gems": [0] * 5, "gold": 0}
        gems = bank.get("gems") or [0] * 5
        for c_idx in range(5):
            picked = self._staged_gems.count(c_idx)
            btn = self.query_one(f"#btn-gem-{c_idx}", Button)
            btn.label = f"{_CODES[c_idx]}:{gems[c_idx]}" + (f" [+{picked}]" if picked else "")
            btn.variant = "warning" if picked else "default"
            btn.disabled = not (main_turn and gems[c_idx] > 0)

        self.query_one("#lbl-gold-bank", Static).update(f"{_RICH_TAGS[5]} x{int(bank.get('gold', 0))}")
        confirm_btn = self.query_one("#btn-take-confirm", Button)
        clear_btn = self.query_one("#btn-take-clear", Button)
        has_staged = bool(self._staged_gems)
        confirm_btn.label = f"Take ({' '.join(_CODES[c] for c in self._staged_gems)})" if has_staged else "Take"
        confirm_btn.disabled = clear_btn.disabled = not (main_turn and has_staged)
        self.query_one("#btn-pass", Button).disabled = not main_turn

    def _toggle_stage_gem(self, c_idx: int) -> None:
        avail = int(((self._latest_view.get("bank") or {}).get("gems") or [0] * 5)[c_idx])
        if avail <= 0:
            return
        if c_idx not in self._staged_gems:
            if len(self._staged_gems) == 2 and self._staged_gems[0] == self._staged_gems[1]:
                self._staged_gems = [c_idx]
            elif len(self._staged_gems) < 3:
                self._staged_gems.append(c_idx)
            else:
                self._staged_gems = [c_idx]
        elif self._staged_gems == [c_idx] and avail >= 4:
            self._staged_gems = [c_idx, c_idx]
        else:
            self._staged_gems = [x for x in self._staged_gems if x != c_idx]
        self._refresh_bank_controls(self._latest_view, self._is_main_turn(self._latest_view))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        action: Optional[Dict[str, Any]] = None

        if bid.startswith("btn-gem-"):
            self._toggle_stage_gem(int(bid.rsplit("-", 1)[1]))
        elif bid == "btn-take-clear":
            self._staged_gems.clear()
            self._refresh_bank_controls(self._latest_view, True)
        elif bid == "btn-take-confirm" and self._staged_gems:
            colors = [_LOWER[c] for c in self._staged_gems]
            self._staged_gems.clear()
            self._refresh_bank_controls(self._latest_view, True)
            action = {"type": "take_gems", "colors": colors}
        elif bid == "btn-pass":
            action = {"type": "pass"}
        elif bid.startswith(("btn-buy-", "btn-res-")):
            _, kind, tier_s, slot_s = bid.split("-")
            action = {
                "type": "buy_board" if kind == "buy" else "reserve",
                "tier": int(tier_s),
                "slot": int(slot_s),
            }
        elif bid.startswith("btn-blind-"):
            action = {"type": "reserve", "tier": int(bid.rsplit("-", 1)[1]), "slot": None}
        elif bid.startswith("btn-redeem-"):
            action = {"type": "buy_reserved", "index": int(bid.rsplit("-", 1)[1])}
        elif bid.startswith("btn-discard-"):
            action = {"type": "discard_gems", "colors": [_LOWER[int(bid.rsplit("-", 1)[1])]]}
        elif bid.startswith("btn-noble-"):
            action = {"type": "choose_noble", "index": int(bid.rsplit("-", 1)[1])}
        else:
            return

        if action is not None:
            self.post_message(GameActionRequested(action))
        event.stop()
