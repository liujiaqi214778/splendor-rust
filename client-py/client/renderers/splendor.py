"""ANSI terminal renderer and CLI command translator for Splendor."""

from typing import Any, Dict, List, Optional, Sequence

from .base import CommandParseError, GameRenderer, RENDERER_REGISTRY, box_divider, box_line, pad_right

# Color order: 0=White, 1=Blue, 2=Green, 3=Red, 4=Black, 5=Gold(Yellow)
_BADGES = (
    "\033[1;30;47m W \033[0m",
    "\033[1;37;44m U \033[0m",
    "\033[1;30;42m G \033[0m",
    "\033[1;37;41m R \033[0m",
    "\033[1;37;100m B \033[0m",
    "\033[1;30;43m Y \033[0m",
)

_TEXT_TAGS = (
    "\033[1;37mW\033[0m",
    "\033[1;34mU\033[0m",
    "\033[1;32mG\033[0m",
    "\033[1;31mR\033[0m",
    "\033[1;90mB\033[0m",
    "\033[1;33mY\033[0m",
)

_TIER_LABELS = {
    3: "\033[35;1mTier 3 (***)\033[0m",
    2: "\033[33;1mTier 2 ( **)\033[0m",
    1: "\033[32;1mTier 1 (  *)\033[0m",
}


def _format_costs(cost: Sequence[int]) -> str:
    return " ".join(f"{amt}{_TEXT_TAGS[i]}" for i, amt in enumerate(cost) if amt > 0) or "0"


@RENDERER_REGISTRY.register
class SplendorRenderer(GameRenderer):
    """Renders Splendor game views and parses Splendor CLI commands."""

    game_name = "Splendor"
    WIDTH = 92

    def render_board(self, view: Dict[str, Any], viewer_name: str) -> str:
        w = self.WIDTH
        current = view.get("current_player") or "-"
        phase = view.get("phase", "MAIN")
        is_over = bool(view.get("is_over"))
        players = view.get("players") or []
        is_seated = any(p.get("name") == viewer_name for p in players)

        final_flag = " \033[31;1m[FINAL ROUND]\033[0m" if view.get("final_round") else ""
        if not is_seated and not is_over:
            turn_banner = f"\033[36;1mSPECTATING\033[0m | Turn: {current}"
        elif current == viewer_name and not is_over:
            turn_banner = "\033[32;1mYOUR TURN\033[0m"
        else:
            turn_banner = f"Turn: {current}"

        lines: List[str] = [
            box_divider(w, "="),
            box_line(
                f"\033[1mSPLENDOR\033[0m | Round {view.get('round', 1)}{final_flag} | "
                f"Goal: {view.get('winning_score', 15)}pt | Phase: {phase} | {turn_banner}",
                w,
            ),
            box_divider(w, "-"),
        ]

        # Nobles (3 per row)
        nobles = view.get("nobles") or []
        if not nobles:
            lines.append(box_line("Nobles: (none remaining)", w))
        else:
            cells = [
                pad_right(f"#{i} [{n['points']}pt: {_format_costs(n['cost'])}]", 24)
                for i, n in enumerate(nobles, 1)
            ]
            for start in range(0, len(cells), 3):
                prefix = "Nobles:  " if start == 0 else "         "
                lines.append(box_line(prefix + " ".join(cells[start : start + 3]), w))

        # Bank
        bank = view.get("bank") or {"gems": [0] * 5, "gold": 0}
        gems = list(bank.get("gems", [0] * 5)) + [int(bank.get("gold", 0))]
        lines += [
            box_divider(w, "-"),
            box_line("Bank:    " + "   ".join(f"{_BADGES[i]} x{gems[i]}" for i in range(6)), w),
            box_divider(w, "-"),
        ]

        # Development card tiers (3 -> 1)
        board = view.get("board") or {}
        deck_counts = view.get("deck_counts") or {}
        for tier in (3, 2, 1):
            cards = board.get(str(tier)) or []
            rem = deck_counts.get(str(tier), 0)
            top_cells, bot_cells = [], []
            for slot in range(4):
                if slot < len(cards):
                    c = cards[slot]
                    hdr = f"#{slot + 1} {_BADGES[c['bonus']]} {c['points']}pt"
                    cst = _format_costs(c["cost"])
                else:
                    hdr, cst = f"#{slot + 1} (empty)", "-"
                top_cells.append(pad_right(hdr, 17))
                bot_cells.append(pad_right("  " + cst, 17))
            lines += [
                box_line(pad_right(_TIER_LABELS[tier], 14) + " " + " ".join(top_cells), w),
                box_line(pad_right(f"Deck: {rem:>2} left", 14) + " " + " ".join(bot_cells), w),
                box_divider(w, "-"),
            ]

        # Players
        hdr_cols = "  ".join(pad_right(_BADGES[i], 6) for i in range(6))
        lines.append(box_line(pad_right("Player (gem+card)", 19) + hdr_cols + "  Tokens  Score", w))
        for p in players:
            marker = "\033[32;1m>\033[0m" if p["name"] == current and not is_over else " "
            you = "*" if p["name"] == viewer_name else ""
            label = pad_right(f"{marker}{p['name']}{you}", 19)
            cells = [pad_right(f"{p['gems'][i]}+{p['bonuses'][i]}", 6) for i in range(5)]
            cells.append(pad_right(f"{p['gold']}+0", 6))
            lines.append(
                box_line(
                    f"{label}{'  '.join(cells)}  {p['total_tokens']:>2}/10   "
                    f"{p['score']:>2}pt ({p['purchased_count']}c)",
                    w,
                )
            )
            for r_idx, r in enumerate(p.get("reserved") or [], 1):
                if r.get("hidden"):
                    desc = f"R{r_idx}: [Blind Tier-{r['tier']}]"
                else:
                    tag = " (blind)" if r.get("blind") else ""
                    desc = f"R{r_idx}: [T{r['tier']} {_TEXT_TAGS[r['bonus']]} {r['points']}pt | cost: {_format_costs(r['cost'])}{tag}]"
                lines.append(box_line("   Reserved " + desc, w))

        # End-of-game or sub-phase hint
        if is_over and view.get("result"):
            lines += [
                box_divider(w, "="),
                box_line(f"\033[33;1m{view['result'].get('summary', 'Game Over')}\033[0m", w),
            ]
        elif current == viewer_name:
            if phase == "DISCARD_GEMS":
                lines.append(
                    box_line(
                        f"\033[33;1mAction Required:\033[0m Discard {view.get('excess_gems')} "
                        "excess gem(s) -> e.g. 'discard r u'",
                        w,
                    )
                )
            elif phase == "CHOOSE_NOBLE":
                choices = [str(i) for i in view.get("eligible_nobles", [])]
                first = choices[0] if choices else "1"
                lines.append(
                    box_line(
                        f"\033[33;1mAction Required:\033[0m Choose visiting noble ({', '.join(choices)}) -> e.g. 'noble {first}'",
                        w,
                    )
                )

        lines.append(box_divider(w, "="))
        return "\n".join(lines)

    def parse_command(self, tokens: List[str], view: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not tokens:
            raise CommandParseError("Empty game command. Type 'help' for instructions.")

        cmd, args = tokens[0].lower(), tokens[1:]
        if cmd in ("take", "t"):
            if not args:
                raise CommandParseError("Usage: take <c1> [c2] [c3]  (colors: w u g r b)")
            return {"type": "take_gems", "colors": args}
        if cmd in ("buy", "b"):
            if len(args) != 2:
                raise CommandParseError("Usage: buy <tier 1-3> <slot 1-4>")
            return {"type": "buy_board", "tier": self._to_int(args[0], "tier"), "slot": self._to_int(args[1], "slot")}
        if cmd in ("reserve", "res", "u"):
            if len(args) not in (1, 2):
                raise CommandParseError("Usage: reserve <tier 1-3> [slot 1-4]  (omit slot to blind-draw from deck)")
            slot = self._to_int(args[1], "slot") if len(args) == 2 else None
            return {"type": "reserve", "tier": self._to_int(args[0], "tier"), "slot": slot}
        if cmd in ("redeem", "r"):
            if len(args) > 1:
                raise CommandParseError("Usage: redeem [reserved_index 1-3]")
            return {"type": "buy_reserved", "index": self._to_int(args[0], "index") if args else 1}
        if cmd in ("discard", "d"):
            if not args:
                raise CommandParseError("Usage: discard <c1> [c2...]  (colors: w u g r b y)")
            return {"type": "discard_gems", "colors": args}
        if cmd in ("noble", "n"):
            if len(args) != 1:
                raise CommandParseError("Usage: noble <noble_number>")
            return {"type": "choose_noble", "index": self._to_int(args[0], "noble_number")}
        if cmd in ("pass", "p"):
            return {"type": "pass"}
        raise CommandParseError(f"Unknown game command '{cmd}'. Type 'help' to see Splendor commands.")

    def help_text(self) -> str:
        return "\n".join(
            [
                "Splendor Commands (Colors: w=White, u=Blue, g=Green, r=Red, b=Black, y=Gold):",
                "  take <c1> <c2> <c3>   (or 't') Take 3 distinct gems, e.g. 'take r u g'",
                "  take <c> <c>          (or 't') Take 2 identical gems (needs >=4 in bank), e.g. 'take r r'",
                "  buy <tier> <slot>     (or 'b') Buy face-up card (tier 1-3, slot 1-4), e.g. 'buy 1 2'",
                "  reserve <tier> [slot] (or 'u') Reserve face-up card or omit slot to blind-draw + 1 Gold",
                "  redeem [1-3]          (or 'r') Buy one of your reserved cards, e.g. 'redeem 1'",
                "  discard <c1> [c2...]  (or 'd') Discard excess tokens down to 10",
                "  noble <index>         (or 'n') Pick a noble when qualifying for more than one",
                "  pass                  (or 'p') Pass your turn",
                "  board                          Re-display the current game board",
                "  chat <msg>                     Send chat message to room",
                "  leave / quit                   Forfeit and leave the current game",
            ]
        )

    @staticmethod
    def _to_int(raw: str, name: str) -> int:
        try:
            return int(raw)
        except ValueError as exc:
            raise CommandParseError(f"'{name}' must be an integer, got '{raw}'") from exc
