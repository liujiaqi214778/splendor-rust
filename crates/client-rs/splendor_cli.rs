//! Splendor-specific CLI board renderer, command parser, and command help.

use serde_json::{Value, json};

use crate::render::{box_divider, box_line, json_slice, pad_right};

const BADGES: [&str; 6] = [
    "\x1b[1;30;47m W \x1b[0m",
    "\x1b[1;37;44m U \x1b[0m",
    "\x1b[1;30;42m G \x1b[0m",
    "\x1b[1;37;41m R \x1b[0m",
    "\x1b[1;37;100m B \x1b[0m",
    "\x1b[1;30;43m Y \x1b[0m",
];

const TEXT_TAGS: [&str; 6] = [
    "\x1b[1;37mW\x1b[0m",
    "\x1b[1;34mU\x1b[0m",
    "\x1b[1;32mG\x1b[0m",
    "\x1b[1;31mR\x1b[0m",
    "\x1b[1;90mB\x1b[0m",
    "\x1b[1;33mY\x1b[0m",
];

fn format_costs(cost_val: &Value) -> String {
    let parts: Vec<String> = json_slice(cost_val)
        .iter()
        .take(5)
        .enumerate()
        .filter_map(|(i, v)| v.as_u64().filter(|&a| a > 0).map(|a| format!("{a}{}", TEXT_TAGS[i])))
        .collect();
    if parts.is_empty() { "0".to_string() } else { parts.join(" ") }
}

pub fn render_board(view: &Value, viewer: &str) -> String {
    let w = 92;
    let round_no = view["round"].as_u64().unwrap_or(1);
    let goal = view["winning_score"].as_u64().unwrap_or(15);
    let final_flag = if view["final_round"].as_bool().unwrap_or(false) {
        " \x1b[31;1m[FINAL ROUND]\x1b[0m"
    } else {
        ""
    };
    let current = view["current_player"].as_str().unwrap_or("-");
    let phase = view["phase"].as_str().unwrap_or("MAIN");
    let is_over = view["is_over"].as_bool().unwrap_or(false);
    let players = json_slice(&view["players"]);
    let is_seated = players.iter().any(|p| p["name"].as_str() == Some(viewer));
    let turn_banner = if !is_seated {
        format!("\x1b[36;1mSPECTATING\x1b[0m | Turn: {current}")
    } else if current == viewer && !is_over {
        "\x1b[32;1mYOUR TURN\x1b[0m".to_string()
    } else {
        format!("Turn: {current}")
    };

    let mut lines = vec![
        box_divider(w, '='),
        box_line(
            &format!("\x1b[1mSPLENDOR\x1b[0m | Round {round_no}{final_flag} | Goal: {goal}pt | Phase: {phase} | {turn_banner}"),
            w,
        ),
        box_divider(w, '-'),
    ];

    // Nobles (max 3 per row)
    let nobles = json_slice(&view["nobles"]);
    if nobles.is_empty() {
        lines.push(box_line("Nobles: (none remaining)", w));
    } else {
        let cells: Vec<String> = nobles
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let pts = n["points"].as_u64().unwrap_or(3);
                pad_right(&format!("#{} [{pts}pt: {}]", i + 1, format_costs(&n["cost"])), 24)
            })
            .collect();
        for (idx, chunk) in cells.chunks(3).enumerate() {
            let prefix = if idx == 0 { "Nobles:  " } else { "         " };
            lines.push(box_line(&format!("{prefix}{}", chunk.join(" ")), w));
        }
    }

    // Bank
    let bank_parts: Vec<String> = (0..6)
        .map(|i| {
            let qty = if i < 5 {
                view["bank"]["gems"][i].as_u64().unwrap_or(0)
            } else {
                view["bank"]["gold"].as_u64().unwrap_or(0)
            };
            format!("{} x{qty}", BADGES[i])
        })
        .collect();
    lines.push(box_divider(w, '-'));
    lines.push(box_line(&format!("Bank:    {}", bank_parts.join("   ")), w));
    lines.push(box_divider(w, '-'));

    // Tiers 3 -> 1
    for (tier, tlabel) in [
        (3, "\x1b[35;1mTier 3 (***)\x1b[0m"),
        (2, "\x1b[33;1mTier 2 ( **)\x1b[0m"),
        (1, "\x1b[32;1mTier 1 (  *)\x1b[0m"),
    ] {
        let tkey = tier.to_string();
        let cards = json_slice(&view["board"][&tkey]);
        let rem = view["deck_counts"][&tkey].as_u64().unwrap_or(0);
        let (mut top_cells, mut bot_cells) = (Vec::with_capacity(4), Vec::with_capacity(4));
        for slot in 0..4 {
            if let Some(c) = cards.get(slot) {
                let bonus = (c["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                let pts = c["points"].as_u64().unwrap_or(0);
                top_cells.push(pad_right(&format!("#{} {} {pts}pt", slot + 1, BADGES[bonus]), 17));
                bot_cells.push(pad_right(&format!("  {}", format_costs(&c["cost"])), 17));
            } else {
                top_cells.push(pad_right(&format!("#{} (empty)", slot + 1), 17));
                bot_cells.push(pad_right("  -", 17));
            }
        }
        lines.push(box_line(&format!("{} {}", pad_right(tlabel, 14), top_cells.join(" ")), w));
        lines.push(box_line(
            &format!("{} {}", pad_right(&format!("Deck: {rem:>2} left"), 14), bot_cells.join(" ")),
            w,
        ));
        lines.push(box_divider(w, '-'));
    }

    // Players
    let hdr_cols: Vec<String> = (0..6).map(|i| pad_right(BADGES[i], 6)).collect();
    lines.push(box_line(
        &format!("{}{}  Tokens  Score", pad_right("Player (gem+card)", 19), hdr_cols.join("  ")),
        w,
    ));

    for p in players {
        let pname = p["name"].as_str().unwrap_or("?");
        let marker = if pname == current && !is_over { "\x1b[32;1m>\x1b[0m" } else { " " };
        let you = if pname == viewer { "*" } else { "" };
        let label = pad_right(&format!("{marker}{pname}{you}"), 19);

        let mut cells: Vec<String> = (0..5)
            .map(|c| {
                let g = p["gems"][c].as_u64().unwrap_or(0);
                let b = p["bonuses"][c].as_u64().unwrap_or(0);
                pad_right(&format!("{g}+{b}"), 6)
            })
            .collect();
        cells.push(pad_right(&format!("{}+0", p["gold"].as_u64().unwrap_or(0)), 6));

        let tok = p["total_tokens"].as_u64().unwrap_or(0);
        let sc = p["score"].as_u64().unwrap_or(0);
        let pc = p["purchased_count"].as_u64().unwrap_or(0);
        lines.push(box_line(
            &format!("{label}{}  {tok:>2}/10   {sc:>2}pt ({pc}c)", cells.join("  ")),
            w,
        ));

        for (r_i, r) in json_slice(&p["reserved"]).iter().enumerate() {
            let desc = if r["hidden"].as_bool().unwrap_or(false) {
                format!("R{}: [Blind Tier-{}]", r_i + 1, r["tier"].as_u64().unwrap_or(1))
            } else {
                let t = r["tier"].as_u64().unwrap_or(1);
                let b = (r["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                let pts = r["points"].as_u64().unwrap_or(0);
                let btag = if r["blind"].as_bool().unwrap_or(false) { " (blind)" } else { "" };
                format!("R{}: [T{t} {} {pts}pt | cost: {}{btag}]", r_i + 1, TEXT_TAGS[b], format_costs(&r["cost"]))
            };
            lines.push(box_line(&format!("   Reserved {desc}"), w));
        }
    }

    if is_over {
        if let Some(summary) = view["result"]["summary"].as_str() {
            lines.push(box_divider(w, '='));
            lines.push(box_line(&format!("\x1b[33;1m{summary}\x1b[0m"), w));
        }
    } else if current == viewer {
        match phase {
            "DISCARD_GEMS" => {
                let ex = view["excess_gems"].as_u64().unwrap_or(1);
                lines.push(box_line(
                    &format!("\x1b[33;1mAction Required:\x1b[0m Discard {ex} excess gem(s) -> e.g. 'discard r u'"),
                    w,
                ));
            }
            "CHOOSE_NOBLE" => {
                let choices: Vec<String> = json_slice(&view["eligible_nobles"])
                    .iter()
                    .filter_map(|v| v.as_u64().map(|n| n.to_string()))
                    .collect();
                lines.push(box_line(
                    &format!(
                        "\x1b[33;1mAction Required:\x1b[0m Choose visiting noble ({}) -> e.g. 'noble {}'",
                        choices.join(", "),
                        choices.first().map(String::as_str).unwrap_or("1")
                    ),
                    w,
                ));
            }
            _ => {}
        }
    }

    lines.push(box_divider(w, '='));
    lines.join("\n")
}

fn parse_u32(raw: &str, name: &str) -> Result<u32, String> {
    raw.parse()
        .map_err(|_| format!("'{name}' must be an integer, got '{raw}'"))
}

pub fn parse_command(tokens: &[&str]) -> Result<Value, String> {
    if tokens.is_empty() {
        return Err("Empty command. Type 'help' for instructions.".to_string());
    }
    let cmd = tokens[0].to_lowercase();
    let args = &tokens[1..];

    match cmd.as_str() {
        "take" | "t" if !args.is_empty() => Ok(json!({ "type": "take_gems", "colors": args })),
        "take" | "t" => Err("Usage: take <c1> [c2] [c3]  (colors: w u g r b)".to_string()),
        "buy" | "b" if args.len() == 2 => Ok(json!({
            "type": "buy_board",
            "tier": parse_u32(args[0], "tier")?,
            "slot": parse_u32(args[1], "slot")?,
        })),
        "buy" | "b" => Err("Usage: buy <tier 1-3> <slot 1-4>".to_string()),
        "reserve" | "res" | "u" if (1..=2).contains(&args.len()) => Ok(json!({
            "type": "reserve",
            "tier": parse_u32(args[0], "tier")?,
            "slot": args.get(1).map(|s| parse_u32(s, "slot")).transpose()?,
        })),
        "reserve" | "res" | "u" => Err("Usage: reserve <tier 1-3> [slot 1-4]".to_string()),
        "redeem" | "r" if args.len() <= 1 => {
            let idx = args.first().map(|s| parse_u32(s, "index")).transpose()?.unwrap_or(1);
            Ok(json!({ "type": "buy_reserved", "index": idx }))
        }
        "redeem" | "r" => Err("Usage: redeem [reserved_index 1-3]".to_string()),
        "discard" | "d" if !args.is_empty() => Ok(json!({ "type": "discard_gems", "colors": args })),
        "discard" | "d" => Err("Usage: discard <c1> [c2...]  (colors: w u g r b y)".to_string()),
        "noble" | "n" if args.len() == 1 => {
            Ok(json!({ "type": "choose_noble", "index": parse_u32(args[0], "noble_number")? }))
        }
        "noble" | "n" => Err("Usage: noble <noble_number>".to_string()),
        "pass" | "p" => Ok(json!({ "type": "pass" })),
        _ => Err(format!("Unknown game command '{cmd}'. Type 'help' to see Splendor commands.")),
    }
}

pub fn help() -> &'static str {
    "Splendor Commands (Colors: w=White, u=Blue, g=Green, r=Red, b=Black, y=Gold):\n\
  take <c1> <c2> <c3>   (or 't') Take 3 distinct gems, e.g. 'take r u g'\n\
  take <c> <c>          (or 't') Take 2 identical gems (needs >=4 in bank), e.g. 'take r r'\n\
  buy <tier> <slot>     (or 'b') Buy face-up card (tier 1-3, slot 1-4), e.g. 'buy 1 2'\n\
  reserve <tier> [slot] (or 'u') Reserve face-up card or omit slot to blind-draw + 1 Gold\n\
  redeem [1-3]          (or 'r') Buy one of your reserved cards, e.g. 'redeem 1'\n\
  discard <c1> [c2...]  (or 'd') Discard excess tokens down to 10\n\
  noble <index>         (or 'n') Pick a noble when qualifying for more than one\n\
  pass                  (or 'p') Pass your turn\n\
  auto <id|name|off>             Delegate your turns to a bot ('auto list', 'auto 0', 'auto off')\n\
  board                          Re-display the current game board\n\
  chat <msg>                     Send chat message to room\n\
  leave / quit                   Forfeit and leave the current game"
}

pub fn command_help(cmd: &str) -> Option<&'static str> {
    match cmd.to_lowercase().as_str() {
        "take" | "t" => Some(
            "Usage: take <c1> <c2> <c3> | take <c> <c>\n  Take 3 distinct gems or 2 identical gems (needs >=4 in bank). Colors: w u g r b.",
        ),
        "buy" | "b" => Some(
            "Usage: buy <tier 1-3> <slot 1-4>\n  Purchase a face-up development card using gems, permanent bonuses, and gold.",
        ),
        "reserve" | "res" | "u" => Some(
            "Usage: reserve <tier 1-3> [slot 1-4]\n  Reserve a face-up card (or omit slot to blind-draw from deck) and gain 1 Gold (Y).",
        ),
        "redeem" | "r" => Some(
            "Usage: redeem [1-3]\n  Purchase one of your reserved cards (default index: 1).",
        ),
        "discard" | "d" => Some(
            "Usage: discard <c1> [c2...]\n  Discard excess tokens down to 10 during DISCARD_GEMS phase. Colors: w u g r b y.",
        ),
        "noble" | "n" => Some(
            "Usage: noble <index>\n  Choose which visiting noble to claim during CHOOSE_NOBLE phase.",
        ),
        "pass" | "p" => Some("Usage: pass\n  Pass your turn without taking an action."),
        _ => None,
    }
}
