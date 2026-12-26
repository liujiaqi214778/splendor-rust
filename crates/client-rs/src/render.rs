//! ANSI-aligned ASCII renderers for Lobby, Room, and Splendor + command parser.

use serde_json::{Value, json};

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

fn visible_len(s: &str) -> usize {
    let mut len = 0usize;
    let mut in_esc = false;
    for ch in s.chars() {
        if in_esc {
            if ch == 'm' {
                in_esc = false;
            }
        } else if ch == '\x1b' {
            in_esc = true;
        } else {
            len += 1;
        }
    }
    len
}

fn pad_right(s: &str, width: usize) -> String {
    let vlen = visible_len(s);
    if vlen >= width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(width - vlen))
    }
}

fn box_divider(width: usize, ch: char) -> String {
    format!("+{}+", ch.to_string().repeat(width - 2))
}

fn box_line(content: &str, width: usize) -> String {
    format!("| {} |", pad_right(content, width - 4))
}

pub fn format_room_config(cfg: &Value) -> String {
    let Some(map) = cfg.as_object() else {
        return "(default)".to_string();
    };
    if map.is_empty() {
        return "(default)".to_string();
    }
    let parts: Vec<String> = map
        .iter()
        .map(|(k, v)| {
            if k == "turn_timeout" {
                let n = v.as_u64().unwrap_or(0);
                if n == 0 {
                    format!("{k}=Unlimited")
                } else {
                    format!("{k}={n}s")
                }
            } else {
                format!("{k}={v}")
            }
        })
        .collect();
    parts.join(", ")
}

pub fn render_lobby(lobby: &Value, viewer: &str) -> String {
    let w = 88;
    let players = lobby["players"].as_array().cloned().unwrap_or_default();
    let rooms = lobby["rooms"].as_array().cloned().unwrap_or_default();

    let mut lines = vec![
        box_divider(w, '='),
        box_line(
            &format!("ONLINE BOARD GAME LOBBY (Rust CLI)  |  Logged in as: {viewer}"),
            w,
        ),
        box_divider(w, '-'),
        box_line(&format!("Online Players ({}):", players.len()), w),
    ];

    if players.is_empty() {
        lines.push(box_line("  (no players online)", w));
    } else {
        let mut row: Vec<String> = Vec::new();
        for (idx, p) in players.iter().enumerate() {
            let name = p["name"].as_str().unwrap_or("?");
            let status = p["status"].as_str().unwrap_or("?");
            let you = if name == viewer { " *YOU*" } else { "" };
            let rtag = p["room_id"]
                .as_u64()
                .map(|id| format!(" #{id}"))
                .unwrap_or_default();
            let cell = format!("{}. {name}{you} [{status}{rtag}]", idx + 1);
            row.push(pad_right(&cell, (w - 6) / 2));
            if row.len() == 2 {
                lines.push(box_line(&row.join("  "), w));
                row.clear();
            }
        }
        if !row.is_empty() {
            lines.push(box_line(&row[0], w));
        }
    }

    lines.push(box_divider(w, '-'));
    lines.push(box_line(&format!("Game Rooms ({}):", rooms.len()), w));
    if rooms.is_empty() {
        lines.push(box_line("  (no rooms available - use 'create' to open one)", w));
    } else {
        for r in &rooms {
            let rid = r["room_id"].as_u64().unwrap_or(0);
            let game = r["game"].as_str().unwrap_or("?");
            let st = r["status"].as_str().unwrap_or("?");
            let cnt = r["player_count"].as_u64().unwrap_or(0);
            let mx = r["max_players"].as_u64().unwrap_or(0);
            let scnt = r["spectator_count"].as_u64().unwrap_or(0);
            let members: Vec<&str> = r["players"]
                .as_array()
                .map(|arr| arr.iter().filter_map(|p| p["name"].as_str()).collect())
                .unwrap_or_default();
            let spec_suffix = if scnt > 0 {
                format!(" (+{scnt} spec)")
            } else {
                String::new()
            };
            let mem_str = if members.is_empty() {
                format!("(empty){spec_suffix}")
            } else {
                format!("{}{spec_suffix}", members.join(", "))
            };
            lines.push(box_line(
                &format!("  Room #{rid:<2} | {game:<10} | {st:<7} | {cnt}/{mx} | {mem_str}"),
                w,
            ));
        }
    }
    lines.push(box_divider(w, '='));
    lines.join("\n")
}

pub fn render_room_detail(room: &Value) -> String {
    let w = 88;
    let rid = room["room_id"].as_u64().unwrap_or(0);
    let game = room["game"].as_str().unwrap_or("?");
    let st = room["status"].as_str().unwrap_or("?");
    let cnt = room["player_count"].as_u64().unwrap_or(0);
    let scnt = room["spectator_count"].as_u64().unwrap_or(0);
    let mn = room["min_players"].as_u64().unwrap_or(2);
    let mx = room["max_players"].as_u64().unwrap_or(4);
    let cfg_str = format_room_config(&room["config"]);

    let mut lines = vec![
        box_divider(w, '-'),
        box_line(
            &format!(
                "Room #{rid} [{game}] - {st} ({cnt}/{mx} seats, {scnt} spec, min {mn} to start)"
            ),
            w,
        ),
        box_line(
            &format!("Settings: {cfg_str}  (use 'set <key> <val>' before game)"),
            w,
        ),
        box_divider(w, '-'),
    ];

    if let Some(seats) = room["seats"].as_array() {
        for slot in seats {
            let snum = slot["seat"].as_u64().unwrap_or(1);
            if let Some(p) = slot.get("occupant").filter(|v| v.is_object()) {
                let name = p["name"].as_str().unwrap_or("?");
                let badge = if p["ready"].as_bool().unwrap_or(false) {
                    "\x1b[32;1m[READY]\x1b[0m"
                } else {
                    "\x1b[33m[WAITING]\x1b[0m"
                };
                let bot_tag = if p["is_bot"].as_bool().unwrap_or(false) {
                    let model = p["bot_model"].as_str().unwrap_or("bot");
                    format!(" \x1b[36m[BOT: {model}]\x1b[0m")
                } else {
                    String::new()
                };
                lines.push(box_line(
                    &format!("  Seat {snum}: {name:<16} {badge}{bot_tag}"),
                    w,
                ));
            } else {
                lines.push(box_line(
                    &format!("  Seat {snum}: \x1b[90m(empty)          <- type 'cd {snum}' to sit\x1b[0m"),
                    w,
                ));
            }
        }
    } else {
        let players = room["players"].as_array().cloned().unwrap_or_default();
        if players.is_empty() {
            lines.push(box_line("  (no seated players)", w));
        } else {
            for (idx, p) in players.iter().enumerate() {
                let name = p["name"].as_str().unwrap_or("?");
                let badge = if p["ready"].as_bool().unwrap_or(false) {
                    "\x1b[32;1m[READY]\x1b[0m"
                } else {
                    "\x1b[33m[WAITING]\x1b[0m"
                };
                lines.push(box_line(&format!("  Seat {}: {name:<16} {badge}", idx + 1), w));
            }
        }
    }

    let specs: Vec<&str> = room["spectators"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|s| s["name"].as_str()).collect())
        .unwrap_or_default();
    let spec_list = if specs.is_empty() {
        "(none)".to_string()
    } else {
        specs.join(", ")
    };
    lines.push(box_divider(w, '-'));
    lines.push(box_line(
        &format!("Spectators ({}): {spec_list}", specs.len()),
        w,
    ));
    lines.push(box_line(
        &format!("Tip: 'cd 1-{mx}' sit | 'cd 0' spectate | 'cd ..' lobby | 'ready' ready/start"),
        w,
    ));
    lines.push(box_divider(w, '-'));
    lines.join("\n")
}

pub fn render_bot_list(data: &Value) -> String {
    let w = 88;
    let bots = data["bots"].as_array().cloned().unwrap_or_default();

    let mut lines = vec![
        box_divider(w, '-'),
        box_line("Available Bots", w),
        box_divider(w, '-'),
        box_line(&format!("  {:<4} {:<24} {}", "ID", "BOT NAME", "DESCRIPTION"), w),
    ];
    for b in &bots {
        let id = b["id"].as_u64().unwrap_or(0);
        let name = b["name"].as_str().unwrap_or("?");
        let desc = b["description"].as_str().unwrap_or("");
        lines.push(box_line(&format!("  {id:<4} {name:<24} {desc}"), w));
    }
    lines.push(box_divider(w, '-'));
    lines.push(box_line(
        "Use 'bot add <id|name>' inside a waiting room (e.g. 'bot add 0' or 'bot add 1').",
        w,
    ));
    lines.push(box_divider(w, '-'));
    lines.join("\n")
}

fn format_costs(cost_val: &Value) -> String {
    let Some(arr) = cost_val.as_array() else {
        return "0".to_string();
    };
    let parts: Vec<String> = arr
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            let amt = v.as_u64().unwrap_or(0);
            if amt > 0 && i < 5 {
                Some(format!("{amt}{}", TEXT_TAGS[i]))
            } else {
                None
            }
        })
        .collect();
    if parts.is_empty() {
        "0".to_string()
    } else {
        parts.join(" ")
    }
}

pub fn render_splendor_board(view: &Value, viewer: &str) -> String {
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
    let is_seated_viewer = view["players"]
        .as_array()
        .map(|arr| arr.iter().any(|p| p["name"].as_str() == Some(viewer)))
        .unwrap_or(false);
    let turn_banner = if !is_seated_viewer {
        format!("\x1b[36;1mSPECTATING\x1b[0m | Turn: {current}")
    } else if current == viewer && !is_over {
        "\x1b[32;1mYOUR TURN\x1b[0m".to_string()
    } else {
        format!("Turn: {current}")
    };

    let mut lines = vec![
        box_divider(w, '='),
        box_line(
            &format!(
                "\x1b[1mSPLENDOR\x1b[0m | Round {round_no}{final_flag} | Goal: {goal}pt | Phase: {phase} | {turn_banner}"
            ),
            w,
        ),
        box_divider(w, '-'),
    ];

    // Nobles (max 3 per row)
    let nobles = view["nobles"].as_array().cloned().unwrap_or_default();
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
        for (chunk_idx, chunk) in cells.chunks(3).enumerate() {
            let prefix = if chunk_idx == 0 { "Nobles:  " } else { "         " };
            lines.push(box_line(&format!("{prefix}{}", chunk.join(" ")), w));
        }
    }

    // Bank
    let mut bank_counts = [0u64; 6];
    if let Some(arr) = view["bank"]["gems"].as_array() {
        for (i, v) in arr.iter().take(5).enumerate() {
            bank_counts[i] = v.as_u64().unwrap_or(0);
        }
    }
    bank_counts[5] = view["bank"]["gold"].as_u64().unwrap_or(0);
    let bank_parts: Vec<String> = (0..6)
        .map(|i| format!("{} x{}", BADGES[i], bank_counts[i]))
        .collect();
    lines.push(box_divider(w, '-'));
    lines.push(box_line(&format!("Bank:    {}", bank_parts.join("   ")), w));
    lines.push(box_divider(w, '-'));

    // Tiers 3 -> 1
    let tier_labels = [
        (3, "\x1b[35;1mTier 3 (***)\x1b[0m"),
        (2, "\x1b[33;1mTier 2 ( **)\x1b[0m"),
        (1, "\x1b[32;1mTier 1 (  *)\x1b[0m"),
    ];
    for (tier, tlabel) in tier_labels {
        let tkey = tier.to_string();
        let cards = view["board"][&tkey].as_array().cloned().unwrap_or_default();
        let rem = view["deck_counts"][&tkey].as_u64().unwrap_or(0);
        let left_hdr = pad_right(tlabel, 14);
        let left_rem = pad_right(&format!("Deck: {rem:>2} left"), 14);

        let mut top_cells = Vec::new();
        let mut bot_cells = Vec::new();
        for slot in 0..4 {
            if let Some(c) = cards.get(slot) {
                let bonus = c["bonus"].as_u64().unwrap_or(0) as usize;
                let pts = c["points"].as_u64().unwrap_or(0);
                top_cells.push(pad_right(
                    &format!("#{} {} {pts}pt", slot + 1, BADGES[bonus.min(4)]),
                    17,
                ));
                bot_cells.push(pad_right(&format!("  {}", format_costs(&c["cost"])), 17));
            } else {
                top_cells.push(pad_right(&format!("#{} (empty)", slot + 1), 17));
                bot_cells.push(pad_right("  -", 17));
            }
        }
        lines.push(box_line(&format!("{left_hdr} {}", top_cells.join(" ")), w));
        lines.push(box_line(&format!("{left_rem} {}", bot_cells.join(" ")), w));
        lines.push(box_divider(w, '-'));
    }

    // Players
    let hdr_cols: Vec<String> = (0..6).map(|i| pad_right(BADGES[i], 6)).collect();
    lines.push(box_line(
        &format!(
            "{}{}  Tokens  Score",
            pad_right("Player (gem+card)", 19),
            hdr_cols.join("  ")
        ),
        w,
    ));

    for p in view["players"].as_array().cloned().unwrap_or_default() {
        let pname = p["name"].as_str().unwrap_or("?");
        let marker = if pname == current && !is_over {
            "\x1b[32;1m>\x1b[0m"
        } else {
            " "
        };
        let you = if pname == viewer { "*" } else { "" };
        let label = pad_right(&format!("{marker}{pname}{you}"), 19);

        let mut cells = Vec::new();
        for c in 0..5 {
            let g = p["gems"][c].as_u64().unwrap_or(0);
            let b = p["bonuses"][c].as_u64().unwrap_or(0);
            cells.push(pad_right(&format!("{g}+{b}"), 6));
        }
        let gold = p["gold"].as_u64().unwrap_or(0);
        cells.push(pad_right(&format!("{gold}+0"), 6));

        let tok = p["total_tokens"].as_u64().unwrap_or(0);
        let sc = p["score"].as_u64().unwrap_or(0);
        let pc = p["purchased_count"].as_u64().unwrap_or(0);
        lines.push(box_line(
            &format!("{label}{}  {tok:>2}/10   {sc:>2}pt ({pc}c)", cells.join("  ")),
            w,
        ));

        for (r_i, r) in p["reserved"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let desc = if r["hidden"].as_bool().unwrap_or(false) {
                format!("R{}: [Blind Tier-{}]", r_i + 1, r["tier"].as_u64().unwrap_or(1))
            } else {
                let t = r["tier"].as_u64().unwrap_or(1);
                let b = r["bonus"].as_u64().unwrap_or(0) as usize;
                let pts = r["points"].as_u64().unwrap_or(0);
                let btag = if r["blind"].as_bool().unwrap_or(false) {
                    " (blind)"
                } else {
                    ""
                };
                format!(
                    "R{}: [T{t} {} {pts}pt | cost: {}{btag}]",
                    r_i + 1,
                    TEXT_TAGS[b.min(4)],
                    format_costs(&r["cost"])
                )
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
        if phase == "DISCARD_GEMS" {
            let ex = view["excess_gems"].as_u64().unwrap_or(1);
            lines.push(box_line(
                &format!(
                    "\x1b[33;1mAction Required:\x1b[0m Discard {ex} excess gem(s) -> e.g. 'discard r u'"
                ),
                w,
            ));
        } else if phase == "CHOOSE_NOBLE" {
            let choices: Vec<String> = view["eligible_nobles"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n.to_string())).collect())
                .unwrap_or_default();
            lines.push(box_line(
                &format!(
                    "\x1b[33;1mAction Required:\x1b[0m Choose visiting noble ({}) -> e.g. 'noble {}'",
                    choices.join(", "),
                    choices.first().map(String::as_str).unwrap_or("1")
                ),
                w,
            ));
        }
    }

    lines.push(box_divider(w, '='));
    lines.join("\n")
}

pub fn parse_splendor_command(tokens: &[&str]) -> Result<Value, String> {
    if tokens.is_empty() {
        return Err("Empty command. Type 'help' for instructions.".to_string());
    }
    let cmd = tokens[0].to_lowercase();
    let args = &tokens[1..];

    match cmd.as_str() {
        "take" | "t" => {
            if args.is_empty() {
                return Err("Usage: take <c1> [c2] [c3]  (colors: w u g r b)".to_string());
            }
            Ok(json!({ "type": "take_gems", "colors": args }))
        }
        "buy" | "b" => {
            if args.len() != 2 {
                return Err("Usage: buy <tier 1-3> <slot 1-4>".to_string());
            }
            let tier: u32 = args[0]
                .parse()
                .map_err(|_| format!("'tier' must be an integer, got '{}'", args[0]))?;
            let slot: u32 = args[1]
                .parse()
                .map_err(|_| format!("'slot' must be an integer, got '{}'", args[1]))?;
            Ok(json!({ "type": "buy_board", "tier": tier, "slot": slot }))
        }
        "reserve" | "res" | "u" => {
            if args.is_empty() || args.len() > 2 {
                return Err("Usage: reserve <tier 1-3> [slot 1-4]".to_string());
            }
            let tier: u32 = args[0]
                .parse()
                .map_err(|_| format!("'tier' must be an integer, got '{}'", args[0]))?;
            let slot: Option<u32> = if args.len() == 2 {
                Some(
                    args[1]
                        .parse()
                        .map_err(|_| format!("'slot' must be an integer, got '{}'", args[1]))?,
                )
            } else {
                None
            };
            Ok(json!({ "type": "reserve", "tier": tier, "slot": slot }))
        }
        "redeem" | "r" => {
            if args.len() > 1 {
                return Err("Usage: redeem [reserved_index 1-3]".to_string());
            }
            let idx: u32 = if args.is_empty() {
                1
            } else {
                args[0]
                    .parse()
                    .map_err(|_| format!("'index' must be an integer, got '{}'", args[0]))?
            };
            Ok(json!({ "type": "buy_reserved", "index": idx }))
        }
        "discard" | "d" => {
            if args.is_empty() {
                return Err("Usage: discard <c1> [c2...]  (colors: w u g r b y)".to_string());
            }
            Ok(json!({ "type": "discard_gems", "colors": args }))
        }
        "noble" | "n" => {
            if args.len() != 1 {
                return Err("Usage: noble <noble_number>".to_string());
            }
            let idx: u32 = args[0]
                .parse()
                .map_err(|_| format!("'noble_number' must be an integer, got '{}'", args[0]))?;
            Ok(json!({ "type": "choose_noble", "index": idx }))
        }
        "pass" | "p" => Ok(json!({ "type": "pass" })),
        _ => Err(format!(
            "Unknown game command '{cmd}'. Type 'help' to see Splendor commands."
        )),
    }
}

pub fn splendor_help() -> &'static str {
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

pub fn lobby_help() -> &'static str {
    "Lobby & Room Commands (append '-h' to any command for detailed usage):\n\
  refresh / ls           Show online players and rooms\n\
  create [game]          Create and join a new room (default: Splendor)\n\
  join / cd <room_id>    Enter room spectator area (works for WAITING or PLAYING rooms)\n\
  cd <1-4> / cd 0        Inside room: pick Seat 1-4, or any other number to spectate ('cd ..' leaves)\n\
  info [room_id]         Show seats, spectators, settings, and ready status of a room\n\
  set [key value]        View or change room settings before game (e.g. 'set timeout 60')\n\
  bot list               List available bots (<id, bot_name>) discovered by server\n\
  bot add <id|name>      Add a bot to the current waiting room\n\
  bot rm [bot_name]      Remove a bot from the current waiting room\n\
  ready / start          Toggle ready (seated) or start an all-bot exhibition match (spectator)\n\
  leave / quit           Leave current room back to lobby\n\
  chat <msg>             Chat in current room (or lobby)\n\
  send <user> <msg>      Send private message to an online player\n\
  exit                   Disconnect and quit client"
}

pub fn command_help(cmd: &str) -> Option<&'static str> {
    match cmd.to_lowercase().as_str() {
        "refresh" | "ls" | "players" | "rooms" | "groups" => Some(
            "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
        ),
        "create" => Some(
            "Usage: create [game_name]\n  Create a new waiting room and auto-join it (default game: Splendor).",
        ),
        "join" | "cd" => Some(
            "Usage:\n  In lobby: cd <room_id>  Enter room spectator area (also watches active games)\n  In room:  cd <1-4>      Sit in Seat 1..4\n            cd <other>    Return to spectator area (e.g. 'cd 0' or 'cd 9')\n            cd ..         Leave room back to lobby",
        ),
        "info" | "ginfo" => Some(
            "Usage: info [room_id]\n  Show seats, bots, settings, and ready statuses of a room (defaults to current room).",
        ),
        "set" | "config" => Some(
            "Usage: set [key value] | set <k1>=<v1> ...\n  View or modify pre-game room settings.\n  Examples: 'set' (list), 'set timeout 60', 'set timeout off', 'set target_score 20'.",
        ),
        "bot" => Some(
            "Usage:\n  bot list              List all server-supported bots (<id, bot_name>)\n  bot add <id|name>     Add a bot to the current waiting room (auto-ready)\n  bot rm [bot_name]     Remove a bot by name (or remove the last added bot)",
        ),
        "auto" | "delegate" => Some(
            "Usage (during an active match):\n  auto list             List available bots (<id, bot_name>)\n  auto <id|name>        Delegate your turns to a bot (e.g. 'auto 0', 'auto 1', 'auto qwen3:8b')\n  auto off              Stop auto-play and resume manual control",
        ),
        "ready" | "start" => Some(
            "Usage: ready | start\n  Seated player: toggle READY / WAITING (match starts when all seated players are ready).\n  Spectator: starts an all-bot match when 2+ bots are seated.",
        ),
        "leave" | "quit" => Some(
            "Usage: leave | quit\n  Leave the current room back to lobby (in-game: forfeits match and returns to lobby).",
        ),
        "chat" | "say" => Some(
            "Usage: chat <message>\n  Broadcast a chat message to your current room (or lobby if not in a room).",
        ),
        "send" | "whisper" | "w" => Some(
            "Usage: send <username> <message>\n  Send a private whisper message to an online player.",
        ),
        "exit" => Some("Usage: exit\n  Disconnect from the server and exit the client."),
        "help" | "h" | "?" => Some("Usage: help | <cmd> -h\n  Show command reference."),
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
        "board" | "show" => Some("Usage: board\n  Re-render the current game board."),
        _ => None,
    }
}
