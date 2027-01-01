//! Game-agnostic ANSI-aligned ASCII renderers for Lobby, Room, Bot Catalog, and shared CLI help.

use serde_json::Value;

pub(crate) fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_esc = false;
    for ch in s.chars() {
        if in_esc {
            if ch == 'm' {
                in_esc = false;
            }
        } else if ch == '\x1b' {
            in_esc = true;
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn visible_len(s: &str) -> usize {
    let (mut len, mut in_esc) = (0usize, false);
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

pub(crate) fn pad_right(s: &str, width: usize) -> String {
    let vlen = visible_len(s);
    if vlen >= width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(width - vlen))
    }
}

pub(crate) fn box_divider(width: usize, ch: char) -> String {
    format!("+{}+", ch.to_string().repeat(width - 2))
}

pub(crate) fn box_line(content: &str, width: usize) -> String {
    format!("| {} |", pad_right(content, width - 4))
}

pub(crate) fn json_slice(val: &Value) -> &[Value] {
    val.as_array().map(Vec::as_slice).unwrap_or(&[])
}

pub fn format_room_config(cfg: &Value) -> String {
    let Some(map) = cfg.as_object().filter(|m| !m.is_empty()) else {
        return "(default)".to_string();
    };
    map.iter()
        .map(|(k, v)| match (k.as_str(), v.as_u64()) {
            ("turn_timeout", Some(0)) => format!("{k}=Unlimited"),
            ("turn_timeout", Some(n)) => format!("{k}={n}s"),
            _ => format!("{k}={v}"),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn render_lobby(lobby: &Value, viewer: &str) -> String {
    let w = 88;
    let players = json_slice(&lobby["players"]);
    let rooms = json_slice(&lobby["rooms"]);
    let total_players = lobby["total_players"].as_u64().unwrap_or(players.len() as u64);
    let total_rooms = lobby["total_rooms"].as_u64().unwrap_or(rooms.len() as u64);
    let players_hdr = if total_players > players.len() as u64 {
        format!("Online Players ({}/{total_players}):", players.len())
    } else {
        format!("Online Players ({}):", players.len())
    };
    let rooms_hdr = if total_rooms > rooms.len() as u64 {
        format!("Game Rooms ({}/{total_rooms}):", rooms.len())
    } else {
        format!("Game Rooms ({}):", rooms.len())
    };

    let mut lines = vec![
        box_divider(w, '='),
        box_line(&format!("ONLINE BOARD GAME LOBBY (Rust CLI)  |  Logged in as: {viewer}"), w),
        box_divider(w, '-'),
        box_line(&players_hdr, w),
    ];

    if players.is_empty() {
        lines.push(box_line("  (no players online)", w));
    } else {
        let cells: Vec<String> = players
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let name = p["name"].as_str().unwrap_or("?");
                let status = p["status"].as_str().unwrap_or("?");
                let you = if name == viewer { " *YOU*" } else { "" };
                let rtag = p["room_id"].as_u64().map(|id| format!(" #{id}")).unwrap_or_default();
                pad_right(&format!("{}. {name}{you} [{status}{rtag}]", idx + 1), (w - 6) / 2)
            })
            .collect();
        for chunk in cells.chunks(2) {
            lines.push(box_line(&chunk.join("  "), w));
        }
    }

    lines.push(box_divider(w, '-'));
    lines.push(box_line(&rooms_hdr, w));
    if rooms.is_empty() {
        lines.push(box_line("  (no rooms available - use 'create' to open one)", w));
    } else {
        for r in rooms {
            let rid = r["room_id"].as_u64().unwrap_or(0);
            let game = r["game"].as_str().unwrap_or("?");
            let st = r["status"].as_str().unwrap_or("?");
            let cnt = r["player_count"].as_u64().unwrap_or(0);
            let mx = r["max_players"].as_u64().unwrap_or(0);
            let scnt = r["spectator_count"].as_u64().unwrap_or(0);
            let members: Vec<&str> = json_slice(&r["players"])
                .iter()
                .filter_map(|p| p["name"].as_str())
                .collect();
            let spec_suffix = if scnt > 0 { format!(" (+{scnt} spec)") } else { String::new() };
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

fn format_occupied_seat(snum: u64, p: &Value) -> String {
    let name = p["name"].as_str().unwrap_or("?");
    let badge = if p["disconnected"].as_bool().unwrap_or(false) {
        "\x1b[31;1m[OFFLINE]\x1b[0m"
    } else if p["ready"].as_bool().unwrap_or(false) {
        "\x1b[32;1m[READY]\x1b[0m"
    } else {
        "\x1b[33m[WAITING]\x1b[0m"
    };
    let bot_tag = if p["is_bot"].as_bool().unwrap_or(false) {
        format!(" \x1b[36m[BOT: {}]\x1b[0m", p["bot_model"].as_str().unwrap_or("bot"))
    } else {
        String::new()
    };
    format!("  Seat {snum}: {name:<16} {badge}{bot_tag}")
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
        box_line(&format!("Room #{rid} [{game}] - {st} ({cnt}/{mx} seats, {scnt} spec, min {mn} to start)"), w),
        box_line(&format!("Settings: {cfg_str}  (use 'set <key> <val>' before game)"), w),
        box_divider(w, '-'),
    ];

    if let Some(seats) = room["seats"].as_array() {
        for slot in seats {
            let snum = slot["seat"].as_u64().unwrap_or(1);
            let line = match slot.get("occupant").filter(|v| v.is_object()) {
                Some(p) => format_occupied_seat(snum, p),
                None => format!("  Seat {snum}: \x1b[90m(empty)          <- type 'cd {snum}' to sit\x1b[0m"),
            };
            lines.push(box_line(&line, w));
        }
    } else {
        let players = json_slice(&room["players"]);
        if players.is_empty() {
            lines.push(box_line("  (no seated players)", w));
        } else {
            for (idx, p) in players.iter().enumerate() {
                lines.push(box_line(&format_occupied_seat((idx + 1) as u64, p), w));
            }
        }
    }

    let specs: Vec<&str> = json_slice(&room["spectators"])
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    let spec_list = if specs.is_empty() { "(none)".to_string() } else { specs.join(", ") };
    lines.push(box_divider(w, '-'));
    lines.push(box_line(&format!("Spectators ({}): {spec_list}", specs.len()), w));
    lines.push(box_line(
        &format!("Tip: 'cd 1-{mx}' sit | 'cd 0' spectate | 'cd ..' lobby | 'ready' ready/start"),
        w,
    ));
    lines.push(box_divider(w, '-'));
    lines.join("\n")
}

pub fn render_bot_list(data: &Value) -> String {
    let w = 88;
    let mut lines = vec![
        box_divider(w, '-'),
        box_line("Available Bots", w),
        box_divider(w, '-'),
        box_line(&format!("  {:<4} {:<24} {}", "ID", "BOT NAME", "DESCRIPTION"), w),
    ];
    for b in json_slice(&data["bots"]) {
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

pub fn lobby_help() -> &'static str {
    "Lobby & Room Commands (append '-h' to any command for detailed usage):\n\
  refresh / ls           Show online players and rooms\n\
  create [game]          Create and join a new room (uses server default game if omitted)\n\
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

pub fn lobby_command_help(cmd: &str) -> Option<&'static str> {
    match cmd.to_lowercase().as_str() {
        "refresh" | "ls" | "players" | "rooms" | "groups" => Some(
            "Usage: refresh | ls\n  Fetch and print the latest online players and rooms list.",
        ),
        "create" => Some(
            "Usage: create [game_name]\n  Create a new waiting room and auto-join it (uses server default game if omitted).",
        ),
        "join" | "cd" => Some(
            "Usage:\n  In lobby: cd <room_id>  Enter room spectator area (also watches active games)\n  In room:  cd <1-4>      Sit in Seat 1..4\n            cd <other>    Return to spectator area (e.g. 'cd 0' or 'cd 9')\n            cd ..         Leave room back to lobby",
        ),
        "info" | "ginfo" => Some(
            "Usage: info [room_id]\n  Show seats, bots, settings, and ready statuses of a room (defaults to current room).",
        ),
        "set" | "config" => Some(
            "Usage: set [key value] | set <k1>=<v1> ...\n  View or modify pre-game room settings.\n  Examples: 'set' (list), 'set timeout 60', 'set timeout off'.",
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
        "board" | "show" => Some("Usage: board\n  Re-render the current game board."),
        _ => None,
    }
}
