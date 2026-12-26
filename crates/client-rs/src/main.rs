//! Event-driven pure command-line Rust client (`boardgame-client`).

#[cfg(feature = "gui")]
mod gui;
mod net;
mod render;

use std::io::{self, Write};

use boardgame_protocol::DEFAULT_PORT;
use clap::Parser;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::net::NetworkClient;
use crate::render::{
    command_help, lobby_help, parse_splendor_command, render_bot_list, render_lobby,
    render_room_detail, render_splendor_board, splendor_help,
};

#[derive(Debug, Parser)]
#[command(name = "boardgame-client", about = "Rust Board Game Client (CLI + optional iced GUI)")]
struct Args {
    /// Server IP/hostname
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Server port
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,

    /// Player username (1-15 chars, no spaces)
    #[arg(long)]
    name: Option<String>,

    /// Launch native iced desktop GUI (requires compiling with `--features gui`)
    #[arg(long, default_value_t = false)]
    gui: bool,
}

struct CliState {
    username: String,
    current_room: Option<Value>,
    seat: Option<usize>,
    ready: bool,
    delegated_model: Option<String>,
    active_game: Option<String>,
    current_view: Option<Value>,
}

impl CliState {
    fn prompt(&self) -> String {
        if let (Some(game), Some(view)) = (&self.active_game, &self.current_view) {
            let turn = view["current_player"].as_str().unwrap_or("-");
            let is_over = view["is_over"].as_bool().unwrap_or(false);
            let is_seated_player = view["players"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .any(|p| p["name"].as_str() == Some(self.username.as_str()))
                })
                .unwrap_or(false);
            if !is_seated_player {
                return format!("[{game} | \x1b[36;1mSPECTATING\x1b[0m | turn: {turn}] > ");
            }
            if !is_over {
                if let Some(model) = &self.delegated_model {
                    return format!("[{game} | \x1b[36;1mAUTO: {model}\x1b[0m | turn: {turn}] > ");
                }
            }
            if turn == self.username && !is_over {
                let phase = view["phase"].as_str().unwrap_or("MAIN");
                let suffix = if phase != "MAIN" {
                    format!(" ({phase})")
                } else {
                    String::new()
                };
                return format!("[{game} | \x1b[32;1mYOUR TURN{suffix}\x1b[0m] > ");
            }
            return format!("[{game} | turn: {turn}] > ");
        }
        if let Some(room) = &self.current_room {
            let rid = room["room_id"].as_u64().unwrap_or(0);
            return match self.seat {
                Some(s) => {
                    let st = if self.ready { "READY" } else { "WAITING" };
                    format!("[Room #{rid} | {} (Seat {s} | {st})] > ", self.username)
                }
                None => format!("[Room #{rid} | {} (SPECTATING)] > ", self.username),
            };
        }
        format!("[Lobby | {}] > ", self.username)
    }

    fn sync_room(&mut self, room: Value) {
        self.seat = None;
        self.ready = false;
        self.delegated_model = None;
        if let Some(arr) = room["players"].as_array() {
            for (idx, p) in arr.iter().enumerate() {
                if p["name"].as_str() == Some(self.username.as_str()) {
                    self.seat = Some(p["seat"].as_u64().map(|n| n as usize).unwrap_or(idx + 1));
                    self.ready = p["ready"].as_bool().unwrap_or(false);
                    self.delegated_model = p["delegate_model"].as_str().map(|s| s.to_string());
                }
            }
        }
        self.current_room = Some(room);
    }

    fn clear_room_and_game(&mut self) {
        self.current_room = None;
        self.seat = None;
        self.ready = false;
        self.delegated_model = None;
        self.active_game = None;
        self.current_view = None;
    }

    fn emit_async(&self, text: &str, redraw_prompt: bool) {
        let mut out = io::stdout().lock();
        let _ = write!(out, "\r\x1b[K{text}\n");
        if redraw_prompt {
            let _ = write!(out, "{}", self.prompt());
        }
        let _ = out.flush();
    }

    fn print_prompt(&self) {
        let mut out = io::stdout().lock();
        let _ = write!(out, "{}", self.prompt());
        let _ = out.flush();
    }
}

fn main() {
    let args = Args::parse();
    if args.gui {
        #[cfg(feature = "gui")]
        {
            if let Err(e) = gui::run(args.host, args.port, args.name) {
                eprintln!("GUI error: {e}");
                std::process::exit(1);
            }
            return;
        }
        #[cfg(not(feature = "gui"))]
        {
            eprintln!(
                "Native GUI support was not compiled into this binary.\n\
                 Rebuild with `--features gui`, e.g.:\n  \
                 cargo run -p boardgame-client --features gui -- --host {} --port {} --gui",
                args.host, args.port
            );
            std::process::exit(1);
        }
    }

    let rt = tokio::runtime::Runtime::new().expect("Failed to initialize Tokio runtime");
    rt.block_on(run_cli(args));
}

async fn run_cli(args: Args) {
    let username = match args.name {
        Some(n) => n.split_whitespace().collect::<Vec<_>>().join("_"),
        None => {
            print!("Enter your username (1-15 chars): ");
            let _ = io::stdout().flush();
            let mut raw = String::new();
            if io::stdin().read_line(&mut raw).is_err() {
                return;
            }
            raw.split_whitespace().collect::<Vec<_>>().join("_")
        }
    };
    if username.is_empty() {
        eprintln!("Username cannot be empty.");
        std::process::exit(1);
    }

    println!(
        "Connecting to {}:{} as '{username}'...",
        args.host, args.port
    );
    let (net, mut evt_rx) = match NetworkClient::connect(&args.host, args.port).await {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("Connection failed: {e}");
            std::process::exit(1);
        }
    };

    let login_data = match net.login(&username).await {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Login failed: {e}");
            std::process::exit(1);
        }
    };

    let mut state = CliState {
        username: username.clone(),
        current_room: None,
        seat: None,
        ready: false,
        delegated_model: None,
        active_game: None,
        current_view: None,
    };

    println!("{}", render_lobby(&login_data["lobby"], &state.username));
    println!("Type 'help' to view available commands.");
    state.print_prompt();

    let mut stdin_lines = BufReader::new(tokio::io::stdin()).lines();

    loop {
        tokio::select! {
            maybe_evt = evt_rx.recv() => {
                let Some((event, data)) = maybe_evt else {
                    break;
                };
                if handle_server_event(&mut state, &event, data) {
                    break;
                }
            }
            line_res = stdin_lines.next_line() => {
                match line_res {
                    Ok(Some(line)) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            if handle_user_line(&net, &mut state, trimmed).await {
                                break;
                            }
                        }
                        state.print_prompt();
                    }
                    Ok(None) | Err(_) => break,
                }
            }
        }
    }

    net.logout();
}

/// Returns `true` when client should exit.
fn handle_server_event(state: &mut CliState, event: &str, data: Value) -> bool {
    match event {
        "room.updated" => {
            let room = data.get("room").cloned();
            if let Some(r) = &room {
                let in_players = r["players"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .any(|p| p["name"].as_str() == Some(state.username.as_str()))
                    })
                    .unwrap_or(false);
                let in_specs = r["spectators"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .any(|p| p["name"].as_str() == Some(state.username.as_str()))
                    })
                    .unwrap_or(false);
                if in_players || in_specs {
                    state.sync_room(r.clone());
                }
            }
            let mut out = Vec::new();
            if let Some(n) = data["notice"].as_str() {
                out.push(format!("[Room] {n}"));
            }
            if let Some(r) = &room {
                if state.active_game.is_none() {
                    out.push(render_room_detail(r));
                }
            }
            if !out.is_empty() {
                state.emit_async(&out.join("\n"), true);
            }
            false
        }
        "game.started" => {
            let gname = data["game"].as_str().unwrap_or("Splendor").to_string();
            let timeout = data["turn_timeout_sec"].as_u64().unwrap_or(0);
            let tlabel = if timeout > 0 {
                format!("{timeout}s")
            } else {
                "Unlimited".to_string()
            };
            state.active_game = Some(gname.clone());
            state.emit_async(
                &format!("\n\x1b[36;1m=== {gname} Match Started! (Turn timeout: {tlabel}) ===\x1b[0m"),
                false,
            );
            false
        }
        "game.state" => {
            let view = data["view"].clone();
            if !view.is_object() {
                return false;
            }
            if state.active_game.is_none() {
                state.active_game = Some(
                    data["game"]
                        .as_str()
                        .or_else(|| view["game"].as_str())
                        .unwrap_or("Splendor")
                        .to_string(),
                );
            }
            state.current_view = Some(view.clone());

            let mut out = Vec::new();
            if let Some(evts) = data["events"].as_array() {
                for ev in evts {
                    if let Some(msg) = ev["message"].as_str() {
                        out.push(format!("  * {msg}"));
                    }
                }
            }
            out.push(render_splendor_board(&view, &state.username));
            state.emit_async(&out.join("\n"), true);
            false
        }
        "game.timer_warning" => {
            let secs = data["seconds_left"].as_u64().unwrap_or(10);
            state.emit_async(
                &format!("\x1b[33;1m[Timer] {secs} seconds remaining on your turn!\x1b[0m"),
                true,
            );
            false
        }
        "game.ended" => {
            let summary = data["result"]["summary"]
                .as_str()
                .unwrap_or("Match ended.");
            state.active_game = None;
            state.current_view = None;
            state.ready = false;
            state.delegated_model = None;
            state.emit_async(&format!("\x1b[33;1m[Match Ended] {summary}\x1b[0m"), true);
            false
        }
        "chat.message" => {
            let scope = data["scope"].as_str().unwrap_or("chat");
            let sender = data["from"].as_str().unwrap_or("?");
            let msg = data["message"].as_str().unwrap_or("");
            if scope == "whisper" {
                let to = data["to"].as_str().unwrap_or("");
                state.emit_async(
                    &format!("\x1b[35m[Whisper {sender} -> {to}]\x1b[0m {msg}"),
                    true,
                );
            } else {
                state.emit_async(&format!("\x1b[36m[{scope}] {sender}:\x1b[0m {msg}"), true);
            }
            false
        }
        "connection.lost" => {
            let reason = data["reason"].as_str().unwrap_or("Connection closed");
            state.emit_async(&format!("\n\x1b[31;1m[Disconnected] {reason}\x1b[0m"), false);
            true
        }
        _ => false,
    }
}

/// Returns `true` when user requested `exit`.
async fn handle_user_line(net: &NetworkClient, state: &mut CliState, line: &str) -> bool {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return false;
    }
    let cmd = tokens[0].to_lowercase();
    let args = &tokens[1..];

    // Universal per-command help: `<cmd> -h` or `<cmd> --help`
    if args.iter().any(|&a| a == "-h" || a == "--help") {
        if let Some(msg) = command_help(&cmd) {
            println!("{msg}");
        } else {
            println!("No help entry for '{cmd}'. Type 'help' to list all commands.");
        }
        return false;
    }

    // Global commands
    match cmd.as_str() {
        "help" | "h" | "?" => {
            if state.active_game.is_some() {
                println!("{}", splendor_help());
            } else {
                println!("{}", lobby_help());
            }
            return false;
        }
        "chat" | "say" => {
            if args.is_empty() {
                println!("Usage: chat <message>");
                return false;
            }
            if let Err(e) = net
                .request("chat.send", json!({ "message": args.join(" ") }))
                .await
            {
                println!("[Rejected] {e}");
            }
            return false;
        }
        "send" | "whisper" | "w" => {
            if args.len() < 2 {
                println!("Usage: send <username> <message>");
                return false;
            }
            if let Err(e) = net
                .request(
                    "chat.send",
                    json!({ "to": args[0], "message": args[1..].join(" ") }),
                )
                .await
            {
                println!("[Rejected] {e}");
            }
            return false;
        }
        "exit" => return true,
        _ => {}
    }

    // In-game mode
    if state.active_game.is_some() {
        match cmd.as_str() {
            "board" | "show" => {
                if let Some(view) = &state.current_view {
                    println!("{}", render_splendor_board(view, &state.username));
                }
            }
            "auto" | "delegate" => {
                if args.is_empty() {
                    if let Some(h) = command_help("auto") {
                        println!("{h}");
                    }
                    return false;
                }
                let sub = args[0].to_lowercase();
                if sub == "list" || sub == "ls" {
                    match net.request("bot.list", json!({})).await {
                        Ok(data) => println!("{}", render_bot_list(&data)),
                        Err(e) => println!("[Rejected] {e}"),
                    }
                } else if matches!(sub.as_str(), "off" | "stop" | "none") {
                    match net.request("game.delegate", json!({ "off": true })).await {
                        Ok(res) => {
                            if let Some(r) = res.get("room") {
                                state.sync_room(r.clone());
                            }
                            println!("Auto-play disabled. You are back in manual control.");
                        }
                        Err(e) => println!("[Rejected] {e}"),
                    }
                } else {
                    let target = args.join(" ");
                    match net
                        .request("game.delegate", json!({ "target": target }))
                        .await
                    {
                        Ok(res) => {
                            if let Some(r) = res.get("room") {
                                state.sync_room(r.clone());
                            }
                            let model = res["model"].as_str().unwrap_or("bot");
                            println!(
                                "Auto-play enabled: delegated to '{model}'. Type 'auto off' to take back control."
                            );
                        }
                        Err(e) => println!("[Rejected] {e}"),
                    }
                }
            }
            "bot" => {
                if args.first().map(|s| s.to_lowercase()).as_deref() == Some("list") {
                    match net.request("bot.list", json!({})).await {
                        Ok(data) => println!("{}", render_bot_list(&data)),
                        Err(e) => println!("[Rejected] {e}"),
                    }
                } else {
                    println!("In-game: use 'auto list' / 'auto <id|name>' / 'auto off' for bot delegation.");
                }
            }
            "cd" | "join" => {
                if args.first().copied().map(|a| matches!(a, ".." | "-" | "/")).unwrap_or(false) {
                    leave_room(net, state).await;
                } else {
                    println!("Match is in progress. Use 'leave' or 'cd ..' to return to lobby.");
                }
            }
            "leave" | "quit" => match net.request("room.leave", json!({})).await {
                Ok(res) => {
                    let was_spec = state.seat.is_none();
                    state.clear_room_and_game();
                    if was_spec {
                        println!("Stopped spectating and returned to lobby.");
                    } else {
                        println!("Left the game and returned to lobby.");
                    }
                    println!("{}", render_lobby(&res["lobby"], &state.username));
                }
                Err(e) => println!("[Rejected] {e}"),
            },
            _ => match parse_splendor_command(&tokens) {
                Ok(action) => {
                    if let Err(e) = net
                        .request("game.action", json!({ "action": action }))
                        .await
                    {
                        println!("[Rejected] {e}");
                    }
                }
                Err(msg) => println!("[Syntax] {msg}"),
            },
        }
        return false;
    }

    // Lobby & waiting-room commands
    match cmd.as_str() {
        "refresh" | "ls" | "players" | "rooms" | "groups" => {
            match net.request("lobby.state", json!({})).await {
                Ok(snap) => println!("{}", render_lobby(&snap, &state.username)),
                Err(e) => println!("[Rejected] {e}"),
            }
        }
        "create" => {
            let game = args.first().copied().unwrap_or("Splendor");
            match net.request("room.create", json!({ "game": game })).await {
                Ok(res) => {
                    state.sync_room(res["room"].clone());
                    println!("{}", render_room_detail(&res["room"]));
                }
                Err(e) => println!("[Rejected] {e}"),
            }
        }
        "join" | "cd" => {
            if args.is_empty() {
                if state.current_room.is_some() {
                    println!("Usage (in room): cd <1-4> to sit, cd 0 (or other number) to spectate, cd .. to leave.");
                } else {
                    println!("Usage (in lobby): join/cd <room_id>");
                }
                return false;
            }
            if matches!(args[0], ".." | "-" | "/") {
                leave_room(net, state).await;
                return false;
            }
            let Ok(num) = args[0].parse::<i64>() else {
                println!("Argument must be an integer (or '..' to return to lobby).");
                return false;
            };
            if state.current_room.is_some() {
                // Inside a room: `cd 1..=max` picks a seat; any other integer returns to spectator area.
                let max_seats = state
                    .current_room
                    .as_ref()
                    .and_then(|r| r["max_players"].as_u64())
                    .unwrap_or(4) as i64;
                let payload = if num >= 1 && num <= max_seats {
                    json!({ "seat": num })
                } else {
                    json!({ "seat": Value::Null })
                };
                match net.request("room.seat", payload).await {
                    Ok(res) => {
                        state.sync_room(res["room"].clone());
                        if let Some(s) = res["seat"].as_u64() {
                            println!("Seated at Seat #{s}.");
                        } else {
                            println!("Moved to the spectator area.");
                        }
                    }
                    Err(e) => println!("[Rejected] {e}"),
                }
            } else {
                if num < 0 {
                    println!("Room ID must be a non-negative integer.");
                    return false;
                }
                match net.request("room.join", json!({ "room_id": num })).await {
                    Ok(res) => {
                        state.sync_room(res["room"].clone());
                        if res["room"]["status"].as_str() != Some("PLAYING") {
                            println!("{}", render_room_detail(&res["room"]));
                        }
                    }
                    Err(e) => println!("[Rejected] {e}"),
                }
            }
        }
        "leave" | "quit" => {
            leave_room(net, state).await;
        }
        "set" | "config" => {
            handle_room_config_cmd(net, state, args).await;
        }
        "bot" => {
            handle_bot_cmd(net, state, args).await;
        }
        "info" | "ginfo" => {
            let payload = if let Some(raw) = args.first() {
                match raw.parse::<u32>() {
                    Ok(rid) => json!({ "room_id": rid }),
                    Err(_) => {
                        println!("Room ID must be an integer.");
                        return false;
                    }
                }
            } else {
                json!({})
            };
            match net.request("room.info", payload).await {
                Ok(res) => println!("{}", render_room_detail(&res["room"])),
                Err(e) => println!("[Rejected] {e}"),
            }
        }
        "ready" | "start" => match net.request("room.ready", json!({})).await {
            Ok(res) => state.sync_room(res["room"].clone()),
            Err(e) => println!("[Rejected] {e}"),
        },
        _ => println!("Unknown command '{cmd}'. Type 'help' for instructions."),
    }

    false
}

async fn leave_room(net: &NetworkClient, state: &mut CliState) {
    if state.current_room.is_none() {
        println!("You are not in any room. Use 'exit' to disconnect.");
        return;
    }
    match net.request("room.leave", json!({})).await {
        Ok(res) => {
            let rid = res["left_room_id"].as_u64().unwrap_or(0);
            state.clear_room_and_game();
            println!("Left Room #{rid}.");
            println!("{}", render_lobby(&res["lobby"], &state.username));
        }
        Err(e) => println!("[Rejected] {e}"),
    }
}

async fn handle_room_config_cmd(net: &NetworkClient, state: &mut CliState, args: &[&str]) {
    if state.current_room.is_none() {
        println!("Join a room first before viewing or changing room settings.");
        return;
    }
    if args.is_empty() {
        match net.request("room.info", json!({})).await {
            Ok(res) => {
                let room = res["room"].clone();
                state.sync_room(room.clone());
                let rid = room["room_id"].as_u64().unwrap_or(0);
                println!("Room #{rid} Settings:");
                if let Some(cfg) = room["config"].as_object() {
                    let help_map = room["config_help"].as_object();
                    for (k, v) in cfg {
                        let disp = if k == "turn_timeout" && v.as_u64() == Some(0) {
                            "Unlimited".to_string()
                        } else {
                            v.to_string()
                        };
                        let desc = help_map
                            .and_then(|m| m.get(k))
                            .and_then(|d| d.as_str())
                            .map(|d| format!("  ({d})"))
                            .unwrap_or_default();
                        println!("  {k:<14} = {disp}{desc}");
                    }
                }
                println!("Usage: set <key> <value>  (e.g. 'set timeout 60', 'set timeout off', 'set target_score 15')");
            }
            Err(e) => println!("[Rejected] {e}"),
        }
        return;
    }

    let mut settings = Map::new();
    if args.len() == 2 && !args[0].contains('=') {
        settings.insert(args[0].to_string(), json!(args[1]));
    } else {
        for tok in args {
            let Some((k, v)) = tok.split_once('=') else {
                println!("Usage: set <key> <value>  or  set <key1>=<val1> [key2=val2]");
                return;
            };
            settings.insert(k.to_string(), json!(v));
        }
    }

    match net
        .request("room.config", json!({ "settings": Value::Object(settings) }))
        .await
    {
        Ok(res) => {
            state.sync_room(res["room"].clone());
            println!("{}", render_room_detail(&res["room"]));
        }
        Err(e) => println!("[Rejected] {e}"),
    }
}

async fn handle_bot_cmd(net: &NetworkClient, state: &mut CliState, args: &[&str]) {
    if args.is_empty() {
        if let Some(msg) = command_help("bot") {
            println!("{msg}");
        }
        return;
    }
    match args[0].to_lowercase().as_str() {
        "list" | "ls" => match net.request("bot.list", json!({})).await {
            Ok(data) => println!("{}", render_bot_list(&data)),
            Err(e) => println!("[Rejected] {e}"),
        },
        "add" => {
            if args.len() < 2 {
                println!("Usage: bot add <id|name>  (run 'bot list' first)");
                return;
            }
            match net
                .request("room.bot_add", json!({ "target": args[1] }))
                .await
            {
                Ok(res) => {
                    state.sync_room(res["room"].clone());
                    let bname = res["bot_name"].as_str().unwrap_or("Bot");
                    let model = res["model"].as_str().unwrap_or("?");
                    println!("Added bot {bname} ({model}).");
                    if state.active_game.is_none() {
                        println!("{}", render_room_detail(&res["room"]));
                    }
                }
                Err(e) => println!("[Rejected] {e}"),
            }
        }
        "rm" | "remove" | "del" => {
            let payload = if args.len() >= 2 {
                json!({ "name": args[1] })
            } else {
                json!({})
            };
            match net.request("room.bot_remove", payload).await {
                Ok(res) => {
                    state.sync_room(res["room"].clone());
                    let removed = res["removed"].as_str().unwrap_or("Bot");
                    println!("Removed bot {removed}.");
                    println!("{}", render_room_detail(&res["room"]));
                }
                Err(e) => println!("[Rejected] {e}"),
            }
        }
        _ => {
            println!("Unknown bot subcommand '{}'. Run 'bot -h' for usage.", args[0]);
        }
    }
}
