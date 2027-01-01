//! Event-driven Rust board game client (`boardgame-client`: CLI, `--mcp`, and optional `--gui`).

#[cfg(feature = "gui")]
mod gui;
mod holdem_cli;
mod mcp;
mod net;
mod render;
mod splendor_cli;

use std::io::{self, Write};
use std::path::PathBuf;

use boardgame_protocol::DEFAULT_PORT;
use clap::Parser;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::net::{NetworkClient, TlsOptions};
use crate::render::{
    lobby_command_help, lobby_help, render_bot_list, render_lobby, render_room_detail,
};

pub(crate) fn render_game_board(game: Option<&str>, view: &Value, viewer: &str) -> String {
    match game.unwrap_or("").to_lowercase().as_str() {
        "splendor" | "" => splendor_cli::render_board(view, viewer),
        "texasholdem" | "holdem" | "poker" => holdem_cli::render_board(view, viewer),
        _ => serde_json::to_string_pretty(view).unwrap_or_default(),
    }
}

pub(crate) fn parse_game_command(game: Option<&str>, tokens: &[&str]) -> Result<Value, String> {
    match game.unwrap_or("").to_lowercase().as_str() {
        "splendor" | "" => splendor_cli::parse_command(tokens),
        "texasholdem" | "holdem" | "poker" => holdem_cli::parse_command(tokens),
        other => Err(format!("CLI parser not implemented for game '{other}'")),
    }
}

fn game_help(game: Option<&str>) -> &'static str {
    match game.unwrap_or("").to_lowercase().as_str() {
        "splendor" | "" => splendor_cli::help(),
        "texasholdem" | "holdem" | "poker" => holdem_cli::help(),
        _ => lobby_help(),
    }
}

fn resolve_command_help(game: Option<&str>, cmd: &str) -> Option<&'static str> {
    lobby_command_help(cmd).or_else(|| match game.unwrap_or("").to_lowercase().as_str() {
        "splendor" | "" => splendor_cli::command_help(cmd),
        "texasholdem" | "holdem" | "poker" => holdem_cli::command_help(cmd),
        _ => None,
    })
}

#[derive(Debug, Parser)]
#[command(name = "boardgame-client", about = "Rust Board Game Client (CLI, MCP stdio server, and optional iced GUI)")]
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

    /// Optional session token from a previous login to resume a disconnected/active match
    #[arg(long)]
    token: Option<String>,

    /// Enable TLS encryption (`tokio-rustls`) when connecting to the server
    #[arg(long, default_value_t = false)]
    tls: bool,

    /// Path to a custom PEM CA certificate for verifying self-signed/private server TLS certs (implies --tls)
    #[arg(long)]
    tls_ca: Option<PathBuf>,

    /// Run as a game-agnostic MCP stdio server (powered by `rmcp`) for desktop AI agents
    #[arg(long, default_value_t = false)]
    mcp: bool,

    /// Launch native iced desktop GUI (requires compiling with `--features gui`)
    #[arg(long, default_value_t = false)]
    gui: bool,
}

#[derive(Default)]
struct CliState {
    username: String,
    session_token: Option<String>,
    current_room: Option<Value>,
    seat: Option<usize>,
    ready: bool,
    delegated_model: Option<String>,
    active_game: Option<String>,
    current_view: Option<Value>,
    current_actors: Vec<String>,
}

impl CliState {
    fn prompt(&self) -> String {
        if let (Some(game), Some(view)) = (&self.active_game, &self.current_view) {
            let turn_label = if !self.current_actors.is_empty() {
                self.current_actors.join(", ")
            } else {
                view["current_player"].as_str().unwrap_or("-").to_string()
            };
            let is_my_turn = if !self.current_actors.is_empty() {
                self.current_actors.iter().any(|a| a == &self.username)
            } else {
                view["current_player"].as_str() == Some(self.username.as_str())
            };
            let is_over = view["is_over"].as_bool().unwrap_or(false);
            let is_seated = has_member(&view["players"], &self.username);
            if !is_seated {
                return format!("[{game} | \x1b[36;1mSPECTATING\x1b[0m | turn: {turn_label}] > ");
            }
            if !is_over
                && let Some(model) = &self.delegated_model
            {
                return format!("[{game} | \x1b[36;1mAUTO: {model}\x1b[0m | turn: {turn_label}] > ");
            }
            if is_my_turn && !is_over {
                let phase = view["phase"].as_str().unwrap_or("MAIN");
                let suffix = if phase != "MAIN" { format!(" ({phase})") } else { String::new() };
                return format!("[{game} | \x1b[32;1mYOUR TURN{suffix}\x1b[0m] > ");
            }
            return format!("[{game} | turn: {turn_label}] > ");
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
                    self.delegated_model = p["delegate_model"].as_str().map(String::from);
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
        self.current_actors.clear();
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

fn has_member(arr: &Value, name: &str) -> bool {
    arr.as_array()
        .is_some_and(|list| list.iter().any(|p| p["name"].as_str() == Some(name)))
}

async fn rpc(net: &NetworkClient, action: &str, data: Value) -> Option<Value> {
    match net.request(action, data).await {
        Ok(res) => Some(res),
        Err(e) => {
            println!("[Rejected] {e}");
            None
        }
    }
}

fn main() {
    let args = Args::parse();
    let tls_opts = TlsOptions {
        enabled: args.tls,
        ca_cert_path: args.tls_ca.clone(),
    };

    if args.mcp {
        let rt = tokio::runtime::Runtime::new().expect("Failed to initialize Tokio runtime");
        if let Err(e) = rt.block_on(mcp::run_mcp_stdio(args.host, args.port, tls_opts)) {
            eprintln!("MCP server error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if args.gui {
        #[cfg(feature = "gui")]
        {
            if let Err(e) = gui::run(args.host, args.port, args.name, tls_opts) {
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
    rt.block_on(run_cli(args, tls_opts));
}

async fn run_cli(args: Args, tls_opts: TlsOptions) {
    let raw_name = match args.name {
        Some(n) => n,
        None => {
            print!("Enter your username (1-15 chars): ");
            let _ = io::stdout().flush();
            let mut raw = String::new();
            if io::stdin().read_line(&mut raw).is_err() {
                return;
            }
            raw
        }
    };
    let username = raw_name.split_whitespace().collect::<Vec<_>>().join("_");
    if username.is_empty() {
        eprintln!("Username cannot be empty.");
        std::process::exit(1);
    }

    let tls_label = if tls_opts.is_tls() { " (TLS)" } else { "" };
    println!("Connecting to {}:{}{tls_label} as '{username}'...", args.host, args.port);
    let (net, mut evt_rx) = NetworkClient::connect_with_tls(&args.host, args.port, &tls_opts)
        .await
        .unwrap_or_else(|e| {
            eprintln!("Connection failed: {e}");
            std::process::exit(1);
        });
    let login_data = net
        .login_with_token(&username, args.token.as_deref())
        .await
        .unwrap_or_else(|e| {
            eprintln!("Login failed: {e}");
            std::process::exit(1);
        });

    let session_token = login_data["session_token"].as_str().map(String::from);
    let resumed = login_data["resumed"].as_bool().unwrap_or(false);
    let mut state = CliState {
        username,
        session_token,
        ..Default::default()
    };
    if resumed && let Some(room) = login_data.get("room").filter(|r| r.is_object()) {
        state.sync_room(room.clone());
        println!("\x1b[32;1m[Session Resumed]\x1b[0m Reattached to Room #{}.", room["room_id"].as_u64().unwrap_or(0));
        if room["status"].as_str() != Some("PLAYING") {
            println!("{}", render_room_detail(room));
        }
    } else {
        println!("{}", render_lobby(&login_data["lobby"], &state.username));
    }
    println!("Type 'help' to view available commands.");
    state.print_prompt();

    let mut stdin_lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        tokio::select! {
            maybe_evt = evt_rx.recv() => {
                let Some((event, data)) = maybe_evt else { break; };
                if handle_server_event(&mut state, &event, data) {
                    break;
                }
            }
            line_res = stdin_lines.next_line() => match line_res {
                Ok(Some(line)) => {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() && handle_user_line(&net, &mut state, trimmed).await {
                        break;
                    }
                    state.print_prompt();
                }
                Ok(None) | Err(_) => break,
            }
        }
    }

    net.logout();
}

/// Returns `true` when the client should exit.
fn handle_server_event(state: &mut CliState, event: &str, data: Value) -> bool {
    match event {
        "room.updated" => {
            let room = data.get("room").filter(|r| r.is_object());
            if let Some(r) = room
                && (has_member(&r["players"], &state.username)
                    || has_member(&r["spectators"], &state.username))
            {
                state.sync_room(r.clone());
            }
            let mut out = Vec::new();
            if let Some(n) = data["notice"].as_str() {
                out.push(format!("[Room] {n}"));
            }
            if let Some(r) = room
                && state.active_game.is_none()
            {
                out.push(render_room_detail(r));
            }
            if !out.is_empty() {
                state.emit_async(&out.join("\n"), true);
            }
            false
        }
        "game.started" => {
            let gname = data["game"].as_str().unwrap_or("Splendor").to_string();
            let timeout = data["turn_timeout_sec"].as_u64().unwrap_or(0);
            let tlabel = if timeout > 0 { format!("{timeout}s") } else { "Unlimited".into() };
            state.active_game = Some(gname.clone());
            state.emit_async(
                &format!("\n\x1b[36;1m=== {gname} Match Started! (Turn timeout: {tlabel}) ===\x1b[0m"),
                false,
            );
            false
        }
        "game.state" => {
            let view = &data["view"];
            if !view.is_object() {
                return false;
            }
            if state.active_game.is_none() {
                let g = data["game"].as_str().or_else(|| view["game"].as_str()).unwrap_or("Splendor");
                state.active_game = Some(g.to_string());
            }
            state.current_view = Some(view.clone());
            state.current_actors = data["current_actors"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_else(|| {
                    view["current_player"]
                        .as_str()
                        .map(|s| vec![s.to_string()])
                        .unwrap_or_default()
                });

            let mut out: Vec<String> = data["events"]
                .as_array()
                .map(|evts| {
                    evts.iter()
                        .filter_map(|ev| ev["message"].as_str().map(|m| format!("  * {m}")))
                        .collect()
                })
                .unwrap_or_default();
            out.push(render_game_board(state.active_game.as_deref(), view, &state.username));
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
            let summary = data["result"]["summary"].as_str().unwrap_or("Match ended.");
            state.active_game = None;
            state.current_view = None;
            state.current_actors.clear();
            state.ready = false;
            state.delegated_model = None;
            state.emit_async(&format!("\x1b[33;1m[Match Ended] {summary}\x1b[0m"), true);
            false
        }
        "chat.message" => {
            let scope = data["scope"].as_str().unwrap_or("chat");
            let sender = data["from"].as_str().unwrap_or("?");
            let msg = data["message"].as_str().unwrap_or("");
            let formatted = if scope == "whisper" {
                let to = data["to"].as_str().unwrap_or("");
                format!("\x1b[35m[Whisper {sender} -> {to}]\x1b[0m {msg}")
            } else {
                format!("\x1b[36m[{scope}] {sender}:\x1b[0m {msg}")
            };
            state.emit_async(&formatted, true);
            false
        }
        "connection.lost" => {
            let reason = data["reason"].as_str().unwrap_or("Connection closed");
            let mut msg = format!("\n\x1b[31;1m[Disconnected] {reason}\x1b[0m");
            if state.active_game.is_some()
                && let Some(tok) = &state.session_token
            {
                msg.push_str(&format!(
                    "\nTo resume your match before the grace period expires, reconnect with:\n  --name {} --token {tok}",
                    state.username
                ));
            }
            state.emit_async(&msg, false);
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

    if args.iter().any(|&a| a == "-h" || a == "--help") {
        match resolve_command_help(state.active_game.as_deref(), &cmd) {
            Some(msg) => println!("{msg}"),
            None => println!("No help entry for '{cmd}'. Type 'help' to list all commands."),
        }
        return false;
    }

    // Global commands
    match cmd.as_str() {
        "help" | "h" | "?" => {
            println!(
                "{}",
                if state.active_game.is_some() {
                    game_help(state.active_game.as_deref())
                } else {
                    lobby_help()
                }
            );
            return false;
        }
        "chat" | "say" => {
            if args.is_empty() {
                println!("Usage: chat <message>");
            } else {
                rpc(net, "chat.send", json!({ "message": args.join(" ") })).await;
            }
            return false;
        }
        "send" | "whisper" | "w" => {
            if args.len() < 2 {
                println!("Usage: send <username> <message>");
            } else {
                rpc(net, "chat.send", json!({ "to": args[0], "message": args[1..].join(" ") })).await;
            }
            return false;
        }
        "exit" => return true,
        _ => {}
    }

    if state.active_game.is_some() {
        handle_game_cmd(net, state, &cmd, args, &tokens).await;
    } else {
        handle_lobby_cmd(net, state, &cmd, args).await;
    }
    false
}

async fn handle_game_cmd(
    net: &NetworkClient,
    state: &mut CliState,
    cmd: &str,
    args: &[&str],
    tokens: &[&str],
) {
    match cmd {
        "board" | "show" => {
            if let Some(view) = &state.current_view {
                println!("{}", render_game_board(state.active_game.as_deref(), view, &state.username));
            }
        }
        "auto" | "delegate" => {
            let Some(first) = args.first() else {
                if let Some(h) = lobby_command_help("auto") {
                    println!("{h}");
                }
                return;
            };
            match first.to_lowercase().as_str() {
                "list" | "ls" => {
                    if let Some(data) = rpc(net, "bot.list", json!({})).await {
                        println!("{}", render_bot_list(&data));
                    }
                }
                "off" | "stop" | "none" => {
                    if let Some(res) = rpc(net, "game.delegate", json!({ "off": true })).await {
                        if let Some(r) = res.get("room") {
                            state.sync_room(r.clone());
                        }
                        println!("Auto-play disabled. You are back in manual control.");
                    }
                }
                _ => {
                    if let Some(res) = rpc(net, "game.delegate", json!({ "target": args.join(" ") })).await {
                        if let Some(r) = res.get("room") {
                            state.sync_room(r.clone());
                        }
                        let model = res["model"].as_str().unwrap_or("bot");
                        println!("Auto-play enabled: delegated to '{model}'. Type 'auto off' to take back control.");
                    }
                }
            }
        }
        "bot" => {
            if args.first().map(|s| s.to_lowercase()).as_deref() == Some("list") {
                if let Some(data) = rpc(net, "bot.list", json!({})).await {
                    println!("{}", render_bot_list(&data));
                }
            } else {
                println!("In-game: use 'auto list' / 'auto <id|name>' / 'auto off' for bot delegation.");
            }
        }
        "cd" | "join" => {
            if args.first().is_some_and(|a| matches!(*a, ".." | "-" | "/")) {
                leave_room(net, state, true).await;
            } else {
                println!("Match is in progress. Use 'leave' or 'cd ..' to return to lobby.");
            }
        }
        "leave" | "quit" => leave_room(net, state, true).await,
        _ => match parse_game_command(state.active_game.as_deref(), tokens) {
            Ok(action) => {
                rpc(net, "game.action", json!({ "action": action })).await;
            }
            Err(msg) => println!("[Syntax] {msg}"),
        },
    }
}

async fn handle_lobby_cmd(net: &NetworkClient, state: &mut CliState, cmd: &str, args: &[&str]) {
    match cmd {
        "refresh" | "ls" | "players" | "rooms" | "groups" => {
            if let Some(snap) = rpc(net, "lobby.state", json!({})).await {
                println!("{}", render_lobby(&snap, &state.username));
            }
        }
        "create" => {
            let payload = match args.first().copied() {
                Some(game) => json!({ "game": game }),
                None => json!({}),
            };
            if let Some(res) = rpc(net, "room.create", payload).await {
                state.sync_room(res["room"].clone());
                println!("{}", render_room_detail(&res["room"]));
            }
        }
        "join" | "cd" => handle_cd_cmd(net, state, args).await,
        "leave" | "quit" => leave_room(net, state, false).await,
        "set" | "config" => handle_room_config_cmd(net, state, args).await,
        "bot" => handle_bot_cmd(net, state, args).await,
        "info" | "ginfo" => {
            let payload = match args.first() {
                Some(raw) => match raw.parse::<u32>() {
                    Ok(rid) => json!({ "room_id": rid }),
                    Err(_) => {
                        println!("Room ID must be an integer.");
                        return;
                    }
                },
                None => json!({}),
            };
            if let Some(res) = rpc(net, "room.info", payload).await {
                println!("{}", render_room_detail(&res["room"]));
            }
        }
        "ready" | "start" => {
            if let Some(res) = rpc(net, "room.ready", json!({})).await {
                state.sync_room(res["room"].clone());
            }
        }
        _ => println!("Unknown command '{cmd}'. Type 'help' for instructions."),
    }
}

async fn handle_cd_cmd(net: &NetworkClient, state: &mut CliState, args: &[&str]) {
    let Some(&arg) = args.first() else {
        if state.current_room.is_some() {
            println!("Usage (in room): cd <1-4> to sit, cd 0 (or other number) to spectate, cd .. to leave.");
        } else {
            println!("Usage (in lobby): join/cd <room_id>");
        }
        return;
    };
    if matches!(arg, ".." | "-" | "/") {
        leave_room(net, state, false).await;
        return;
    }
    let Ok(num) = arg.parse::<i64>() else {
        println!("Argument must be an integer (or '..' to return to lobby).");
        return;
    };
    if let Some(room) = &state.current_room {
        let max_seats = room["max_players"].as_u64().unwrap_or(4) as i64;
        let seat_val = if (1..=max_seats).contains(&num) { json!(num) } else { Value::Null };
        if let Some(res) = rpc(net, "room.seat", json!({ "seat": seat_val })).await {
            state.sync_room(res["room"].clone());
            match res["seat"].as_u64() {
                Some(s) => println!("Seated at Seat #{s}."),
                None => println!("Moved to the spectator area."),
            }
        }
    } else if num < 0 {
        println!("Room ID must be a non-negative integer.");
    } else if let Some(res) = rpc(net, "room.join", json!({ "room_id": num })).await {
        state.sync_room(res["room"].clone());
        if res["room"]["status"].as_str() != Some("PLAYING") {
            println!("{}", render_room_detail(&res["room"]));
        }
    }
}

async fn leave_room(net: &NetworkClient, state: &mut CliState, in_game: bool) {
    if !in_game && state.current_room.is_none() {
        println!("You are not in any room. Use 'exit' to disconnect.");
        return;
    }
    let was_spec = state.seat.is_none();
    if let Some(res) = rpc(net, "room.leave", json!({})).await {
        let rid = res["left_room_id"].as_u64().unwrap_or(0);
        state.clear_room_and_game();
        if in_game {
            println!(
                "{}",
                if was_spec {
                    "Stopped spectating and returned to lobby."
                } else {
                    "Left the game and returned to lobby."
                }
            );
        } else {
            println!("Left Room #{rid}.");
        }
        println!("{}", render_lobby(&res["lobby"], &state.username));
    }
}

async fn handle_room_config_cmd(net: &NetworkClient, state: &mut CliState, args: &[&str]) {
    if state.current_room.is_none() {
        println!("Join a room first before viewing or changing room settings.");
        return;
    }
    if args.is_empty() {
        if let Some(res) = rpc(net, "room.info", json!({})).await {
            let room = res["room"].clone();
            state.sync_room(room.clone());
            println!("Room #{} Settings:", room["room_id"].as_u64().unwrap_or(0));
            if let Some(cfg) = room["config"].as_object() {
                let help_map = room["config_help"].as_object();
                for (k, v) in cfg {
                    let disp = if k == "turn_timeout" && v.as_u64() == Some(0) {
                        "Unlimited".to_string()
                    } else {
                        v.to_string()
                    };
                    let desc = help_map
                        .and_then(|m| m.get(k)?.as_str())
                        .map(|d| format!("  ({d})"))
                        .unwrap_or_default();
                    println!("  {k:<14} = {disp}{desc}");
                }
            }
            println!("Usage: set <key> <value>  (e.g. 'set timeout 60', 'set timeout off', 'set target_score 15')");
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

    if let Some(res) = rpc(net, "room.config", json!({ "settings": Value::Object(settings) })).await {
        state.sync_room(res["room"].clone());
        println!("{}", render_room_detail(&res["room"]));
    }
}

async fn handle_bot_cmd(net: &NetworkClient, state: &mut CliState, args: &[&str]) {
    let Some(sub) = args.first() else {
        if let Some(msg) = lobby_command_help("bot") {
            println!("{msg}");
        }
        return;
    };
    match sub.to_lowercase().as_str() {
        "list" | "ls" => {
            if let Some(data) = rpc(net, "bot.list", json!({})).await {
                println!("{}", render_bot_list(&data));
            }
        }
        "add" => {
            let Some(&target) = args.get(1) else {
                println!("Usage: bot add <id|name>  (run 'bot list' first)");
                return;
            };
            if let Some(res) = rpc(net, "room.bot_add", json!({ "target": target })).await {
                state.sync_room(res["room"].clone());
                println!(
                    "Added bot {} ({}).",
                    res["bot_name"].as_str().unwrap_or("Bot"),
                    res["model"].as_str().unwrap_or("?")
                );
                if state.active_game.is_none() {
                    println!("{}", render_room_detail(&res["room"]));
                }
            }
        }
        "rm" | "remove" | "del" => {
            let payload = args.get(1).map(|n| json!({ "name": n })).unwrap_or_else(|| json!({}));
            if let Some(res) = rpc(net, "room.bot_remove", payload).await {
                state.sync_room(res["room"].clone());
                println!("Removed bot {}.", res["removed"].as_str().unwrap_or("Bot"));
                println!("{}", render_room_detail(&res["room"]));
            }
        }
        _ => println!("Unknown bot subcommand '{sub}'. Run 'bot -h' for usage."),
    }
}
