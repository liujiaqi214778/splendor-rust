//! Native Rust desktop GUI client powered by `iced` (feature = `gui`).
//!
//! Shares `crate::net::NetworkClient` and `boardgame-protocol` v2.0 with the pure CLI client.
//! Zero game rules live here—all validation and state transitions remain on `boardgame-server`.

mod theme;

use std::sync::Arc;

use futures::SinkExt;
use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, row, scrollable, text,
    text_input,
};
use iced::{Alignment, Color, Element, Length, Padding, Size, Subscription, Task, Theme};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc};

use crate::net::NetworkClient;
use crate::render::format_room_config;
use theme::{
    BG_CARD, BG_OBSIDIAN, BORDER_SUBTLE, CYAN, DANGER, EMERALD, EMERALD_BG, GEM_CODES, GOLD,
    GOLD_BRIGHT, GOLD_DARK, TEXT_DARK, TEXT_MUTED, TEXT_PRIMARY, app_theme, danger_button_style,
    dark_input_style, dev_card_style, emerald_button_style, gem_bank_button_style, gem_color,
    gem_dot_style, gem_text_color, gold_button_style, header_style, noble_card_style, panel_style,
    pill_style, player_card_style, secondary_button_style,
};

type EventRx = Arc<Mutex<Option<mpsc::UnboundedReceiver<(String, Value)>>>>;

pub fn run(host: String, port: u16, initial_name: Option<String>) -> iced::Result {
    iced::application(App::title, App::update, App::view)
        .subscription(App::subscription)
        .theme(App::theme)
        .window_size(Size::new(1380.0, 860.0))
        .run_with(move || App::new(host, port, initial_name))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Screen {
    Login,
    Lobby,
    Room,
    Game,
}

struct App {
    screen: Screen,
    // Connection / Login state
    host_input: String,
    port_input: String,
    name_input: String,
    username: String,
    connecting: bool,
    status_error: Option<String>,
    net: Option<NetworkClient>,
    event_rx: EventRx,
    session_gen: u64,
    // Lobby state
    lobby: Option<Value>,
    // Room state
    current_room: Option<Value>,
    seat: Option<usize>,
    ready: bool,
    delegated_model: Option<String>,
    timeout_input: String,
    target_score_input: String,
    available_bots: Vec<Value>,
    // Game state
    active_game: Option<String>,
    game_view: Option<Value>,
    game_over_summary: Option<String>,
    turn_timeout_sec: u64,
    selected_gems: Vec<usize>,
    // Sidebar feed & chat
    logs: Vec<String>,
    chat_input: String,
}

#[derive(Debug, Clone)]
enum Message {
    // Login
    HostChanged(String),
    PortChanged(String),
    NameChanged(String),
    ConnectPressed,
    Connected(Result<(NetworkClient, Value, String), String>),
    DisconnectPressed,
    // Server async push event
    ServerEvent(String, Value),
    // Lobby
    RefreshLobby,
    LobbyLoaded(Result<Value, String>),
    CreateRoom,
    JoinRoom(u64),
    RoomEntered(Result<Value, String>),
    // Room
    LeaveRoom,
    LeftRoom(Result<Value, String>),
    SelectSeat(Option<u64>),
    SeatUpdated(Result<Value, String>),
    ToggleReady,
    ReadyToggled(Result<Value, String>),
    TimeoutInputChanged(String),
    TargetScoreInputChanged(String),
    ApplyRoomConfig,
    ConfigUpdated(Result<Value, String>),
    FetchBots,
    BotsLoaded(Result<Value, String>),
    AddBot(String),
    BotAdded(Result<Value, String>),
    RemoveBot,
    BotRemoved(Result<Value, String>),
    // Splendor Gameplay
    ToggleGem(usize),
    ClearSelectedGems,
    ConfirmTakeGems,
    BuyBoardCard(u64, u64),
    ReserveBoardCard(u64, Option<u64>),
    RedeemReserved(u64),
    DiscardGem(usize),
    ChooseNoble(u64),
    PassTurn,
    ActionResult(Result<Value, String>),
    DelegateTo(String),
    StopDelegate,
    DelegateUpdated(Result<Value, String>),
    ReturnToRoomAfterGame,
    // Chat
    ChatInputChanged(String),
    SendChat,
    ChatSent(Result<(), String>),
}

impl App {
    fn new(host: String, port: u16, initial_name: Option<String>) -> (Self, Task<Message>) {
        let clean_name = initial_name
            .map(|n| n.split_whitespace().collect::<Vec<_>>().join("_"))
            .unwrap_or_default();
        let auto_connect = !clean_name.is_empty();

        let mut app = Self {
            screen: Screen::Login,
            host_input: host,
            port_input: port.to_string(),
            name_input: clean_name,
            username: String::new(),
            connecting: false,
            status_error: None,
            net: None,
            event_rx: Arc::new(Mutex::new(None)),
            session_gen: 0,
            lobby: None,
            current_room: None,
            seat: None,
            ready: false,
            delegated_model: None,
            timeout_input: "0".to_string(),
            target_score_input: "15".to_string(),
            available_bots: Vec::new(),
            active_game: None,
            game_view: None,
            game_over_summary: None,
            turn_timeout_sec: 0,
            selected_gems: Vec::new(),
            logs: Vec::new(),
            chat_input: String::new(),
        };

        let task = if auto_connect {
            app.start_connect()
        } else {
            Task::none()
        };
        (app, task)
    }

    fn title(&self) -> String {
        match self.screen {
            Screen::Login => "Splendor Rust — Connect".to_string(),
            Screen::Lobby => format!("Splendor Rust — Lobby ({})", self.username),
            Screen::Room => {
                let rid = self
                    .current_room
                    .as_ref()
                    .and_then(|r| r["room_id"].as_u64())
                    .unwrap_or(0);
                format!("Splendor Rust — Room #{rid} ({})", self.username)
            }
            Screen::Game => format!(
                "Splendor Rust — {} ({})",
                self.active_game.as_deref().unwrap_or("Splendor"),
                self.username
            ),
        }
    }

    fn theme(&self) -> Theme {
        app_theme()
    }

    fn subscription(&self) -> Subscription<Message> {
        if self.net.is_some() {
            let rx_holder = self.event_rx.clone();
            Subscription::run_with_id(self.session_gen, server_event_stream(rx_holder))
        } else {
            Subscription::none()
        }
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        let line = msg.into();
        if !line.is_empty() {
            self.logs.push(line);
            if self.logs.len() > 160 {
                let excess = self.logs.len() - 160;
                self.logs.drain(0..excess);
            }
        }
    }

    fn sync_room_state(&mut self, room: Value) {
        if let Some(cfg) = room.get("config").and_then(|c| c.as_object()) {
            if let Some(t) = cfg.get("turn_timeout").and_then(|v| v.as_u64()) {
                self.timeout_input = t.to_string();
            }
            if let Some(s) = cfg.get("target_score").and_then(|v| v.as_u64()) {
                self.target_score_input = s.to_string();
            }
        }
        self.seat = None;
        self.ready = false;
        self.delegated_model = None;
        if let Some(players) = room["players"].as_array() {
            for p in players {
                if p["name"].as_str() == Some(self.username.as_str()) {
                    self.seat = p["seat"].as_u64().map(|n| n as usize);
                    self.ready = p["ready"].as_bool().unwrap_or(false);
                    self.delegated_model = p["delegate_model"].as_str().map(|s| s.to_string());
                }
            }
        }
        self.current_room = Some(room);
    }

    fn start_connect(&mut self) -> Task<Message> {
        let host = self.host_input.trim().to_string();
        let port: u16 = match self.port_input.trim().parse() {
            Ok(p) if p > 0 => p,
            _ => {
                self.status_error = Some("Port must be a valid number (1-65535).".to_string());
                return Task::none();
            }
        };
        let uname: String = self
            .name_input
            .trim()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join("_");
        if uname.is_empty() || uname.chars().count() > 15 {
            self.status_error = Some("Username must be 1-15 non-whitespace characters.".to_string());
            return Task::none();
        }

        self.connecting = true;
        self.status_error = None;
        let rx_holder = self.event_rx.clone();

        Task::perform(
            async move {
                let (net, rx) = NetworkClient::connect(&host, port)
                    .await
                    .map_err(|e| e.to_string())?;
                let login_data = net.login(&uname).await.map_err(|e| e.to_string())?;
                let actual_name = login_data["name"].as_str().unwrap_or(&uname).to_string();
                *rx_holder.lock().await = Some(rx);
                Ok((net, login_data["lobby"].clone(), actual_name))
            },
            Message::Connected,
        )
    }

    fn spawn_game_action(&mut self, action: Value) -> Task<Message> {
        let Some(net) = self.net.clone() else {
            return Task::none();
        };
        self.status_error = None;
        Task::perform(
            async move {
                net.request("game.action", json!({ "action": action }))
                    .await
                    .map_err(|e| e.to_string())
            },
            Message::ActionResult,
        )
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::HostChanged(s) => {
                self.host_input = s;
                Task::none()
            }
            Message::PortChanged(s) => {
                self.port_input = s;
                Task::none()
            }
            Message::NameChanged(s) => {
                self.name_input = s;
                Task::none()
            }
            Message::ConnectPressed => {
                if self.connecting {
                    return Task::none();
                }
                self.start_connect()
            }
            Message::Connected(res) => {
                self.connecting = false;
                match res {
                    Ok((net, lobby, uname)) => {
                        self.net = Some(net);
                        self.session_gen = self.session_gen.wrapping_add(1);
                        self.username = uname.clone();
                        self.lobby = Some(lobby);
                        self.screen = Screen::Lobby;
                        self.status_error = None;
                        self.logs.clear();
                        self.push_log(format!(
                            "Connected to {}:{} as '{}'.",
                            self.host_input, self.port_input, uname
                        ));
                    }
                    Err(e) => {
                        self.status_error = Some(e);
                    }
                }
                Task::none()
            }
            Message::DisconnectPressed => {
                if let Some(net) = self.net.take() {
                    net.logout();
                }
                self.screen = Screen::Login;
                self.lobby = None;
                self.current_room = None;
                self.seat = None;
                self.ready = false;
                self.delegated_model = None;
                self.active_game = None;
                self.game_view = None;
                self.game_over_summary = None;
                self.selected_gems.clear();
                self.status_error = None;
                Task::none()
            }
            Message::ServerEvent(event, data) => self.handle_server_event(&event, data),
            Message::RefreshLobby => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("lobby.state", json!({}))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::LobbyLoaded,
                )
            }
            Message::LobbyLoaded(res) => {
                match res {
                    Ok(snap) => {
                        self.lobby = Some(snap);
                        self.status_error = None;
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::CreateRoom => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.create", json!({ "game": "Splendor" }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::RoomEntered,
                )
            }
            Message::JoinRoom(room_id) => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.join", json!({ "room_id": room_id }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::RoomEntered,
                )
            }
            Message::RoomEntered(res) => match res {
                Ok(data) => {
                    let room_val = data["room"].clone();
                    let is_playing = room_val["status"].as_str() == Some("PLAYING");
                    self.sync_room_state(room_val);
                    let rid = self
                        .current_room
                        .as_ref()
                        .and_then(|r| r["room_id"].as_u64())
                        .unwrap_or(0);
                    self.game_over_summary = None;
                    self.selected_gems.clear();
                    self.status_error = None;
                    if is_playing {
                        // A live game.state push arrives immediately (or may already have arrived).
                        if self.game_view.is_some() {
                            self.screen = Screen::Game;
                        } else {
                            self.screen = Screen::Room;
                        }
                        self.push_log(format!("Entered Room #{rid} (spectating live match)."));
                    } else {
                        self.screen = Screen::Room;
                        self.active_game = None;
                        self.game_view = None;
                        self.push_log(format!(
                            "Entered Room #{rid} (spectating — pick an empty seat 1-4 to play)."
                        ));
                    }
                    self.update(Message::FetchBots)
                }
                Err(e) => {
                    self.status_error = Some(e);
                    Task::none()
                }
            },
            Message::LeaveRoom => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.leave", json!({}))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::LeftRoom,
                )
            }
            Message::LeftRoom(res) => {
                match res {
                    Ok(data) => {
                        self.current_room = None;
                        self.seat = None;
                        self.ready = false;
                        self.delegated_model = None;
                        self.active_game = None;
                        self.game_view = None;
                        self.game_over_summary = None;
                        self.selected_gems.clear();
                        self.lobby = Some(data["lobby"].clone());
                        self.screen = Screen::Lobby;
                        self.status_error = None;
                        self.push_log(format!(
                            "Left Room #{}.",
                            data["left_room_id"].as_u64().unwrap_or(0)
                        ));
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::SelectSeat(seat_opt) => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.seat", json!({ "seat": seat_opt }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::SeatUpdated,
                )
            }
            Message::SeatUpdated(res) => {
                match res {
                    Ok(data) => {
                        if let Some(r) = data.get("room") {
                            self.sync_room_state(r.clone());
                        }
                        if let Some(s) = data["seat"].as_u64() {
                            self.push_log(format!("Seated at Seat #{s}."));
                        } else {
                            self.push_log("Returned to the spectator area.");
                        }
                        self.status_error = None;
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::ToggleReady => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.ready", json!({}))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::ReadyToggled,
                )
            }
            Message::ReadyToggled(res) => {
                match res {
                    Ok(data) => {
                        if let Some(r) = data.get("room") {
                            self.sync_room_state(r.clone());
                        }
                        self.status_error = None;
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::TimeoutInputChanged(s) => {
                self.timeout_input = s;
                Task::none()
            }
            Message::TargetScoreInputChanged(s) => {
                self.target_score_input = s;
                Task::none()
            }
            Message::ApplyRoomConfig => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                let mut settings = serde_json::Map::new();
                if let Ok(t) = self.timeout_input.trim().parse::<u64>() {
                    settings.insert("turn_timeout".to_string(), json!(t));
                }
                if let Ok(sc) = self.target_score_input.trim().parse::<u64>() {
                    settings.insert("target_score".to_string(), json!(sc));
                }
                Task::perform(
                    async move {
                        net.request("room.config", json!({ "settings": settings }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::ConfigUpdated,
                )
            }
            Message::ConfigUpdated(res) => {
                match res {
                    Ok(data) => {
                        if let Some(r) = data.get("room") {
                            self.sync_room_state(r.clone());
                        }
                        self.push_log("Updated room settings.");
                        self.status_error = None;
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::FetchBots => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("bot.list", json!({}))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::BotsLoaded,
                )
            }
            Message::BotsLoaded(res) => {
                match res {
                    Ok(data) => {
                        self.available_bots =
                            data["bots"].as_array().cloned().unwrap_or_default();
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::AddBot(target) => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.bot_add", json!({ "target": target }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::BotAdded,
                )
            }
            Message::BotAdded(res) => {
                match res {
                    Ok(data) => {
                        if let Some(r) = data.get("room") {
                            self.sync_room_state(r.clone());
                        }
                        self.push_log(format!(
                            "Added bot {} ({}).",
                            data["bot_name"].as_str().unwrap_or("Bot"),
                            data["model"].as_str().unwrap_or("?")
                        ));
                        self.status_error = None;
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::RemoveBot => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("room.bot_remove", json!({}))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::BotRemoved,
                )
            }
            Message::BotRemoved(res) => {
                match res {
                    Ok(data) => {
                        if let Some(r) = data.get("room") {
                            self.sync_room_state(r.clone());
                        }
                        self.push_log(format!(
                            "Removed bot {}.",
                            data["removed"].as_str().unwrap_or("Bot")
                        ));
                        self.status_error = None;
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::ToggleGem(c_idx) => {
                if c_idx >= 5 {
                    return Task::none();
                }
                let bank_qty = self
                    .game_view
                    .as_ref()
                    .and_then(|v| v["bank"]["gems"][c_idx].as_u64())
                    .unwrap_or(0);
                if bank_qty == 0 {
                    return Task::none();
                }
                let count = self.selected_gems.iter().filter(|&&x| x == c_idx).count();
                if count == 2 {
                    self.selected_gems.retain(|&x| x != c_idx);
                } else if count == 1 {
                    if self.selected_gems.len() == 1 && bank_qty >= 4 {
                        self.selected_gems.push(c_idx);
                    } else {
                        self.selected_gems.retain(|&x| x != c_idx);
                    }
                } else {
                    // If currently holding a double pair, reset first
                    if self.selected_gems.len() == 2
                        && self.selected_gems[0] == self.selected_gems[1]
                    {
                        self.selected_gems.clear();
                    }
                    if self.selected_gems.len() < 3 {
                        self.selected_gems.push(c_idx);
                    }
                }
                Task::none()
            }
            Message::ClearSelectedGems => {
                self.selected_gems.clear();
                Task::none()
            }
            Message::ConfirmTakeGems => {
                if self.selected_gems.is_empty() {
                    return Task::none();
                }
                let colors: Vec<String> = self
                    .selected_gems
                    .iter()
                    .map(|&i| GEM_CODES[i].to_lowercase())
                    .collect();
                self.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "take_gems", "colors": colors }))
            }
            Message::BuyBoardCard(tier, slot) => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({
                    "type": "buy_board",
                    "tier": tier,
                    "slot": slot,
                }))
            }
            Message::ReserveBoardCard(tier, slot) => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({
                    "type": "reserve",
                    "tier": tier,
                    "slot": slot,
                }))
            }
            Message::RedeemReserved(idx) => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({
                    "type": "buy_reserved",
                    "index": idx,
                }))
            }
            Message::DiscardGem(c_idx) => {
                let code = GEM_CODES[c_idx.min(5)].to_lowercase();
                self.spawn_game_action(json!({
                    "type": "discard_gems",
                    "colors": [code],
                }))
            }
            Message::ChooseNoble(idx) => {
                self.spawn_game_action(json!({
                    "type": "choose_noble",
                    "index": idx,
                }))
            }
            Message::PassTurn => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "pass" }))
            }
            Message::ActionResult(res) => {
                if let Err(e) = res {
                    self.status_error = Some(e.clone());
                    self.push_log(format!("[Rejected] {e}"));
                } else {
                    self.status_error = None;
                }
                Task::none()
            }
            Message::DelegateTo(target) => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                self.selected_gems.clear();
                Task::perform(
                    async move {
                        net.request("game.delegate", json!({ "target": target }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::DelegateUpdated,
                )
            }
            Message::StopDelegate => {
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        net.request("game.delegate", json!({ "off": true }))
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::DelegateUpdated,
                )
            }
            Message::DelegateUpdated(res) => {
                match res {
                    Ok(data) => {
                        if let Some(r) = data.get("room") {
                            self.sync_room_state(r.clone());
                        }
                        self.status_error = None;
                    }
                    Err(e) => {
                        self.status_error = Some(e.clone());
                        self.push_log(format!("[Rejected] {e}"));
                    }
                }
                Task::none()
            }
            Message::ReturnToRoomAfterGame => {
                self.active_game = None;
                self.game_view = None;
                self.game_over_summary = None;
                self.selected_gems.clear();
                self.screen = Screen::Room;
                Task::none()
            }
            Message::ChatInputChanged(s) => {
                self.chat_input = s;
                Task::none()
            }
            Message::SendChat => {
                let msg = self.chat_input.trim().to_string();
                self.chat_input.clear();
                if msg.is_empty() {
                    return Task::none();
                }
                let Some(net) = self.net.clone() else {
                    return Task::none();
                };
                let payload = if let Some(rest) = msg.strip_prefix("/w ") {
                    let mut parts = rest.splitn(2, char::is_whitespace);
                    if let (Some(target), Some(body)) = (parts.next(), parts.next()) {
                        json!({ "to": target.trim(), "message": body.trim() })
                    } else {
                        self.push_log("Usage: /w <username> <message>");
                        return Task::none();
                    }
                } else {
                    json!({ "message": msg })
                };
                Task::perform(
                    async move {
                        net.request("chat.send", payload)
                            .await
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    },
                    Message::ChatSent,
                )
            }
            Message::ChatSent(res) => {
                if let Err(e) = res {
                    self.status_error = Some(e);
                }
                Task::none()
            }
        }
    }

    fn handle_server_event(&mut self, event: &str, data: Value) -> Task<Message> {
        match event {
            "room.updated" => {
                if let Some(notice) = data["notice"].as_str() {
                    self.push_log(format!("[Room] {notice}"));
                }
                if let Some(room) = data.get("room") {
                    self.sync_room_state(room.clone());
                }
            }
            "game.started" => {
                let gname = data["game"].as_str().unwrap_or("Splendor").to_string();
                self.active_game = Some(gname.clone());
                self.turn_timeout_sec = data["turn_timeout_sec"].as_u64().unwrap_or(0);
                self.game_over_summary = None;
                self.delegated_model = None;
                self.selected_gems.clear();
                self.screen = Screen::Game;
                self.push_log(format!("=== {gname} Match Started ==="));
                if self.available_bots.is_empty() {
                    return self.update(Message::FetchBots);
                }
            }
            "game.state" => {
                if let Some(evts) = data["events"].as_array() {
                    for ev in evts {
                        if let Some(msg) = ev["message"].as_str() {
                            self.push_log(format!("* {msg}"));
                        }
                    }
                }
                if let Some(t) = data["turn_timeout_sec"].as_u64() {
                    self.turn_timeout_sec = t;
                }
                if let Some(view) = data.get("view") {
                    self.game_view = Some(view.clone());
                    if self.screen != Screen::Game {
                        self.active_game = Some(
                            data["game"]
                                .as_str()
                                .or_else(|| view["game"].as_str())
                                .unwrap_or("Splendor")
                                .to_string(),
                        );
                        self.screen = Screen::Game;
                    }
                }
            }
            "game.timer_warning" => {
                let secs = data["seconds_left"].as_u64().unwrap_or(10);
                self.push_log(format!("[Timer] {secs}s remaining on your turn!"));
            }
            "game.ended" => {
                let summary = data["result"]["summary"]
                    .as_str()
                    .unwrap_or("Match ended.")
                    .to_string();
                self.push_log(format!("=== {summary} ==="));
                self.game_over_summary = Some(summary);
                self.ready = false;
                self.delegated_model = None;
            }
            "chat.message" => {
                let scope = data["scope"].as_str().unwrap_or("chat");
                let from = data["from"].as_str().unwrap_or("?");
                let msg = data["message"].as_str().unwrap_or("");
                self.push_log(format!("[{scope}] {from}: {msg}"));
            }
            "server.closed" | "connection.lost" => {
                let reason = data["reason"]
                    .as_str()
                    .unwrap_or("Disconnected from server")
                    .to_string();
                self.net = None;
                self.screen = Screen::Login;
                self.status_error = Some(reason.clone());
                self.push_log(format!("[Disconnected] {reason}"));
            }
            _ => {}
        }
        Task::none()
    }

    // ======================================================================
    // Views
    // ======================================================================

    fn view(&self) -> Element<'_, Message> {
        let body: Element<'_, Message> = match self.screen {
            Screen::Login => self.view_login(),
            Screen::Lobby => self.view_lobby(),
            Screen::Room => self.view_room(),
            Screen::Game => self.view_game(),
        };

        container(body)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(|_| container::Style {
                background: Some(iced::Background::Color(BG_OBSIDIAN)),
                text_color: Some(TEXT_PRIMARY),
                ..Default::default()
            })
            .into()
    }

    fn view_login(&self) -> Element<'_, Message> {
        let title = text("SPLENDOR RUST").size(30).color(GOLD_BRIGHT);
        let subtitle = text("Native Rust Desktop GUI Client (Protocol v2.0)")
            .size(14)
            .color(TEXT_MUTED);

        let host_in = text_input("127.0.0.1", &self.host_input)
            .on_input(Message::HostChanged)
            .on_submit(Message::ConnectPressed)
            .padding(10)
            .style(dark_input_style);

        let port_in = text_input("26104", &self.port_input)
            .on_input(Message::PortChanged)
            .on_submit(Message::ConnectPressed)
            .padding(10)
            .style(dark_input_style);

        let name_in = text_input("Your username (1-15 chars)", &self.name_input)
            .on_input(Message::NameChanged)
            .on_submit(Message::ConnectPressed)
            .padding(10)
            .style(dark_input_style);

        let btn_label = if self.connecting {
            "Connecting..."
        } else {
            "Connect to Server"
        };
        let connect_btn = button(
            text(btn_label)
                .size(15)
                .width(Length::Fill)
                .align_x(iced::alignment::Horizontal::Center),
        )
        .width(Length::Fill)
        .padding(12)
        .style(gold_button_style)
        .on_press_maybe((!self.connecting).then_some(Message::ConnectPressed));

        let mut form = column![
            title,
            subtitle,
            Space::with_height(14),
            row![
                column![text("Server Host").size(12).color(TEXT_MUTED), host_in]
                    .spacing(4)
                    .width(Length::FillPortion(3)),
                column![text("Port").size(12).color(TEXT_MUTED), port_in]
                    .spacing(4)
                    .width(Length::FillPortion(1)),
            ]
            .spacing(10),
            column![text("Username").size(12).color(TEXT_MUTED), name_in].spacing(4),
            Space::with_height(6),
            connect_btn,
        ]
        .spacing(12)
        .max_width(420);

        if let Some(err) = &self.status_error {
            form = form.push(
                container(text(err).size(13).color(DANGER))
                    .padding(10)
                    .width(Length::Fill)
                    .style(pill_style(
                        Color::from_rgb(0.24, 0.09, 0.11),
                        DANGER,
                        DANGER,
                    )),
            );
        }

        let card = container(form).padding(28).style(panel_style);

        container(card)
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .into()
    }

    fn view_lobby(&self) -> Element<'_, Message> {
        let header = container(
            row![
                text("SPLENDOR RUST").size(19).color(GOLD_BRIGHT),
                Space::with_width(14),
                text(format!("Lobby  ·  Logged in as {}", self.username))
                    .size(14)
                    .color(TEXT_MUTED),
                Space::with_width(Length::Fill),
                button(text("Refresh").size(13))
                    .padding([7, 14])
                    .style(secondary_button_style)
                    .on_press(Message::RefreshLobby),
                button(text("+ New Splendor Room").size(13))
                    .padding([7, 14])
                    .style(gold_button_style)
                    .on_press(Message::CreateRoom),
                button(text("Disconnect").size(13))
                    .padding([7, 14])
                    .style(danger_button_style)
                    .on_press(Message::DisconnectPressed),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([12, 18])
        .width(Length::Fill)
        .style(header_style);

        // Rooms list
        let rooms = self
            .lobby
            .as_ref()
            .and_then(|l| l["rooms"].as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let mut room_list = Column::new().spacing(10);
        if rooms.is_empty() {
            room_list = room_list.push(
                text("No rooms yet — click '+ New Splendor Room' to open one.")
                    .size(14)
                    .color(TEXT_MUTED),
            );
        } else {
            for r in rooms {
                let rid = r["room_id"].as_u64().unwrap_or(0);
                let game = r["game"].as_str().unwrap_or("Splendor");
                let status = r["status"].as_str().unwrap_or("WAITING");
                let pcnt = r["player_count"].as_u64().unwrap_or(0);
                let maxp = r["max_players"].as_u64().unwrap_or(4);
                let spec_cnt = r["spectator_count"].as_u64().unwrap_or(0);
                let cfg_str = format_room_config(&r["config"]);
                let members: Vec<String> = r["players"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .map(|p| {
                                let name = p["name"].as_str().unwrap_or("?");
                                if p["is_bot"].as_bool().unwrap_or(false) {
                                    let m = p["bot_model"].as_str().unwrap_or("bot");
                                    format!("{name} [BOT:{m}]")
                                } else {
                                    name.to_string()
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let mem_text = if members.is_empty() {
                    "(empty)".to_string()
                } else {
                    members.join(", ")
                };
                let is_playing = status == "PLAYING";
                let spec_label = if spec_cnt > 0 {
                    format!("{pcnt}/{maxp} seats · {spec_cnt} watching")
                } else {
                    format!("{pcnt}/{maxp} seats")
                };

                let status_pill = container(text(status).size(11))
                    .padding([3, 9])
                    .style(pill_style(
                        if status == "WAITING" {
                            EMERALD_BG
                        } else {
                            GOLD_DARK
                        },
                        if status == "WAITING" {
                            EMERALD
                        } else {
                            GOLD_BRIGHT
                        },
                        if status == "WAITING" { EMERALD } else { GOLD },
                    ));

                let card = container(
                    row![
                        column![
                            row![
                                text(format!("Room #{rid}")).size(16).color(GOLD_BRIGHT),
                                text(format!("[{game}]")).size(14).color(CYAN),
                                status_pill,
                                text(spec_label).size(13).color(TEXT_MUTED),
                            ]
                            .spacing(10)
                            .align_y(Alignment::Center),
                            text(format!("Seats: {mem_text}")).size(13).color(TEXT_PRIMARY),
                            text(format!("Settings: {cfg_str}")).size(12).color(TEXT_MUTED),
                        ]
                        .spacing(5)
                        .width(Length::Fill),
                        button(text(if is_playing { "Watch" } else { "Enter" }).size(13))
                            .padding([8, 18])
                            .style(if is_playing {
                                secondary_button_style
                            } else {
                                gold_button_style
                            })
                            .on_press(Message::JoinRoom(rid)),
                    ]
                    .align_y(Alignment::Center)
                    .spacing(12),
                )
                .padding(14)
                .width(Length::Fill)
                .style(player_card_style(false, false));

                room_list = room_list.push(card);
            }
        }

        let left_panel = container(
            column![
                text(format!("GAME ROOMS ({})", rooms.len()))
                    .size(13)
                    .color(TEXT_MUTED),
                scrollable(room_list).height(Length::Fill),
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::FillPortion(7))
        .height(Length::Fill)
        .style(panel_style);

        // Right sidebar: online players + chat/log
        let players = self
            .lobby
            .as_ref()
            .and_then(|l| l["players"].as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut p_col = Column::new().spacing(6);
        for p in players {
            let pname = p["name"].as_str().unwrap_or("?");
            let st = p["status"].as_str().unwrap_or("LOBBY");
            let rtag = p["room_id"]
                .as_u64()
                .map(|id| format!(" #{id}"))
                .unwrap_or_default();
            let is_me = pname == self.username;
            p_col = p_col.push(
                row![
                    text(if is_me {
                        format!("{pname} (YOU)")
                    } else {
                        pname.to_string()
                    })
                    .size(13)
                    .color(if is_me { GOLD_BRIGHT } else { TEXT_PRIMARY }),
                    Space::with_width(Length::Fill),
                    text(format!("{st}{rtag}")).size(12).color(TEXT_MUTED),
                ]
                .align_y(Alignment::Center),
            );
        }

        let players_box = container(
            column![
                text(format!("ONLINE PLAYERS ({})", players.len()))
                    .size(13)
                    .color(TEXT_MUTED),
                scrollable(p_col).height(Length::Fixed(180.0)),
            ]
            .spacing(8),
        )
        .padding(14)
        .width(Length::Fill)
        .style(panel_style);

        let right_col = column![players_box, self.view_chat_panel()]
            .spacing(12)
            .width(Length::FillPortion(3))
            .height(Length::Fill);

        let mut content = column![header].height(Length::Fill);
        if let Some(err) = &self.status_error {
            content = content.push(self.view_error_banner(err));
        }
        content = content.push(
            container(row![left_panel, right_col].spacing(14).height(Length::Fill))
                .padding(14)
                .height(Length::Fill),
        );
        content.into()
    }

    fn view_room(&self) -> Element<'_, Message> {
        let rid = self
            .current_room
            .as_ref()
            .and_then(|r| r["room_id"].as_u64())
            .unwrap_or(0);
        let game = self
            .current_room
            .as_ref()
            .and_then(|r| r["game"].as_str())
            .unwrap_or("Splendor");
        let pcnt = self
            .current_room
            .as_ref()
            .and_then(|r| r["player_count"].as_u64())
            .unwrap_or(0);
        let minp = self
            .current_room
            .as_ref()
            .and_then(|r| r["min_players"].as_u64())
            .unwrap_or(2);
        let maxp = self
            .current_room
            .as_ref()
            .and_then(|r| r["max_players"].as_u64())
            .unwrap_or(4);

        let role_pill = if let Some(s) = self.seat {
            container(text(format!("SEAT #{s}")).size(12))
                .padding([4, 10])
                .style(pill_style(GOLD_DARK, GOLD_BRIGHT, GOLD))
        } else {
            container(text("SPECTATING").size(12))
                .padding([4, 10])
                .style(pill_style(Color::from_rgb(0.08, 0.21, 0.29), CYAN, CYAN))
        };

        let header = container(
            row![
                text("SPLENDOR RUST").size(19).color(GOLD_BRIGHT),
                Space::with_width(14),
                text(format!("Room #{rid} [{game}]  ·  {pcnt}/{maxp} Seats"))
                    .size(14)
                    .color(TEXT_MUTED),
                role_pill,
                Space::with_width(Length::Fill),
                button(text("Leave Room").size(13))
                    .padding([7, 14])
                    .style(danger_button_style)
                    .on_press(Message::LeaveRoom),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([12, 18])
        .width(Length::Fill)
        .style(header_style);

        // Fixed numbered seats panel (Seat 1..=max_players)
        let seat_slots = self
            .current_room
            .as_ref()
            .and_then(|r| r["seats"].as_array())
            .cloned()
            .unwrap_or_default();
        let players_arr = self
            .current_room
            .as_ref()
            .and_then(|r| r["players"].as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let mut seat_col = Column::new().spacing(8);
        for s_num in 1..=maxp {
            let occ_opt = seat_slots
                .iter()
                .find(|slot| slot["seat"].as_u64() == Some(s_num))
                .and_then(|slot| {
                    let o = &slot["occupant"];
                    if o.is_object() { Some(o) } else { None }
                });

            if let Some(p) = occ_opt {
                let pname = p["name"].as_str().unwrap_or("?");
                let is_ready = p["ready"].as_bool().unwrap_or(false);
                let is_bot = p["is_bot"].as_bool().unwrap_or(false);
                let is_me = pname == self.username;
                let bot_tag = if is_bot {
                    format!(" [BOT: {}]", p["bot_model"].as_str().unwrap_or("bot"))
                } else {
                    String::new()
                };

                let badge = container(text(if is_ready { "READY" } else { "WAITING" }).size(11))
                    .padding([3, 9])
                    .style(pill_style(
                        if is_ready { EMERALD_BG } else { GOLD_DARK },
                        if is_ready { EMERALD } else { GOLD_BRIGHT },
                        if is_ready { EMERALD } else { GOLD },
                    ));

                let mut s_row = row![
                    text(format!("Seat {s_num}")).size(13).color(TEXT_MUTED),
                    text(format!(
                        "{pname}{}{bot_tag}",
                        if is_me { " (YOU)" } else { "" }
                    ))
                    .size(14)
                    .color(if is_me {
                        GOLD_BRIGHT
                    } else if is_bot {
                        CYAN
                    } else {
                        TEXT_PRIMARY
                    }),
                    Space::with_width(Length::Fill),
                    badge,
                ]
                .spacing(12)
                .align_y(Alignment::Center);

                if is_me {
                    s_row = s_row.push(
                        button(text("Stand Up").size(12))
                            .padding([4, 10])
                            .style(secondary_button_style)
                            .on_press(Message::SelectSeat(None)),
                    );
                }

                seat_col = seat_col.push(
                    container(s_row)
                        .padding([9, 14])
                        .width(Length::Fill)
                        .style(player_card_style(false, is_me)),
                );
            } else {
                seat_col = seat_col.push(
                    container(
                        row![
                            text(format!("Seat {s_num}")).size(13).color(TEXT_MUTED),
                            text("(Empty)").size(13).color(TEXT_MUTED),
                            Space::with_width(Length::Fill),
                            button(text("Sit Here").size(12))
                                .padding([4, 14])
                                .style(emerald_button_style)
                                .on_press(Message::SelectSeat(Some(s_num))),
                        ]
                        .spacing(12)
                        .align_y(Alignment::Center),
                    )
                    .padding([9, 14])
                    .width(Length::Fill)
                    .style(player_card_style(false, false)),
                );
            }
        }

        // Spectators strip
        let spectators = self
            .current_room
            .as_ref()
            .and_then(|r| r["spectators"].as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let spec_names: Vec<String> = spectators
            .iter()
            .filter_map(|s| s["name"].as_str())
            .map(|n| {
                if n == self.username {
                    format!("{n} (YOU)")
                } else {
                    n.to_string()
                }
            })
            .collect();
        let spec_summary = if spec_names.is_empty() {
            "(none)".to_string()
        } else {
            spec_names.join(", ")
        };
        let spectators_row = row![
            text(format!("SPECTATORS ({}):", spectators.len()))
                .size(12)
                .color(CYAN),
            text(spec_summary).size(13).color(TEXT_PRIMARY),
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        // Settings row
        let settings_box = container(
            column![
                text("PRE-GAME SETTINGS").size(13).color(TEXT_MUTED),
                row![
                    column![
                        text("Turn Timeout (sec, 0=Unlimited)")
                            .size(11)
                            .color(TEXT_MUTED),
                        text_input("0", &self.timeout_input)
                            .on_input(Message::TimeoutInputChanged)
                            .padding(8)
                            .style(dark_input_style),
                    ]
                    .spacing(4)
                    .width(Length::FillPortion(1)),
                    column![
                        text("Target Score (5-30)").size(11).color(TEXT_MUTED),
                        text_input("15", &self.target_score_input)
                            .on_input(Message::TargetScoreInputChanged)
                            .padding(8)
                            .style(dark_input_style),
                    ]
                    .spacing(4)
                    .width(Length::FillPortion(1)),
                    button(text("Apply Settings").size(13))
                        .padding([9, 16])
                        .style(secondary_button_style)
                        .on_press(Message::ApplyRoomConfig),
                ]
                .spacing(12)
                .align_y(Alignment::End),
            ]
            .spacing(10),
        )
        .padding(14)
        .width(Length::Fill)
        .style(panel_style);

        // Bots panel
        let mut bots_col = Column::new().spacing(6);
        if self.available_bots.is_empty() {
            bots_col = bots_col.push(
                text("Click 'Refresh Bots' to view available server bots.")
                    .size(12)
                    .color(TEXT_MUTED),
            );
        } else {
            for b in &self.available_bots {
                let bid = b["id"].as_u64().unwrap_or(0);
                let bname = b["name"].as_str().unwrap_or("?");
                let bdesc = b["description"].as_str().unwrap_or("");
                let can_add = pcnt < maxp;
                bots_col = bots_col.push(
                    container(
                        row![
                            text(format!("#{bid}")).size(12).color(GOLD),
                            text(bname).size(13).color(TEXT_PRIMARY),
                            text(bdesc).size(12).color(TEXT_MUTED),
                            Space::with_width(Length::Fill),
                            button(text("+ Add").size(12))
                                .padding([5, 12])
                                .style(emerald_button_style)
                                .on_press_maybe(can_add.then(|| Message::AddBot(bid.to_string()))),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center),
                    )
                    .padding([7, 12])
                    .width(Length::Fill)
                    .style(player_card_style(false, false)),
                );
            }
        }

        let bots_box = container(
            column![
                row![
                    text("SERVER BOTS").size(13).color(TEXT_MUTED),
                    Space::with_width(Length::Fill),
                    button(text("Refresh Bots").size(12))
                        .padding([5, 10])
                        .style(secondary_button_style)
                        .on_press(Message::FetchBots),
                    button(text("- Remove Bot").size(12))
                        .padding([5, 10])
                        .style(danger_button_style)
                        .on_press(Message::RemoveBot),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
                scrollable(bots_col).height(Length::Fixed(140.0)),
            ]
            .spacing(8),
        )
        .padding(14)
        .width(Length::Fill)
        .style(panel_style);

        let all_seated_are_bots =
            !players_arr.is_empty() && players_arr.iter().all(|p| p["is_bot"].as_bool().unwrap_or(false));
        let can_start_bot_match = self.seat.is_none() && pcnt >= minp && all_seated_are_bots;

        let ready_btn = if self.seat.is_some() {
            button(
                text(if self.ready {
                    "Cancel Ready"
                } else {
                    "READY TO PLAY"
                })
                .size(15)
                .width(Length::Fill)
                .align_x(iced::alignment::Horizontal::Center),
            )
            .width(Length::Fill)
            .padding(13)
            .style(if self.ready {
                secondary_button_style
            } else {
                gold_button_style
            })
            .on_press(Message::ToggleReady)
        } else if can_start_bot_match {
            button(
                text("Start Bot Match (Spectate)")
                    .size(15)
                    .width(Length::Fill)
                    .align_x(iced::alignment::Horizontal::Center),
            )
            .width(Length::Fill)
            .padding(13)
            .style(emerald_button_style)
            .on_press(Message::ToggleReady)
        } else {
            button(
                text("Pick an empty seat (1-4) to play, or add 2+ bots to watch")
                    .size(14)
                    .width(Length::Fill)
                    .align_x(iced::alignment::Horizontal::Center),
            )
            .width(Length::Fill)
            .padding(13)
            .style(secondary_button_style)
        };

        let left_main = column![
            container(
                column![
                    text("ROOM SEATS (Click 'Sit Here' to join a seat)")
                        .size(13)
                        .color(TEXT_MUTED),
                    seat_col,
                    horizontal_rule(1),
                    spectators_row,
                ]
                .spacing(8)
            )
            .padding(14)
            .width(Length::Fill)
            .style(panel_style),
            settings_box,
            bots_box,
            ready_btn,
        ]
        .spacing(12)
        .width(Length::FillPortion(7))
        .height(Length::Fill);

        let right_col = column![self.view_chat_panel()]
            .width(Length::FillPortion(3))
            .height(Length::Fill);

        let mut content = column![header].height(Length::Fill);
        if let Some(err) = &self.status_error {
            content = content.push(self.view_error_banner(err));
        }
        content = content.push(
            container(row![left_main, right_col].spacing(14).height(Length::Fill))
                .padding(14)
                .height(Length::Fill),
        );
        content.into()
    }

    fn view_game(&self) -> Element<'_, Message> {
        let Some(view) = &self.game_view else {
            return container(text("Waiting for initial game state...").size(16).color(TEXT_MUTED))
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into();
        };

        let rid = self
            .current_room
            .as_ref()
            .and_then(|r| r["room_id"].as_u64())
            .unwrap_or(0);
        let round = view["round"].as_u64().unwrap_or(1);
        let goal = view["winning_score"].as_u64().unwrap_or(15);
        let phase = view["phase"].as_str().unwrap_or("MAIN");
        let curr = view["current_player"].as_str().unwrap_or("-");
        let is_over = view["is_over"].as_bool().unwrap_or(false) || self.game_over_summary.is_some();
        let final_round = view["final_round"].as_bool().unwrap_or(false);
        let is_delegated = self.delegated_model.is_some();
        let my_turn = !is_over && !is_delegated && curr == self.username;

        let me_opt = view["players"]
            .as_array()
            .and_then(|arr| arr.iter().find(|p| p["name"].as_str() == Some(self.username.as_str())));
        let is_spectator = me_opt.is_none();

        // 1. Top Header Bar (matching concept art)
        let turn_text = if is_over {
            "MATCH FINISHED".to_string()
        } else if is_spectator {
            format!("SPECTATING  ·  Turn: {curr} ({phase})")
        } else if let Some(model) = &self.delegated_model {
            format!("AUTO-PLAY: {model}  (Turn: {curr})")
        } else if my_turn {
            format!("YOUR TURN ({phase})")
        } else {
            format!("Turn: {curr} ({phase})")
        };
        let turn_pill = container(text(turn_text).size(13))
            .padding([6, 18])
            .style(pill_style(
                if is_over {
                    EMERALD_BG
                } else if is_spectator || is_delegated {
                    Color::from_rgb(0.08, 0.21, 0.29)
                } else if my_turn {
                    GOLD
                } else {
                    BG_CARD
                },
                if is_over {
                    EMERALD
                } else if is_spectator || is_delegated {
                    CYAN
                } else if my_turn {
                    TEXT_DARK
                } else {
                    TEXT_PRIMARY
                },
                if is_spectator || is_delegated {
                    CYAN
                } else if my_turn {
                    GOLD_BRIGHT
                } else {
                    BORDER_SUBTLE
                },
            ));

        let timer_badge = if self.turn_timeout_sec > 0 {
            format!("Timer: {}s", self.turn_timeout_sec)
        } else {
            "Timer: ∞".to_string()
        };
        let round_label = if final_round {
            format!("Room #{rid}  ·  Round {round} [FINAL]  ·  Goal: {goal} pts")
        } else {
            format!("Room #{rid}  ·  Round {round}  ·  Goal: {goal} pts")
        };

        let header = container(
            row![
                text("SPLENDOR RUST").size(18).color(GOLD_BRIGHT),
                Space::with_width(12),
                text(round_label).size(13).color(if final_round {
                    DANGER
                } else {
                    TEXT_MUTED
                }),
                Space::with_width(Length::Fill),
                turn_pill,
                Space::with_width(Length::Fill),
                container(text(timer_badge).size(12).color(TEXT_MUTED))
                    .padding([5, 10])
                    .style(pill_style(BG_CARD, TEXT_MUTED, BORDER_SUBTLE)),
                button(text(if is_spectator { "Leave Watch" } else { "Leave" }).size(12))
                    .padding([6, 12])
                    .style(danger_button_style)
                    .on_press(Message::LeaveRoom),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([10, 16])
        .width(Length::Fill)
        .style(header_style);

        // 2. Nobles Strip
        let eligible_nobles: Vec<u64> = view["eligible_nobles"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default();

        let mut nobles_row = Row::new().spacing(12).align_y(Alignment::Center);
        for (idx, n) in view["nobles"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let n_num = (idx + 1) as u64;
            let pts = n["points"].as_u64().unwrap_or(3);
            let is_elig = my_turn && phase == "CHOOSE_NOBLE" && eligible_nobles.contains(&n_num);

            let mut cost_row = Row::new().spacing(4);
            if let Some(costs) = n["cost"].as_array() {
                for (c, v) in costs.iter().enumerate() {
                    let amt = v.as_u64().unwrap_or(0);
                    if amt > 0 && c < 5 {
                        cost_row = cost_row.push(
                            container(
                                text(format!("{amt}{}", GEM_CODES[c]))
                                    .size(11)
                                    .color(gem_text_color(c)),
                            )
                            .padding([2, 6])
                            .style(gem_dot_style(c)),
                        );
                    }
                }
            }

            let mut n_col = column![
                row![
                    text(format!("+{pts} pt")).size(14).color(GOLD_BRIGHT),
                    Space::with_width(Length::Fill),
                    text(format!("#{n_num}")).size(11).color(TEXT_MUTED),
                ],
                cost_row,
            ]
            .spacing(6);

            if is_elig {
                n_col = n_col.push(
                    button(text("Claim").size(11))
                        .padding([3, 10])
                        .style(gold_button_style)
                        .on_press(Message::ChooseNoble(n_num)),
                );
            }

            nobles_row = nobles_row.push(
                container(n_col)
                    .padding([8, 12])
                    .width(Length::Fixed(152.0))
                    .style(noble_card_style(is_elig)),
            );
        }

        let nobles_strip = container(
            column![
                text("NOBLES").size(11).color(TEXT_MUTED),
                nobles_row,
            ]
            .spacing(6)
            .align_x(Alignment::Center),
        )
        .padding([8, 14])
        .width(Length::Fill)
        .style(panel_style);

        // 3. 3-Tier Development Card Market
        let can_reserve = my_turn
            && phase == "MAIN"
            && me_opt
                .and_then(|m| m["reserved"].as_array())
                .map(|r| r.len() < 3)
                .unwrap_or(false);

        let mut tiers_col = Column::new().spacing(10);
        for tier in [3u64, 2u64, 1u64] {
            let t_key = tier.to_string();
            let deck_left = view["decks"][&t_key].as_u64().unwrap_or(0);
            let dots = match tier {
                3 => "• • •",
                2 => "• •",
                _ => "•",
            };

            let deck_btn = button(
                column![
                    text(format!("Tier {tier}")).size(13).color(TEXT_PRIMARY),
                    text(dots).size(14).color(GOLD),
                    text(format!("({deck_left})")).size(11).color(TEXT_MUTED),
                ]
                .spacing(4)
                .align_x(Alignment::Center)
                .width(Length::Fill),
            )
            .width(Length::Fixed(78.0))
            .height(Length::Fixed(106.0))
            .padding(8)
            .style(secondary_button_style)
            .on_press_maybe((can_reserve && deck_left > 0).then_some(Message::ReserveBoardCard(tier, None)));

            let mut tier_row = Row::new().spacing(10).align_y(Alignment::Center);
            tier_row = tier_row.push(deck_btn);

            let cards = view["board"][&t_key]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for slot_idx in 0..4usize {
                if let Some(card) = cards.get(slot_idx) {
                    let slot_num = (slot_idx + 1) as u64;
                    let bonus = card["bonus"].as_u64().unwrap_or(0) as usize;
                    let pts = card["points"].as_u64().unwrap_or(0);
                    let affordable = my_turn
                        && phase == "MAIN"
                        && me_opt.map(|m| can_afford_card(m, card)).unwrap_or(false);

                    let bonus_badge = container(
                        text(GEM_CODES[bonus.min(4)])
                            .size(12)
                            .color(gem_text_color(bonus)),
                    )
                    .padding([3, 8])
                    .style(gem_dot_style(bonus));

                    let mut cost_pills = Row::new().spacing(4);
                    if let Some(costs) = card["cost"].as_array() {
                        for (c, v) in costs.iter().enumerate() {
                            let amt = v.as_u64().unwrap_or(0);
                            if amt > 0 && c < 5 {
                                cost_pills = cost_pills.push(
                                    container(
                                        text(format!("{amt}")).size(11).color(gem_text_color(c)),
                                    )
                                    .padding([2, 6])
                                    .style(gem_dot_style(c)),
                                );
                            }
                        }
                    }

                    let action_btns = row![
                        button(text("Buy").size(11))
                            .padding([3, 10])
                            .style(if affordable {
                                emerald_button_style
                            } else {
                                secondary_button_style
                            })
                            .on_press_maybe(affordable.then_some(Message::BuyBoardCard(tier, slot_num))),
                        button(text("Rsv").size(11))
                            .padding([3, 8])
                            .style(secondary_button_style)
                            .on_press_maybe(
                                can_reserve.then_some(Message::ReserveBoardCard(tier, Some(slot_num)))
                            ),
                    ]
                    .spacing(6);

                    let card_widget = container(
                        column![
                            row![
                                text(format!("{pts}")).size(20).color(if pts > 0 {
                                    GOLD_BRIGHT
                                } else {
                                    TEXT_MUTED
                                }),
                                Space::with_width(Length::Fill),
                                bonus_badge,
                            ]
                            .align_y(Alignment::Center),
                            Space::with_height(Length::Fill),
                            row![
                                cost_pills,
                                Space::with_width(Length::Fill),
                                action_btns,
                            ]
                            .align_y(Alignment::Center),
                        ]
                        .spacing(6)
                        .height(Length::Fill),
                    )
                    .padding([8, 10])
                    .width(Length::Fill)
                    .height(Length::Fixed(106.0))
                    .style(dev_card_style(bonus, affordable));

                    tier_row = tier_row.push(card_widget);
                } else {
                    tier_row = tier_row.push(
                        container(text("Empty").size(12).color(TEXT_MUTED))
                            .width(Length::Fill)
                            .height(Length::Fixed(106.0))
                            .center_x(Length::Fill)
                            .center_y(Length::Fill)
                            .style(panel_style),
                    );
                }
            }
            tiers_col = tiers_col.push(tier_row);
        }

        // Auto-Play / Delegation bar (live toggle during match)
        let mut auto_row = Row::new().spacing(8).align_y(Alignment::Center);
        if !is_over {
            if let Some(model) = &self.delegated_model {
                auto_row = auto_row
                    .push(
                        text(format!(
                            "Auto-Play active: delegated to '{model}' — watching live moves..."
                        ))
                        .size(12)
                        .color(CYAN),
                    )
                    .push(Space::with_width(Length::Fill))
                    .push(
                        button(text("Stop Auto-Play").size(12))
                            .padding([5, 12])
                            .style(danger_button_style)
                            .on_press(Message::StopDelegate),
                    );
            } else {
                auto_row = auto_row.push(text("Auto-Play (Delegate):").size(12).color(TEXT_MUTED));
                for b in &self.available_bots {
                    let bid = b["id"].as_u64().unwrap_or(0);
                    let bname = b["name"].as_str().unwrap_or("bot");
                    auto_row = auto_row.push(
                        button(text(format!("#{bid} {bname}")).size(11))
                            .padding([4, 10])
                            .style(secondary_button_style)
                            .on_press(Message::DelegateTo(bid.to_string())),
                    );
                }
                auto_row = auto_row
                    .push(Space::with_width(Length::Fill))
                    .push(
                        button(text("Refresh Bots").size(11))
                            .padding([4, 9])
                            .style(secondary_button_style)
                            .on_press(Message::FetchBots),
                    );
            }
        }

        // 4. Optional Sub-Phase Banner (DISCARD_GEMS or CHOOSE_NOBLE or Game Over)
        let mut board_col = column![nobles_strip, tiers_col].spacing(10);
        if !is_over && !is_spectator {
            board_col = board_col.push(
                container(auto_row)
                    .padding([6, 12])
                    .width(Length::Fill)
                    .style(panel_style),
            );
        }

        if let Some(summary) = &self.game_over_summary {
            board_col = board_col.push(
                container(
                    row![
                        text(summary).size(15).color(GOLD_BRIGHT),
                        Space::with_width(Length::Fill),
                        button(text("Return to Waiting Room").size(13))
                            .padding([7, 16])
                            .style(gold_button_style)
                            .on_press(Message::ReturnToRoomAfterGame),
                    ]
                    .align_y(Alignment::Center),
                )
                .padding([10, 16])
                .width(Length::Fill)
                .style(noble_card_style(true)),
            );
        } else if my_turn && phase == "DISCARD_GEMS" {
            let excess = view["excess_gems"].as_u64().unwrap_or(1);
            let mut disc_row = Row::new().spacing(8).align_y(Alignment::Center);
            disc_row = disc_row.push(
                text(format!("Token cap exceeded! Discard {excess} token(s):"))
                    .size(13)
                    .color(GOLD_BRIGHT),
            );
            for c in 0..6usize {
                let held = if c < 5 {
                    me_opt.and_then(|m| m["gems"][c].as_u64()).unwrap_or(0)
                } else {
                    me_opt.and_then(|m| m["gold"].as_u64()).unwrap_or(0)
                };
                if held > 0 {
                    disc_row = disc_row.push(
                        button(text(format!("-1 {} ({held})", GEM_CODES[c])).size(12))
                            .padding([6, 12])
                            .style(gem_bank_button_style(c, 0))
                            .on_press(Message::DiscardGem(c)),
                    );
                }
            }
            board_col = board_col.push(
                container(disc_row)
                    .padding([8, 14])
                    .width(Length::Fill)
                    .style(noble_card_style(true)),
            );
        } else if my_turn && phase == "CHOOSE_NOBLE" {
            board_col = board_col.push(
                container(
                    text("Multiple Nobles qualify! Click 'Claim' on one of the highlighted Nobles above.")
                        .size(13)
                        .color(GOLD_BRIGHT),
                )
                .padding([8, 14])
                .width(Length::Fill)
                .style(noble_card_style(true)),
            );
        }

        // 5. Bottom Gem Bank & Action Bar
        let can_pick_gems = my_turn && phase == "MAIN";
        let mut bank_row = Row::new().spacing(10).align_y(Alignment::Center);
        for c in 0..5usize {
            let qty = view["bank"]["gems"][c].as_u64().unwrap_or(0);
            let sel = self.selected_gems.iter().filter(|&&x| x == c).count();
            let lbl = if sel > 0 {
                format!("{}\nx{qty} (+{sel})", GEM_CODES[c])
            } else {
                format!("{}\nx{qty}", GEM_CODES[c])
            };
            let clickable = can_pick_gems && qty > 0;
            bank_row = bank_row.push(
                button(
                    text(lbl)
                        .size(12)
                        .align_x(iced::alignment::Horizontal::Center)
                        .width(Length::Fill),
                )
                .width(Length::Fixed(62.0))
                .height(Length::Fixed(52.0))
                .padding(4)
                .style(gem_bank_button_style(c, sel))
                .on_press_maybe(clickable.then_some(Message::ToggleGem(c))),
            );
        }
        // Gold (Y): display-only gold badge (acquired via Reserve, cannot be taken directly)
        let gold_qty = view["bank"]["gold"].as_u64().unwrap_or(0);
        bank_row = bank_row.push(
            container(
                text(format!("Y (Rsv)\nx{gold_qty}"))
                    .size(11)
                    .align_x(iced::alignment::Horizontal::Center)
                    .color(if gold_qty > 0 { TEXT_DARK } else { TEXT_MUTED }),
            )
            .width(Length::Fixed(68.0))
            .height(Length::Fixed(52.0))
            .center_x(Length::Fixed(68.0))
            .center_y(Length::Fixed(52.0))
            .style(pill_style(
                if gold_qty > 0 {
                    gem_color(5)
                } else {
                    BG_CARD
                },
                if gold_qty > 0 { TEXT_DARK } else { TEXT_MUTED },
                GOLD_BRIGHT,
            )),
        );

        if is_spectator {
            bank_row = bank_row.push(Space::with_width(Length::Fill)).push(
                container(
                    text("Spectating live match (read-only)")
                        .size(12)
                        .color(CYAN),
                )
                .padding([8, 14])
                .style(pill_style(
                    Color::from_rgb(0.08, 0.21, 0.29),
                    CYAN,
                    CYAN,
                )),
            );
        } else {
            let sel_preview = if self.selected_gems.is_empty() {
                "Take Gems".to_string()
            } else {
                let picked: Vec<&str> = self.selected_gems.iter().map(|&i| GEM_CODES[i]).collect();
                format!("Take [{}]", picked.join(" "))
            };

            bank_row = bank_row
                .push(Space::with_width(Length::Fill))
                .push(
                    button(text(sel_preview).size(13))
                        .padding([10, 18])
                        .style(gold_button_style)
                        .on_press_maybe(
                            (can_pick_gems && !self.selected_gems.is_empty())
                                .then_some(Message::ConfirmTakeGems),
                        ),
                )
                .push(
                    button(text("Clear").size(12))
                        .padding([10, 12])
                        .style(secondary_button_style)
                        .on_press_maybe(
                            (!self.selected_gems.is_empty()).then_some(Message::ClearSelectedGems),
                        ),
                )
                .push(
                    button(text("Pass").size(13))
                        .padding([10, 14])
                        .style(secondary_button_style)
                        .on_press_maybe(can_pick_gems.then_some(Message::PassTurn)),
                );
        }

        let bank_bar = container(bank_row)
            .padding([10, 14])
            .width(Length::Fill)
            .style(panel_style);

        board_col = board_col.push(Space::with_height(Length::Fill)).push(bank_bar);

        let left_board = container(board_col)
            .width(Length::FillPortion(72))
            .height(Length::Fill);

        // 6. Right Sidebar: Players + Event Log & Chat
        let mut players_col = Column::new().spacing(8);
        for p in view["players"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let pname = p["name"].as_str().unwrap_or("?");
            let is_me = pname == self.username;
            let is_turn = !is_over && pname == curr;
            let score = p["score"].as_u64().unwrap_or(0);
            let pcards = p["purchased_count"].as_u64().unwrap_or(0);
            let tokens = p["total_tokens"].as_u64().unwrap_or(0);
            let gold = p["gold"].as_u64().unwrap_or(0);

            let seat_opt = self
                .current_room
                .as_ref()
                .and_then(|r| r["players"].as_array())
                .and_then(|arr| arr.iter().find(|s| s["name"].as_str() == Some(pname)));
            let is_bot_seat = seat_opt
                .and_then(|s| s["is_bot"].as_bool())
                .unwrap_or(false);
            let del_model = seat_opt.and_then(|s| s["delegate_model"].as_str());

            let display_name = match (is_me, is_bot_seat, del_model) {
                (true, _, Some(dm)) => format!("{pname} (YOU) [AUTO: {dm}]"),
                (true, _, None) => format!("{pname} (YOU)"),
                (false, true, _) => format!("{pname} [BOT]"),
                (false, false, Some(dm)) => format!("{pname} [AUTO: {dm}]"),
                (false, false, None) => pname.to_string(),
            };

            // Gem+Bonus badges row (`gem+card` directly below color tag)
            let mut gem_row = Row::new().spacing(6);
            for c in 0..5usize {
                let g = p["gems"][c].as_u64().unwrap_or(0);
                let b = p["bonuses"][c].as_u64().unwrap_or(0);
                gem_row = gem_row.push(
                    column![
                        container(text(GEM_CODES[c]).size(10).color(gem_text_color(c)))
                            .padding([2, 6])
                            .style(gem_dot_style(c)),
                        text(format!("{g}+{b}")).size(11).color(if b > 0 || g > 0 {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        }),
                    ]
                    .spacing(2)
                    .align_x(Alignment::Center),
                );
            }
            gem_row = gem_row.push(
                column![
                    container(text("Y").size(10).color(gem_text_color(5)))
                        .padding([2, 6])
                        .style(gem_dot_style(5)),
                    text(format!("{gold}")).size(11).color(if gold > 0 {
                        GOLD_BRIGHT
                    } else {
                        TEXT_MUTED
                    }),
                ]
                .spacing(2)
                .align_x(Alignment::Center),
            );

            // Reserved cards row
            let mut rsv_row = Row::new().spacing(6);
            if let Some(rsv_arr) = p["reserved"].as_array() {
                for (r_idx, rc) in rsv_arr.iter().enumerate() {
                    let r_num = (r_idx + 1) as u64;
                    if rc["hidden"].as_bool().unwrap_or(false) {
                        let t = rc["tier"].as_u64().unwrap_or(1);
                        rsv_row = rsv_row.push(
                            container(text(format!("R{r_num}: Blind T{t}")).size(10).color(TEXT_MUTED))
                                .padding([3, 7])
                                .style(pill_style(BG_OBSIDIAN, TEXT_MUTED, BORDER_SUBTLE)),
                        );
                    } else {
                        let t = rc["tier"].as_u64().unwrap_or(1);
                        let b = rc["bonus"].as_u64().unwrap_or(0) as usize;
                        let pts = rc["points"].as_u64().unwrap_or(0);
                        let cost_str = brief_cost_text(&rc["cost"]);
                        let can_redeem = is_me
                            && my_turn
                            && phase == "MAIN"
                            && me_opt.map(|m| can_afford_card(m, rc)).unwrap_or(false);

                        let chip_text = format!(
                            "R{r_num}: T{t} {} {pts}pt ({cost_str})",
                            GEM_CODES[b.min(4)]
                        );
                        if is_me {
                            rsv_row = rsv_row.push(
                                button(text(chip_text).size(10))
                                    .padding([3, 7])
                                    .style(if can_redeem {
                                        emerald_button_style
                                    } else {
                                        secondary_button_style
                                    })
                                    .on_press_maybe(can_redeem.then_some(Message::RedeemReserved(r_num))),
                            );
                        } else {
                            rsv_row = rsv_row.push(
                                container(text(chip_text).size(10).color(TEXT_PRIMARY))
                                    .padding([3, 7])
                                    .style(pill_style(BG_OBSIDIAN, TEXT_PRIMARY, gem_color(b))),
                            );
                        }
                    }
                }
            }

            let mut p_card_col = column![
                row![
                    text(display_name).size(13).color(if is_turn {
                        GOLD_BRIGHT
                    } else if is_me {
                        CYAN
                    } else {
                        TEXT_PRIMARY
                    }),
                    Space::with_width(Length::Fill),
                    text(format!("{score} pt · {pcards}c")).size(13).color(GOLD_BRIGHT),
                    text(format!("  {tokens}/10")).size(11).color(if tokens >= 10 {
                        DANGER
                    } else {
                        TEXT_MUTED
                    }),
                ]
                .align_y(Alignment::Center),
                gem_row,
            ]
            .spacing(6);

            if !p["reserved"].as_array().map(|a| a.is_empty()).unwrap_or(true) {
                p_card_col = p_card_col.push(scrollable(rsv_row).direction(
                    scrollable::Direction::Horizontal(scrollable::Scrollbar::new().width(3).scroller_width(3)),
                ));
            }

            players_col = players_col.push(
                container(p_card_col)
                    .padding([8, 10])
                    .width(Length::Fill)
                    .style(player_card_style(is_turn, is_me)),
            );
        }

        let game_spectators: Vec<String> = self
            .current_room
            .as_ref()
            .and_then(|r| r["spectators"].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| s["name"].as_str())
                    .map(|n| {
                        if n == self.username {
                            format!("{n} (YOU)")
                        } else {
                            n.to_string()
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut players_panel_col = column![
            text("PLAYERS").size(12).color(TEXT_MUTED),
            scrollable(players_col).height(Length::FillPortion(5)),
        ]
        .spacing(6);

        if !game_spectators.is_empty() {
            players_panel_col = players_panel_col.push(
                text(format!(
                    "Spectators ({}): {}",
                    game_spectators.len(),
                    game_spectators.join(", ")
                ))
                .size(11)
                .color(CYAN),
            );
        }

        let players_panel = container(players_panel_col)
            .padding(12)
            .width(Length::Fill)
            .height(Length::FillPortion(55))
            .style(panel_style);

        let right_sidebar = column![players_panel, self.view_chat_panel()]
            .spacing(10)
            .width(Length::FillPortion(28))
            .height(Length::Fill);

        let mut root = column![header].height(Length::Fill);
        if let Some(err) = &self.status_error {
            root = root.push(self.view_error_banner(err));
        }
        root = root.push(
            container(
                row![left_board, right_sidebar]
                    .spacing(12)
                    .height(Length::Fill),
            )
            .padding(12)
            .height(Length::Fill),
        );
        root.into()
    }

    fn view_chat_panel(&self) -> Element<'_, Message> {
        let mut log_col = Column::new().spacing(4);
        for line in self.logs.iter().rev().take(60).rev() {
            let color = if line.starts_with("[Rejected]") || line.starts_with("[Disconnected]") {
                DANGER
            } else if line.starts_with("===") {
                GOLD_BRIGHT
            } else if line.starts_with('*') {
                TEXT_PRIMARY
            } else {
                TEXT_MUTED
            };
            log_col = log_col.push(text(line).size(12).color(color));
        }

        let input_row = row![
            text_input("Chat or /w <user> <msg>...", &self.chat_input)
                .on_input(Message::ChatInputChanged)
                .on_submit(Message::SendChat)
                .padding(8)
                .size(12)
                .style(dark_input_style),
            button(text("Send").size(12))
                .padding([8, 12])
                .style(secondary_button_style)
                .on_press(Message::SendChat),
        ]
        .spacing(6)
        .align_y(Alignment::Center);

        container(
            column![
                text("EVENT LOG & CHAT").size(12).color(TEXT_MUTED),
                horizontal_rule(1),
                scrollable(log_col).height(Length::Fill),
                input_row,
            ]
            .spacing(8),
        )
        .padding(Padding::from([10, 12]))
        .width(Length::Fill)
        .height(Length::FillPortion(45))
        .style(panel_style)
        .into()
    }

    fn view_error_banner<'a>(&self, msg: &'a str) -> Element<'a, Message> {
        container(text(msg).size(12).color(DANGER))
            .padding([6, 16])
            .width(Length::Fill)
            .style(pill_style(
                Color::from_rgb(0.24, 0.08, 0.10),
                DANGER,
                DANGER,
            ))
            .into()
    }
}

fn server_event_stream(rx_holder: EventRx) -> impl futures::Stream<Item = Message> {
    iced::stream::channel(64, move |mut output| async move {
        let maybe_rx = rx_holder.lock().await.take();
        let Some(mut rx) = maybe_rx else {
            futures::future::pending::<()>().await;
            return;
        };
        while let Some((event, data)) = rx.recv().await {
            if output.send(Message::ServerEvent(event, data)).await.is_err() {
                break;
            }
        }
        futures::future::pending::<()>().await;
    })
}

fn can_afford_card(me: &Value, card: &Value) -> bool {
    let mut gold_needed = 0u64;
    for c in 0..5usize {
        let cost = card["cost"][c].as_u64().unwrap_or(0);
        let bonus = me["bonuses"][c].as_u64().unwrap_or(0);
        let gems = me["gems"][c].as_u64().unwrap_or(0);
        let eff = cost.saturating_sub(bonus);
        if eff > gems {
            gold_needed += eff - gems;
        }
    }
    gold_needed <= me["gold"].as_u64().unwrap_or(0)
}

fn brief_cost_text(cost: &Value) -> String {
    let Some(arr) = cost.as_array() else {
        return "0".to_string();
    };
    let parts: Vec<String> = arr
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            let n = v.as_u64().unwrap_or(0);
            if n > 0 && i < 5 {
                Some(format!("{n}{}", GEM_CODES[i]))
            } else {
                None
            }
        })
        .collect();
    if parts.is_empty() {
        "FREE".to_string()
    } else {
        parts.join(" ")
    }
}
