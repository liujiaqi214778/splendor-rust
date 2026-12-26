//! Native Rust desktop GUI client powered by `iced` (feature = `gui`).
//!
//! Shares `crate::net::NetworkClient` and `boardgame-protocol` v2.0 with the pure CLI client.
//! Zero game rules live here—all validation and state transitions remain on `boardgame-server`.

mod board;
mod theme;

use std::sync::Arc;

use futures::SinkExt;
use iced::widget::{
    Column, Space, button, column, container, horizontal_rule, row, scrollable, text, text_input,
};
use iced::{Alignment, Color, Element, Length, Padding, Size, Subscription, Task, Theme};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc};

use crate::net::NetworkClient;
use crate::render::format_room_config;
use theme::{
    BG_OBSIDIAN, CYAN, CYAN_BG, DANGER, DANGER_BG, EMERALD, EMERALD_BG, GEM_CODES, GOLD,
    GOLD_BRIGHT, GOLD_DARK, TEXT_MUTED, TEXT_PRIMARY, app_theme, danger_button_style,
    dark_input_style, emerald_button_style, gold_button_style, header_style, panel_style,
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

pub(super) struct App {
    screen: Screen,
    // Connection / Login
    host_input: String,
    port_input: String,
    name_input: String,
    pub(super) username: String,
    connecting: bool,
    status_error: Option<String>,
    net: Option<NetworkClient>,
    event_rx: EventRx,
    session_gen: u64,
    // Lobby & Room
    lobby: Option<Value>,
    pub(super) current_room: Option<Value>,
    seat: Option<usize>,
    ready: bool,
    pub(super) delegated_model: Option<String>,
    timeout_input: String,
    target_score_input: String,
    pub(super) available_bots: Vec<Value>,
    // Active Game
    active_game: Option<String>,
    pub(super) game_view: Option<Value>,
    pub(super) game_over_summary: Option<String>,
    pub(super) turn_timeout_sec: u64,
    pub(super) selected_gems: Vec<usize>,
    pub(super) inspected_player: Option<String>,
    // Sidebar feed & chat
    logs: Vec<String>,
    chat_input: String,
}

#[derive(Debug, Clone)]
pub(super) enum Message {
    // Login
    HostChanged(String),
    PortChanged(String),
    NameChanged(String),
    ConnectPressed,
    Connected(Result<(NetworkClient, Value, String), String>),
    DisconnectPressed,
    // Server push event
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
    // Gameplay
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
    ToggleInspectPlayer(String),
    CloseInspectPlayer,
    ReturnToRoomAfterGame,
    // Chat
    ChatInputChanged(String),
    SendChat,
    ChatSent(Result<Value, String>),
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
            inspected_player: None,
            logs: Vec::new(),
            chat_input: String::new(),
        };
        let task = if auto_connect { app.start_connect() } else { Task::none() };
        (app, task)
    }

    fn title(&self) -> String {
        match self.screen {
            Screen::Login => "Splendor Rust — Connect".to_string(),
            Screen::Lobby => format!("Splendor Rust — Lobby ({})", self.username),
            Screen::Room => {
                let rid = self.current_room.as_ref().and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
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
            Subscription::run_with_id(self.session_gen, server_event_stream(self.event_rx.clone()))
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

    fn reset_game_state(&mut self) {
        self.active_game = None;
        self.game_view = None;
        self.game_over_summary = None;
        self.selected_gems.clear();
        self.inspected_player = None;
    }

    fn reset_room_state(&mut self) {
        self.current_room = None;
        self.seat = None;
        self.ready = false;
        self.delegated_model = None;
        self.reset_game_state();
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
        for p in json_slice(&room["players"]) {
            if p["name"].as_str() == Some(self.username.as_str()) {
                self.seat = p["seat"].as_u64().map(|n| n as usize);
                self.ready = p["ready"].as_bool().unwrap_or(false);
                self.delegated_model = p["delegate_model"].as_str().map(String::from);
            }
        }
        self.current_room = Some(room);
    }

    fn rpc(
        &self,
        action: &'static str,
        data: Value,
        map: fn(Result<Value, String>) -> Message,
    ) -> Task<Message> {
        let Some(net) = self.net.clone() else {
            return Task::none();
        };
        Task::perform(
            async move { net.request(action, data).await.map_err(|e| e.to_string()) },
            map,
        )
    }

    fn spawn_game_action(&mut self, action: Value) -> Task<Message> {
        self.status_error = None;
        self.rpc("game.action", json!({ "action": action }), Message::ActionResult)
    }

    fn apply_room_result(
        &mut self,
        res: Result<Value, String>,
        log_err: bool,
        on_ok: impl FnOnce(&mut Self, &Value),
    ) -> Task<Message> {
        match res {
            Ok(data) => {
                if let Some(r) = data.get("room") {
                    self.sync_room_state(r.clone());
                }
                self.status_error = None;
                on_ok(self, &data);
            }
            Err(e) => {
                if log_err {
                    self.push_log(format!("[Rejected] {e}"));
                }
                self.status_error = Some(e);
            }
        }
        Task::none()
    }

    fn start_connect(&mut self) -> Task<Message> {
        let host = self.host_input.trim().to_string();
        let Some(port) = self.port_input.trim().parse::<u16>().ok().filter(|&p| p > 0) else {
            self.status_error = Some("Port must be a valid number (1-65535).".to_string());
            return Task::none();
        };
        let uname = self.name_input.split_whitespace().collect::<Vec<_>>().join("_");
        if uname.is_empty() || uname.chars().count() > 15 {
            self.status_error = Some("Username must be 1-15 non-whitespace characters.".to_string());
            return Task::none();
        }

        self.connecting = true;
        self.status_error = None;
        let rx_holder = self.event_rx.clone();

        Task::perform(
            async move {
                let (net, rx) = NetworkClient::connect(&host, port).await.map_err(|e| e.to_string())?;
                let login_data = net.login(&uname).await.map_err(|e| e.to_string())?;
                let actual = login_data["name"].as_str().unwrap_or(&uname).to_string();
                *rx_holder.lock().await = Some(rx);
                Ok((net, login_data["lobby"].clone(), actual))
            },
            Message::Connected,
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
                if self.connecting { Task::none() } else { self.start_connect() }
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
                            "Connected to {}:{} as '{uname}'.",
                            self.host_input, self.port_input
                        ));
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::DisconnectPressed => {
                if let Some(net) = self.net.take() {
                    net.logout();
                }
                self.screen = Screen::Login;
                self.lobby = None;
                self.status_error = None;
                self.reset_room_state();
                Task::none()
            }
            Message::ServerEvent(event, data) => self.handle_server_event(&event, data),
            Message::RefreshLobby => self.rpc("lobby.state", json!({}), Message::LobbyLoaded),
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
            Message::CreateRoom => self.rpc("room.create", json!({ "game": "Splendor" }), Message::RoomEntered),
            Message::JoinRoom(room_id) => self.rpc("room.join", json!({ "room_id": room_id }), Message::RoomEntered),
            Message::RoomEntered(res) => match res {
                Ok(data) => {
                    let room_val = data["room"].clone();
                    let is_playing = room_val["status"].as_str() == Some("PLAYING");
                    let rid = room_val["room_id"].as_u64().unwrap_or(0);
                    self.sync_room_state(room_val);
                    self.game_over_summary = None;
                    self.selected_gems.clear();
                    self.status_error = None;
                    if is_playing {
                        self.screen = if self.game_view.is_some() { Screen::Game } else { Screen::Room };
                        self.push_log(format!("Entered Room #{rid} (spectating live match)."));
                    } else {
                        self.screen = Screen::Room;
                        self.active_game = None;
                        self.game_view = None;
                        self.push_log(format!(
                            "Entered Room #{rid} (spectating — pick an empty seat 1-4 to play)."
                        ));
                    }
                    self.rpc("bot.list", json!({}), Message::BotsLoaded)
                }
                Err(e) => {
                    self.status_error = Some(e);
                    Task::none()
                }
            },
            Message::LeaveRoom => self.rpc("room.leave", json!({}), Message::LeftRoom),
            Message::LeftRoom(res) => {
                match res {
                    Ok(data) => {
                        self.reset_room_state();
                        self.lobby = Some(data["lobby"].clone());
                        self.screen = Screen::Lobby;
                        self.status_error = None;
                        self.push_log(format!("Left Room #{}.", data["left_room_id"].as_u64().unwrap_or(0)));
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::SelectSeat(seat_opt) => self.rpc("room.seat", json!({ "seat": seat_opt }), Message::SeatUpdated),
            Message::SeatUpdated(res) => self.apply_room_result(res, false, |app, data| {
                match data["seat"].as_u64() {
                    Some(s) => app.push_log(format!("Seated at Seat #{s}.")),
                    None => app.push_log("Returned to the spectator area."),
                }
            }),
            Message::ToggleReady => self.rpc("room.ready", json!({}), Message::ReadyToggled),
            Message::ReadyToggled(res) => self.apply_room_result(res, false, |_, _| {}),
            Message::TimeoutInputChanged(s) => {
                self.timeout_input = s;
                Task::none()
            }
            Message::TargetScoreInputChanged(s) => {
                self.target_score_input = s;
                Task::none()
            }
            Message::ApplyRoomConfig => {
                let mut settings = serde_json::Map::new();
                if let Ok(t) = self.timeout_input.trim().parse::<u64>() {
                    settings.insert("turn_timeout".to_string(), json!(t));
                }
                if let Ok(sc) = self.target_score_input.trim().parse::<u64>() {
                    settings.insert("target_score".to_string(), json!(sc));
                }
                self.rpc("room.config", json!({ "settings": settings }), Message::ConfigUpdated)
            }
            Message::ConfigUpdated(res) => self.apply_room_result(res, false, |app, _| {
                app.push_log("Updated room settings.");
            }),
            Message::FetchBots => self.rpc("bot.list", json!({}), Message::BotsLoaded),
            Message::BotsLoaded(res) => {
                match res {
                    Ok(data) => self.available_bots = json_slice(&data["bots"]).to_vec(),
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::AddBot(target) => self.rpc("room.bot_add", json!({ "target": target }), Message::BotAdded),
            Message::BotAdded(res) => self.apply_room_result(res, false, |app, data| {
                app.push_log(format!(
                    "Added bot {} ({}).",
                    data["bot_name"].as_str().unwrap_or("Bot"),
                    data["model"].as_str().unwrap_or("?")
                ));
            }),
            Message::RemoveBot => self.rpc("room.bot_remove", json!({}), Message::BotRemoved),
            Message::BotRemoved(res) => self.apply_room_result(res, false, |app, data| {
                app.push_log(format!("Removed bot {}.", data["removed"].as_str().unwrap_or("Bot")));
            }),
            Message::ToggleGem(c_idx) => {
                self.toggle_gem(c_idx);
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
                    .drain(..)
                    .map(|i| GEM_CODES[i].to_lowercase())
                    .collect();
                self.spawn_game_action(json!({ "type": "take_gems", "colors": colors }))
            }
            Message::BuyBoardCard(tier, slot) => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "buy_board", "tier": tier, "slot": slot }))
            }
            Message::ReserveBoardCard(tier, slot) => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "reserve", "tier": tier, "slot": slot }))
            }
            Message::RedeemReserved(idx) => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "buy_reserved", "index": idx }))
            }
            Message::DiscardGem(c_idx) => {
                let code = GEM_CODES[c_idx.min(5)].to_lowercase();
                self.spawn_game_action(json!({ "type": "discard_gems", "colors": [code] }))
            }
            Message::ChooseNoble(idx) => {
                self.spawn_game_action(json!({ "type": "choose_noble", "index": idx }))
            }
            Message::PassTurn => {
                self.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "pass" }))
            }
            Message::ActionResult(res) => {
                match res {
                    Ok(_) => self.status_error = None,
                    Err(e) => {
                        self.push_log(format!("[Rejected] {e}"));
                        self.status_error = Some(e);
                    }
                }
                Task::none()
            }
            Message::DelegateTo(target) => {
                self.selected_gems.clear();
                self.rpc("game.delegate", json!({ "target": target }), Message::DelegateUpdated)
            }
            Message::StopDelegate => self.rpc("game.delegate", json!({ "off": true }), Message::DelegateUpdated),
            Message::DelegateUpdated(res) => self.apply_room_result(res, true, |_, _| {}),
            Message::ToggleInspectPlayer(name) => {
                self.inspected_player = (self.inspected_player.as_deref() != Some(name.as_str())).then_some(name);
                Task::none()
            }
            Message::CloseInspectPlayer => {
                self.inspected_player = None;
                Task::none()
            }
            Message::ReturnToRoomAfterGame => {
                self.reset_game_state();
                self.screen = Screen::Room;
                Task::none()
            }
            Message::ChatInputChanged(s) => {
                self.chat_input = s;
                Task::none()
            }
            Message::SendChat => self.send_chat(),
            Message::ChatSent(res) => {
                if let Err(e) = res {
                    self.status_error = Some(e);
                }
                Task::none()
            }
        }
    }

    fn toggle_gem(&mut self, c_idx: usize) {
        if c_idx >= 5 {
            return;
        }
        let bank_qty = self
            .game_view
            .as_ref()
            .and_then(|v| v["bank"]["gems"][c_idx].as_u64())
            .unwrap_or(0);
        if bank_qty == 0 {
            return;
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
            if self.selected_gems.len() == 2 && self.selected_gems[0] == self.selected_gems[1] {
                self.selected_gems.clear();
            }
            if self.selected_gems.len() < 3 {
                self.selected_gems.push(c_idx);
            }
        }
    }

    fn send_chat(&mut self) -> Task<Message> {
        let msg = self.chat_input.trim().to_string();
        self.chat_input.clear();
        if msg.is_empty() {
            return Task::none();
        }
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
        self.rpc("chat.send", payload, Message::ChatSent)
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
                self.inspected_player = None;
                self.screen = Screen::Game;
                self.push_log(format!("=== {gname} Match Started ==="));
                if self.available_bots.is_empty() {
                    return self.rpc("bot.list", json!({}), Message::BotsLoaded);
                }
            }
            "game.state" => {
                for ev in json_slice(&data["events"]) {
                    if let Some(msg) = ev["message"].as_str() {
                        self.push_log(format!("* {msg}"));
                    }
                }
                if let Some(t) = data["turn_timeout_sec"].as_u64() {
                    self.turn_timeout_sec = t;
                }
                if let Some(view) = data.get("view") {
                    self.game_view = Some(view.clone());
                    if self.screen != Screen::Game {
                        let g = data["game"].as_str().or_else(|| view["game"].as_str()).unwrap_or("Splendor");
                        self.active_game = Some(g.to_string());
                        self.screen = Screen::Game;
                    }
                }
            }
            "game.timer_warning" => {
                let secs = data["seconds_left"].as_u64().unwrap_or(10);
                self.push_log(format!("[Timer] {secs}s remaining on your turn!"));
            }
            "game.ended" => {
                let summary = data["result"]["summary"].as_str().unwrap_or("Match ended.").to_string();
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
                let reason = data["reason"].as_str().unwrap_or("Disconnected from server").to_string();
                self.net = None;
                self.inspected_player = None;
                self.screen = Screen::Login;
                self.status_error = Some(reason.clone());
                self.push_log(format!("[Disconnected] {reason}"));
            }
            _ => {}
        }
        Task::none()
    }

    // ======================================================================
    // Shared View Shell & Screens (Login / Lobby / Room / Chat)
    // ======================================================================

    fn view(&self) -> Element<'_, Message> {
        let body = match self.screen {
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

    pub(super) fn view_page_shell<'a>(
        &'a self,
        header: Element<'a, Message>,
        body: Element<'a, Message>,
        pad: u16,
    ) -> Element<'a, Message> {
        let mut root = column![header].height(Length::Fill);
        if let Some(err) = &self.status_error {
            root = root.push(
                container(text(err).size(12).color(DANGER))
                    .padding([6, 16])
                    .width(Length::Fill)
                    .style(pill_style(DANGER_BG, DANGER, DANGER)),
            );
        }
        root.push(container(body).padding(pad).height(Length::Fill)).into()
    }

    fn view_login(&self) -> Element<'_, Message> {
        let field = |label: &'static str, ph: &'static str, val: &str, on_in: fn(String) -> Message| {
            column![
                text(label).size(12).color(TEXT_MUTED),
                text_input(ph, val)
                    .on_input(on_in)
                    .on_submit(Message::ConnectPressed)
                    .padding(10)
                    .style(dark_input_style),
            ]
            .spacing(4)
        };

        let btn_label = if self.connecting { "Connecting..." } else { "Connect to Server" };
        let connect_btn = button(
            text(btn_label).size(15).width(Length::Fill).align_x(iced::alignment::Horizontal::Center),
        )
        .width(Length::Fill)
        .padding(12)
        .style(gold_button_style)
        .on_press_maybe((!self.connecting).then_some(Message::ConnectPressed));

        let mut form = column![
            text("SPLENDOR RUST").size(30).color(GOLD_BRIGHT),
            text("Native Rust Desktop GUI Client (Protocol v2.0)").size(14).color(TEXT_MUTED),
            Space::with_height(14),
            row![
                field("Server Host", "127.0.0.1", &self.host_input, Message::HostChanged).width(Length::FillPortion(3)),
                field("Port", "26104", &self.port_input, Message::PortChanged).width(Length::FillPortion(1)),
            ]
            .spacing(10),
            field("Username", "Your username (1-15 chars)", &self.name_input, Message::NameChanged),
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
                    .style(pill_style(DANGER_BG, DANGER, DANGER)),
            );
        }

        container(container(form).padding(28).style(panel_style))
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
                text(format!("Lobby  ·  Logged in as {}", self.username)).size(14).color(TEXT_MUTED),
                Space::with_width(Length::Fill),
                button(text("Refresh").size(13)).padding([7, 14]).style(secondary_button_style).on_press(Message::RefreshLobby),
                button(text("+ New Splendor Room").size(13)).padding([7, 14]).style(gold_button_style).on_press(Message::CreateRoom),
                button(text("Disconnect").size(13)).padding([7, 14]).style(danger_button_style).on_press(Message::DisconnectPressed),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([12, 18])
        .width(Length::Fill)
        .style(header_style);

        let rooms = self.lobby.as_ref().map(|l| json_slice(&l["rooms"])).unwrap_or(&[]);
        let mut room_list = Column::new().spacing(10);
        if rooms.is_empty() {
            room_list = room_list.push(
                text("No rooms yet — click '+ New Splendor Room' to open one.").size(14).color(TEXT_MUTED),
            );
        } else {
            for r in rooms {
                room_list = room_list.push(view_lobby_room_card(r));
            }
        }

        let left_panel = container(
            column![
                text(format!("GAME ROOMS ({})", rooms.len())).size(13).color(TEXT_MUTED),
                scrollable(room_list).height(Length::Fill),
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::FillPortion(7))
        .height(Length::Fill)
        .style(panel_style);

        let players = self.lobby.as_ref().map(|l| json_slice(&l["players"])).unwrap_or(&[]);
        let mut p_col = Column::new().spacing(6);
        for p in players {
            let pname = p["name"].as_str().unwrap_or("?");
            let st = p["status"].as_str().unwrap_or("LOBBY");
            let rtag = p["room_id"].as_u64().map(|id| format!(" #{id}")).unwrap_or_default();
            let is_me = pname == self.username;
            p_col = p_col.push(
                row![
                    text(if is_me { format!("{pname} (YOU)") } else { pname.to_string() })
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
                text(format!("ONLINE PLAYERS ({})", players.len())).size(13).color(TEXT_MUTED),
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

        self.view_page_shell(
            header.into(),
            row![left_panel, right_col].spacing(14).height(Length::Fill).into(),
            14,
        )
    }

    fn view_room(&self) -> Element<'_, Message> {
        let room = self.current_room.as_ref();
        let rid = room.and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let game = room.and_then(|r| r["game"].as_str()).unwrap_or("Splendor");
        let pcnt = room.and_then(|r| r["player_count"].as_u64()).unwrap_or(0);
        let minp = room.and_then(|r| r["min_players"].as_u64()).unwrap_or(2);
        let maxp = room.and_then(|r| r["max_players"].as_u64()).unwrap_or(4);

        let role_pill = match self.seat {
            Some(s) => pill(format!("SEAT #{s}"), 12, [4, 10], GOLD_DARK, GOLD_BRIGHT, GOLD),
            None => pill("SPECTATING", 12, [4, 10], CYAN_BG, CYAN, CYAN),
        };

        let header = container(
            row![
                text("SPLENDOR RUST").size(19).color(GOLD_BRIGHT),
                Space::with_width(14),
                text(format!("Room #{rid} [{game}]  ·  {pcnt}/{maxp} Seats")).size(14).color(TEXT_MUTED),
                role_pill,
                Space::with_width(Length::Fill),
                button(text("Leave Room").size(13)).padding([7, 14]).style(danger_button_style).on_press(Message::LeaveRoom),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([12, 18])
        .width(Length::Fill)
        .style(header_style);

        let seat_slots = room.map(|r| json_slice(&r["seats"])).unwrap_or(&[]);
        let players_arr = room.map(|r| json_slice(&r["players"])).unwrap_or(&[]);

        let mut seat_col = Column::new().spacing(8);
        for s_num in 1..=maxp {
            let occ = seat_slots
                .iter()
                .find(|slot| slot["seat"].as_u64() == Some(s_num))
                .and_then(|slot| slot.get("occupant").filter(|o| o.is_object()));

            let card = if let Some(p) = occ {
                let pname = p["name"].as_str().unwrap_or("?");
                let is_ready = p["ready"].as_bool().unwrap_or(false);
                let is_bot = p["is_bot"].as_bool().unwrap_or(false);
                let is_me = pname == self.username;
                let bot_tag = if is_bot {
                    format!(" [BOT: {}]", p["bot_model"].as_str().unwrap_or("bot"))
                } else {
                    String::new()
                };
                let badge = status_pill(is_ready, "READY", "WAITING");
                let mut s_row = row![
                    text(format!("Seat {s_num}")).size(13).color(TEXT_MUTED),
                    text(format!("{pname}{}{bot_tag}", if is_me { " (YOU)" } else { "" }))
                        .size(14)
                        .color(if is_me { GOLD_BRIGHT } else if is_bot { CYAN } else { TEXT_PRIMARY }),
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
                container(s_row).padding([9, 14]).width(Length::Fill).style(player_card_style(false, is_me))
            } else {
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
                .style(player_card_style(false, false))
            };
            seat_col = seat_col.push(card);
        }

        let spec_names = format_spectators(room, &self.username);
        let spectators_row = row![
            text(format!("SPECTATORS ({}):", spec_names.len())).size(12).color(CYAN),
            text(if spec_names.is_empty() { "(none)".to_string() } else { spec_names.join(", ") })
                .size(13)
                .color(TEXT_PRIMARY),
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        let settings_box = container(
            column![
                text("PRE-GAME SETTINGS").size(13).color(TEXT_MUTED),
                row![
                    column![
                        text("Turn Timeout (sec, 0=Unlimited)").size(11).color(TEXT_MUTED),
                        text_input("0", &self.timeout_input).on_input(Message::TimeoutInputChanged).padding(8).style(dark_input_style),
                    ]
                    .spacing(4)
                    .width(Length::FillPortion(1)),
                    column![
                        text("Target Score (5-30)").size(11).color(TEXT_MUTED),
                        text_input("15", &self.target_score_input).on_input(Message::TargetScoreInputChanged).padding(8).style(dark_input_style),
                    ]
                    .spacing(4)
                    .width(Length::FillPortion(1)),
                    button(text("Apply Settings").size(13)).padding([9, 16]).style(secondary_button_style).on_press(Message::ApplyRoomConfig),
                ]
                .spacing(12)
                .align_y(Alignment::End),
            ]
            .spacing(10),
        )
        .padding(14)
        .width(Length::Fill)
        .style(panel_style);

        let mut bots_col = Column::new().spacing(6);
        if self.available_bots.is_empty() {
            bots_col = bots_col.push(
                text("Click 'Refresh Bots' to view available server bots.").size(12).color(TEXT_MUTED),
            );
        } else {
            for b in &self.available_bots {
                let bid = b["id"].as_u64().unwrap_or(0);
                let bname = b["name"].as_str().unwrap_or("?");
                let bdesc = b["description"].as_str().unwrap_or("");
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
                                .on_press_maybe((pcnt < maxp).then(|| Message::AddBot(bid.to_string()))),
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
                    button(text("Refresh Bots").size(12)).padding([5, 10]).style(secondary_button_style).on_press(Message::FetchBots),
                    button(text("- Remove Bot").size(12)).padding([5, 10]).style(danger_button_style).on_press(Message::RemoveBot),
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

        let all_bots = !players_arr.is_empty()
            && players_arr.iter().all(|p| p["is_bot"].as_bool().unwrap_or(false));
        type BtnStyle = fn(&Theme, button::Status) -> button::Style;
        let (btn_text, btn_size, btn_style, btn_msg): (&str, u16, BtnStyle, Option<Message>) =
            if self.seat.is_some() {
                (
                    if self.ready { "Cancel Ready" } else { "READY TO PLAY" },
                    15,
                    if self.ready { secondary_button_style } else { gold_button_style },
                    Some(Message::ToggleReady),
                )
            } else if pcnt >= minp && all_bots {
                ("Start Bot Match (Spectate)", 15, emerald_button_style, Some(Message::ToggleReady))
            } else {
                ("Pick an empty seat (1-4) to play, or add 2+ bots to watch", 14, secondary_button_style, None)
            };

        let ready_btn = button(
            text(btn_text).size(btn_size).width(Length::Fill).align_x(iced::alignment::Horizontal::Center),
        )
        .width(Length::Fill)
        .padding(13)
        .style(btn_style)
        .on_press_maybe(btn_msg);

        let left_main = column![
            container(
                column![
                    text("ROOM SEATS (Click 'Sit Here' to join a seat)").size(13).color(TEXT_MUTED),
                    seat_col,
                    horizontal_rule(1),
                    spectators_row,
                ]
                .spacing(8),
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

        let right_col = column![self.view_chat_panel()].width(Length::FillPortion(3)).height(Length::Fill);
        self.view_page_shell(
            header.into(),
            row![left_main, right_col].spacing(14).height(Length::Fill).into(),
            14,
        )
    }

    pub(super) fn view_chat_panel(&self) -> Element<'_, Message> {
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
            button(text("Send").size(12)).padding([8, 12]).style(secondary_button_style).on_press(Message::SendChat),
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
}

fn view_lobby_room_card<'a>(r: &'a Value) -> Element<'a, Message> {
    let rid = r["room_id"].as_u64().unwrap_or(0);
    let game = r["game"].as_str().unwrap_or("Splendor");
    let status = r["status"].as_str().unwrap_or("WAITING");
    let pcnt = r["player_count"].as_u64().unwrap_or(0);
    let maxp = r["max_players"].as_u64().unwrap_or(4);
    let spec_cnt = r["spectator_count"].as_u64().unwrap_or(0);
    let cfg_str = format_room_config(&r["config"]);
    let members: Vec<String> = json_slice(&r["players"])
        .iter()
        .map(|p| {
            let name = p["name"].as_str().unwrap_or("?");
            if p["is_bot"].as_bool().unwrap_or(false) {
                format!("{name} [BOT:{}]", p["bot_model"].as_str().unwrap_or("bot"))
            } else {
                name.to_string()
            }
        })
        .collect();
    let mem_text = if members.is_empty() { "(empty)".to_string() } else { members.join(", ") };
    let is_playing = status == "PLAYING";
    let seat_label = if spec_cnt > 0 {
        format!("{pcnt}/{maxp} seats · {spec_cnt} watching")
    } else {
        format!("{pcnt}/{maxp} seats")
    };

    container(
        row![
            column![
                row![
                    text(format!("Room #{rid}")).size(16).color(GOLD_BRIGHT),
                    text(format!("[{game}]")).size(14).color(CYAN),
                    status_pill(status == "WAITING", status, status),
                    text(seat_label).size(13).color(TEXT_MUTED),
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
                .style(if is_playing { secondary_button_style } else { gold_button_style })
                .on_press(Message::JoinRoom(rid)),
        ]
        .align_y(Alignment::Center)
        .spacing(12),
    )
    .padding(14)
    .width(Length::Fill)
    .style(player_card_style(false, false))
    .into()
}

pub(super) fn pill<'a>(
    label: impl Into<String>,
    size: u16,
    pad: [u16; 2],
    bg: Color,
    fg: Color,
    border: Color,
) -> Element<'a, Message> {
    container(text(label.into()).size(size))
        .padding(pad)
        .style(pill_style(bg, fg, border))
        .into()
}

fn status_pill<'a>(positive: bool, pos_label: &str, neg_label: &str) -> Element<'a, Message> {
    if positive {
        pill(pos_label, 11, [3, 9], EMERALD_BG, EMERALD, EMERALD)
    } else {
        pill(neg_label, 11, [3, 9], GOLD_DARK, GOLD_BRIGHT, GOLD)
    }
}

pub(super) fn json_slice(val: &Value) -> &[Value] {
    val.as_array().map(Vec::as_slice).unwrap_or(&[])
}

pub(super) fn format_spectators(room: Option<&Value>, username: &str) -> Vec<String> {
    room.map(|r| json_slice(&r["spectators"]))
        .unwrap_or(&[])
        .iter()
        .filter_map(|s| s["name"].as_str())
        .map(|n| if n == username { format!("{n} (YOU)") } else { n.to_string() })
        .collect()
}

fn server_event_stream(rx_holder: EventRx) -> impl futures::Stream<Item = Message> {
    iced::stream::channel(64, move |mut output| async move {
        let Some(mut rx) = rx_holder.lock().await.take() else {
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
