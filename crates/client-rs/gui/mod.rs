//! Native Rust desktop GUI client powered by `iced` (feature = `gui`).
//!
//! Game-agnostic application shell: connection, RPC, server event loop, unified `FeedStore`,
//! global `UiScale` text sizing, and dynamic `GameGuiRegistry` dispatch.
//! Concrete games live solely in `<game>_gui.rs` and register via `plugin::default_registry()`.

mod holdem_gui;
mod plugin;
mod screens;
mod splendor_gui;
mod theme;
mod widgets;

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::SinkExt;
use iced::widget::{container, stack, text};
use iced::{Alignment, Element, Length, Padding, Size, Subscription, Task, Theme};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc};

use crate::net::{NetworkClient, TlsOptions};
use plugin::{GameGui, GameGuiRegistry, GameUiEffect, GameUiMsg, GameViewCtx, default_registry};
use theme::{BG_OBSIDIAN, TEXT_MUTED, TEXT_PRIMARY, UiScale, app_theme};
use widgets::{FeedKind, FeedStore, json_slice, view_overlay_backdrop};

type EventRx = Arc<Mutex<Option<mpsc::UnboundedReceiver<(String, Value)>>>>;

pub fn run(host: String, port: u16, initial_name: Option<String>, tls: TlsOptions) -> iced::Result {
    iced::application(App::title, App::update, App::view)
        .subscription(App::subscription)
        .theme(App::theme)
        .window_size(Size::new(1480.0, 920.0))
        .run_with(move || App::new(host, port, initial_name, tls))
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
    ui_scale: UiScale,
    // Connection / Login
    host_input: String,
    port_input: String,
    name_input: String,
    username: String,
    tls: TlsOptions,
    session_token: Option<String>,
    connecting: bool,
    status_error: Option<String>,
    net: Option<NetworkClient>,
    event_rx: EventRx,
    session_gen: u64,
    // Lobby & Room
    lobby: Option<Value>,
    current_room: Option<Value>,
    seat: Option<usize>,
    ready: bool,
    delegated_model: Option<String>,
    config_inputs: BTreeMap<String, String>,
    available_bots: Vec<Value>,
    show_add_bot_modal: bool,
    show_autoplay_modal: bool,
    loading_bots: bool,
    // Active Game (dynamically instantiated via GameGuiRegistry)
    registry: GameGuiRegistry,
    active_game: Option<String>,
    active_gui: Option<Box<dyn GameGui>>,
    game_view: Option<Value>,
    game_over_summary: Option<String>,
    turn_timeout_sec: u64,
    // Unified feed & chat input
    feed: FeedStore,
    chat_input: String,
}

#[derive(Debug, Clone)]
enum Message {
    // Global UI preferences
    AdjustFontScale(f32),
    SetFontScale(f32),
    // Login
    HostChanged(String),
    PortChanged(String),
    NameChanged(String),
    ConnectPressed,
    Connected(Result<(NetworkClient, Value, String, Option<String>, Option<Value>), String>),
    DisconnectPressed,
    // Server push event
    ServerEvent(String, Value),
    // Lobby
    RefreshLobby,
    LobbyLoaded(Result<Value, String>),
    CreateRoom(String),
    JoinRoom(u64),
    RoomEntered(Result<Value, String>),
    // Room
    LeaveRoom,
    LeftRoom(Result<Value, String>),
    SelectSeat(Option<u64>),
    SeatUpdated(Result<Value, String>),
    ToggleReady,
    ReadyToggled(Result<Value, String>),
    ConfigInputChanged(String, String),
    ApplyRoomConfig,
    ConfigUpdated(Result<Value, String>),
    FetchBots,
    OpenAddBotModal,
    CloseAddBotModal,
    BotsLoaded(Result<Value, String>),
    AddBot(String),
    BotAdded(Result<Value, String>),
    RemoveBot,
    RemoveBotByName(String),
    BotRemoved(Result<Value, String>),
    // Game plugin dispatch (100% game-agnostic)
    GameUi(GameUiMsg),
    ActionResult(Result<Value, String>),
    DelegateTo(String),
    StopDelegate,
    OpenAutoPlayModal,
    CloseAutoPlayModal,
    DelegateUpdated(Result<Value, String>),
    ReturnToRoomAfterGame,
    // Chat
    ChatInputChanged(String),
    SendChat,
    ChatSent(Result<Value, String>),
}

impl App {
    fn new(
        host: String,
        port: u16,
        initial_name: Option<String>,
        tls: TlsOptions,
    ) -> (Self, Task<Message>) {
        let clean_name = initial_name
            .map(|n| n.split_whitespace().collect::<Vec<_>>().join("_"))
            .unwrap_or_default();
        let auto_connect = !clean_name.is_empty();

        let mut app = Self {
            screen: Screen::Login,
            ui_scale: UiScale::default(),
            host_input: host,
            port_input: port.to_string(),
            name_input: clean_name,
            username: String::new(),
            tls,
            session_token: None,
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
            config_inputs: BTreeMap::new(),
            available_bots: Vec::new(),
            show_add_bot_modal: false,
            show_autoplay_modal: false,
            loading_bots: false,
            registry: default_registry(),
            active_game: None,
            active_gui: None,
            game_view: None,
            game_over_summary: None,
            turn_timeout_sec: 0,
            feed: FeedStore::default(),
            chat_input: String::new(),
        };
        let task = if auto_connect { app.start_connect() } else { Task::none() };
        (app, task)
    }

    fn title(&self) -> String {
        match self.screen {
            Screen::Login => "BoardGame Rust — Connect".to_string(),
            Screen::Lobby => format!("BoardGame Rust — Lobby ({})", self.username),
            Screen::Room => {
                let rid = self.current_room.as_ref().and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
                format!("BoardGame Rust — Room #{rid} ({})", self.username)
            }
            Screen::Game => format!(
                "BoardGame Rust — {} ({})",
                self.active_game.as_deref().unwrap_or("Game"),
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

    fn ensure_game_gui(&mut self, game_name: &str, force_new: bool) {
        let same_game = self
            .active_game
            .as_deref()
            .is_some_and(|g| g.eq_ignore_ascii_case(game_name));
        self.active_game = Some(game_name.to_string());
        if force_new || !same_game || self.active_gui.is_none() {
            self.active_gui = self.registry.create(game_name);
        } else if let Some(gui) = &mut self.active_gui {
            gui.reset();
        }
    }

    fn reset_game_state(&mut self) {
        self.active_game = None;
        self.active_gui = None;
        self.game_view = None;
        self.game_over_summary = None;
        self.show_autoplay_modal = false;
        self.feed.clear_actions();
    }

    fn reset_room_state(&mut self) {
        self.current_room = None;
        self.seat = None;
        self.ready = false;
        self.delegated_model = None;
        self.available_bots.clear();
        self.show_add_bot_modal = false;
        self.loading_bots = false;
        self.feed.clear_room();
        self.reset_game_state();
    }

    fn sync_room_state(&mut self, room: Value) {
        if let Some(cfg) = room.get("config").and_then(|c| c.as_object()) {
            self.config_inputs.clear();
            for (k, v) in cfg {
                let s = v
                    .as_u64()
                    .map(|n| n.to_string())
                    .or_else(|| v.as_str().map(String::from))
                    .unwrap_or_else(|| v.to_string());
                self.config_inputs.insert(k.clone(), s);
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
                    self.feed.push(FeedKind::Action, format!("[Rejected] {e}"));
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
        let tls = self.tls.clone();
        let cached_token = (self.username == uname)
            .then(|| self.session_token.clone())
            .flatten();

        Task::perform(
            async move {
                let (net, rx) = NetworkClient::connect_with_tls(&host, port, &tls)
                    .await
                    .map_err(|e| e.to_string())?;
                let login_data = net
                    .login_with_token(&uname, cached_token.as_deref())
                    .await
                    .map_err(|e| e.to_string())?;
                let actual = login_data["name"].as_str().unwrap_or(&uname).to_string();
                let token = login_data["session_token"].as_str().map(String::from);
                let resumed_room = login_data.get("room").filter(|r| r.is_object()).cloned();
                *rx_holder.lock().await = Some(rx);
                Ok((net, login_data["lobby"].clone(), actual, token, resumed_room))
            },
            Message::Connected,
        )
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::AdjustFontScale(delta) => {
                self.ui_scale = self.ui_scale.stepped(delta);
                Task::none()
            }
            Message::SetFontScale(val) => {
                self.ui_scale = UiScale::clamped(val);
                Task::none()
            }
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
                    Ok((net, lobby, uname, token, resumed_room)) => {
                        self.net = Some(net);
                        self.session_gen = self.session_gen.wrapping_add(1);
                        self.username = uname.clone();
                        self.session_token = token;
                        self.lobby = Some(lobby);
                        self.status_error = None;
                        self.feed.clear_all();
                        if let Some(room) = resumed_room {
                            self.sync_room_state(room);
                            self.screen = Screen::Room;
                            self.feed.push(
                                FeedKind::System,
                                format!("Reconnected to {}:{} as '{uname}' (session resumed).", self.host_input, self.port_input),
                            );
                        } else {
                            self.screen = Screen::Lobby;
                            self.feed.push(
                                FeedKind::System,
                                format!("Connected to {}:{} as '{uname}'.", self.host_input, self.port_input),
                            );
                        }
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::DisconnectPressed => {
                if let Some(net) = self.net.take() {
                    net.logout();
                }
                self.session_token = None;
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
            Message::CreateRoom(game) => self.rpc("room.create", json!({ "game": game }), Message::RoomEntered),
            Message::JoinRoom(room_id) => self.rpc("room.join", json!({ "room_id": room_id }), Message::RoomEntered),
            Message::RoomEntered(res) => match res {
                Ok(data) => {
                    let room_val = data["room"].clone();
                    let is_playing = room_val["status"].as_str() == Some("PLAYING");
                    let rid = room_val["room_id"].as_u64().unwrap_or(0);
                    let maxp = room_val["max_players"].as_u64().unwrap_or(4);
                    self.sync_room_state(room_val);
                    self.available_bots.clear();
                    self.show_add_bot_modal = false;
                    self.loading_bots = false;
                    self.game_over_summary = None;
                    self.status_error = None;
                    if is_playing {
                        self.screen = if self.game_view.is_some() { Screen::Game } else { Screen::Room };
                        self.feed.push(
                            FeedKind::System,
                            format!("Entered Room #{rid} (spectating live match)."),
                        );
                    } else {
                        self.screen = Screen::Room;
                        self.reset_game_state();
                        self.feed.push(
                            FeedKind::System,
                            format!("Entered Room #{rid} (spectating — pick an empty seat 1-{maxp} to play)."),
                        );
                    }
                    Task::none()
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
                        self.feed.push(
                            FeedKind::System,
                            format!("Left Room #{}.", data["left_room_id"].as_u64().unwrap_or(0)),
                        );
                    }
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::SelectSeat(seat_opt) => self.rpc("room.seat", json!({ "seat": seat_opt }), Message::SeatUpdated),
            Message::SeatUpdated(res) => self.apply_room_result(res, false, |app, data| {
                match data["seat"].as_u64() {
                    Some(s) => app.feed.push(FeedKind::System, format!("Seated at Seat #{s}.")),
                    None => app.feed.push(FeedKind::System, "Returned to the spectator area."),
                }
            }),
            Message::ToggleReady => self.rpc("room.ready", json!({}), Message::ReadyToggled),
            Message::ReadyToggled(res) => self.apply_room_result(res, false, |_, _| {}),
            Message::ConfigInputChanged(key, val) => {
                self.config_inputs.insert(key, val);
                Task::none()
            }
            Message::ApplyRoomConfig => {
                let mut settings = serde_json::Map::new();
                for (k, raw) in &self.config_inputs {
                    let trimmed = raw.trim();
                    if let Ok(n) = trimmed.parse::<u64>() {
                        settings.insert(k.clone(), json!(n));
                    } else if !trimmed.is_empty() {
                        settings.insert(k.clone(), json!(trimmed));
                    }
                }
                self.rpc("room.config", json!({ "settings": settings }), Message::ConfigUpdated)
            }
            Message::ConfigUpdated(res) => self.apply_room_result(res, false, |app, _| {
                app.feed.push(FeedKind::System, "Updated room settings.");
            }),
            Message::FetchBots => {
                self.loading_bots = true;
                self.rpc("bot.list", json!({}), Message::BotsLoaded)
            }
            Message::OpenAddBotModal => {
                self.show_add_bot_modal = true;
                self.loading_bots = true;
                self.rpc("bot.list", json!({}), Message::BotsLoaded)
            }
            Message::CloseAddBotModal => {
                self.show_add_bot_modal = false;
                Task::none()
            }
            Message::BotsLoaded(res) => {
                self.loading_bots = false;
                match res {
                    Ok(data) => self.available_bots = json_slice(&data["bots"]).to_vec(),
                    Err(e) => self.status_error = Some(e),
                }
                Task::none()
            }
            Message::AddBot(target) => self.rpc("room.bot_add", json!({ "target": target }), Message::BotAdded),
            Message::BotAdded(res) => self.apply_room_result(res, false, |app, data| {
                app.feed.push(
                    FeedKind::System,
                    format!(
                        "Added bot {} ({}).",
                        data["bot_name"].as_str().unwrap_or("Bot"),
                        data["model"].as_str().unwrap_or("?")
                    ),
                );
            }),
            Message::RemoveBot => self.rpc("room.bot_remove", json!({}), Message::BotRemoved),
            Message::RemoveBotByName(name) => {
                self.rpc("room.bot_remove", json!({ "name": name }), Message::BotRemoved)
            }
            Message::BotRemoved(res) => self.apply_room_result(res, false, |app, data| {
                app.feed.push(
                    FeedKind::System,
                    format!("Removed bot {}.", data["removed"].as_str().unwrap_or("Bot")),
                );
            }),
            Message::GameUi(msg) => self.dispatch_game_ui(&msg),
            Message::ActionResult(res) => {
                match res {
                    Ok(_) => self.status_error = None,
                    Err(e) => {
                        self.feed.push(FeedKind::Action, format!("[Rejected] {e}"));
                        self.status_error = Some(e);
                    }
                }
                Task::none()
            }
            Message::DelegateTo(target) => {
                self.show_autoplay_modal = false;
                if let Some(gui) = &mut self.active_gui {
                    gui.on_delegate_started();
                }
                self.rpc("game.delegate", json!({ "target": target }), Message::DelegateUpdated)
            }
            Message::StopDelegate => {
                self.show_autoplay_modal = false;
                self.rpc("game.delegate", json!({ "off": true }), Message::DelegateUpdated)
            }
            Message::OpenAutoPlayModal => {
                self.show_autoplay_modal = true;
                self.loading_bots = true;
                self.rpc("bot.list", json!({}), Message::BotsLoaded)
            }
            Message::CloseAutoPlayModal => {
                self.show_autoplay_modal = false;
                Task::none()
            }
            Message::DelegateUpdated(res) => self.apply_room_result(res, true, |_, _| {}),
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

    fn dispatch_game_ui(&mut self, msg: &GameUiMsg) -> Task<Message> {
        let Some(view) = &self.game_view else {
            return Task::none();
        };
        let Some(mut gui) = self.active_gui.take() else {
            return Task::none();
        };
        let effect = {
            let ctx = self.build_game_ctx(view);
            gui.update(msg, ctx)
        };
        self.active_gui = Some(gui);

        match effect {
            GameUiEffect::None => Task::none(),
            GameUiEffect::ClearError => {
                self.status_error = None;
                Task::none()
            }
            GameUiEffect::Error(err) => {
                self.status_error = Some(err);
                Task::none()
            }
            GameUiEffect::Action(action) => self.spawn_game_action(action),
        }
    }

    fn build_game_ctx<'a>(&'a self, view: &'a Value) -> GameViewCtx<'a> {
        GameViewCtx {
            username: &self.username,
            room: self.current_room.as_ref(),
            view,
            game_over_summary: self.game_over_summary.as_deref(),
            status_error: self.status_error.as_deref(),
            turn_timeout_sec: self.turn_timeout_sec,
            delegated_model: self.delegated_model.as_deref(),
            available_bots: &self.available_bots,
            feed: &self.feed,
            chat_input: &self.chat_input,
            scale: self.ui_scale,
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
                self.feed.push(FeedKind::Chat, "Usage: /w <username> <message>");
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
                    self.feed.push(FeedKind::System, format!("[Room] {notice}"));
                }
                if let Some(room) = data.get("room") {
                    self.sync_room_state(room.clone());
                }
            }
            "game.started" => {
                let gname = data["game"].as_str().unwrap_or("Game").to_string();
                self.turn_timeout_sec = data["turn_timeout_sec"].as_u64().unwrap_or(0);
                self.show_add_bot_modal = false;
                self.show_autoplay_modal = false;
                self.game_over_summary = None;
                self.delegated_model = None;
                self.feed.clear_actions();
                self.ensure_game_gui(&gname, true);
                self.screen = Screen::Game;
                self.feed.push(FeedKind::Action, format!("=== {gname} Match Started ==="));
                if self.available_bots.is_empty() {
                    return self.rpc("bot.list", json!({}), Message::BotsLoaded);
                }
            }
            "game.state" => {
                for ev in json_slice(&data["events"]) {
                    if let Some(msg) = ev["message"].as_str() {
                        self.feed.push(FeedKind::Action, format!("* {msg}"));
                    }
                }
                if let Some(t) = data["turn_timeout_sec"].as_u64() {
                    self.turn_timeout_sec = t;
                }
                if let Some(view) = data.get("view") {
                    let gname = data["game"]
                        .as_str()
                        .or_else(|| view["game"].as_str())
                        .or(self.active_game.as_deref())
                        .unwrap_or("Game")
                        .to_string();
                    let need_create = self.active_gui.is_none()
                        || self
                            .active_game
                            .as_deref()
                            .is_none_or(|g| !g.eq_ignore_ascii_case(&gname));
                    if need_create {
                        self.ensure_game_gui(&gname, true);
                    }
                    if let Some(gui) = &mut self.active_gui {
                        gui.on_state_update(view);
                    }
                    self.game_view = Some(view.clone());
                    if self.screen != Screen::Game {
                        self.screen = Screen::Game;
                    }
                }
            }
            "game.timer_warning" => {
                let secs = data["seconds_left"].as_u64().unwrap_or(10);
                self.feed.push(FeedKind::Action, format!("[Timer] {secs}s remaining on your turn!"));
            }
            "game.ended" => {
                let summary = data["result"]["summary"].as_str().unwrap_or("Match ended.").to_string();
                self.feed.push(FeedKind::Action, format!("=== {summary} ==="));
                self.game_over_summary = Some(summary);
                self.ready = false;
                self.delegated_model = None;
                self.show_autoplay_modal = false;
            }
            "chat.message" => {
                let scope = data["scope"].as_str().unwrap_or("chat");
                let from = data["from"].as_str().unwrap_or("?");
                let msg = data["message"].as_str().unwrap_or("");
                self.feed.push(FeedKind::Chat, format!("[{scope}] {from}: {msg}"));
            }
            "server.closed" | "connection.lost" => {
                let reason = data["reason"].as_str().unwrap_or("Disconnected from server").to_string();
                self.net = None;
                self.reset_room_state();
                self.screen = Screen::Login;
                self.status_error = Some(reason.clone());
                self.feed.push(FeedKind::System, format!("[Disconnected] {reason}"));
            }
            _ => {}
        }
        Task::none()
    }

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

    fn view_game(&self) -> Element<'_, Message> {
        let s = self.ui_scale;
        let Some(view) = &self.game_view else {
            return container(text("Waiting for initial game state...").size(s.font(15.0)).color(TEXT_MUTED))
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into();
        };
        let Some(gui) = &self.active_gui else {
            let game = self.active_game.as_deref().unwrap_or("Unknown");
            return container(
                text(format!("No GUI plugin registered for game '{game}'."))
                    .size(s.font(15.0))
                    .color(TEXT_MUTED),
            )
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .into();
        };
        let ctx = self.build_game_ctx(view);
        let base = gui.view(ctx);
        if self.show_autoplay_modal && self.game_over_summary.is_none() {
            stack![
                base,
                view_overlay_backdrop(
                    self.view_autoplay_modal(),
                    Alignment::Center,
                    Alignment::Center,
                    Padding::from(24.0),
                    Message::CloseAutoPlayModal,
                ),
            ]
            .into()
        } else {
            base
        }
    }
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
