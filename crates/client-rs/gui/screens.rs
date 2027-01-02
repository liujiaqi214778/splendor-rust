//! Game-agnostic Login, Lobby, and Waiting Room views (all `UiScale`-adaptive).

use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, row, scrollable, stack, text,
    text_input,
};
use iced::{Alignment, Element, Length, Padding, Theme};
use serde_json::Value;

use crate::render::format_room_config;

use super::plugin::LobbyButtonAccent;
use super::theme::{
    CYAN, CYAN_BG, DANGER, DANGER_BG, GOLD, GOLD_BRIGHT, GOLD_DARK, TEXT_MUTED, TEXT_PRIMARY,
    UiScale, danger_button_style, dark_input_style, emerald_button_style, gold_button_style,
    header_style, panel_style, pill_style, player_card_style, popover_card_style,
    secondary_button_style,
};
use super::widgets::{
    font_scale_controls, format_spectators, json_slice, pill, status_pill, view_chat_panel,
    view_overlay_backdrop, view_page_shell,
};
use super::{App, Message};

impl App {
    pub(super) fn view_login(&self) -> Element<'_, Message> {
        let s = self.ui_scale;
        let field = |label: &'static str, ph: &'static str, val: &str, on_in: fn(String) -> Message| {
            column![
                text(label).size(s.font(12.0)).color(TEXT_MUTED),
                text_input(ph, val)
                    .on_input(on_in)
                    .on_submit(Message::ConnectPressed)
                    .padding(s.sp(9.0))
                    .size(s.font(13.0))
                    .style(dark_input_style),
            ]
            .spacing(s.sp(4.0))
        };

        let btn_label = if self.connecting { "Connecting..." } else { "Connect to Server" };
        let connect_btn = button(
            text(btn_label)
                .size(s.font(14.5))
                .width(Length::Fill)
                .align_x(iced::alignment::Horizontal::Center),
        )
        .width(Length::Fill)
        .padding(s.sp(11.0))
        .style(gold_button_style)
        .on_press_maybe((!self.connecting).then_some(Message::ConnectPressed));

        let mut form = column![
            row![
                text("BOARDGAME RUST").size(s.font(24.0)).color(GOLD_BRIGHT),
                Space::with_width(Length::Fill),
                font_scale_controls(s, false),
            ]
            .align_y(Alignment::Center),
            text("Native Rust Desktop GUI Client (Protocol v2.0)").size(s.font(13.0)).color(TEXT_MUTED),
            Space::with_height(s.sp(12.0)),
            row![
                field("Server Host", "127.0.0.1", &self.host_input, Message::HostChanged).width(Length::FillPortion(3)),
                field("Port", "26104", &self.port_input, Message::PortChanged).width(Length::FillPortion(1)),
            ]
            .spacing(s.sp(10.0)),
            field("Username", "Your username (1-15 chars)", &self.name_input, Message::NameChanged),
            Space::with_height(s.sp(6.0)),
            connect_btn,
        ]
        .spacing(s.sp(11.0))
        .max_width(s.px(420.0).min(580.0));

        if let Some(err) = &self.status_error {
            form = form.push(
                container(text(err).size(s.font(12.5)).color(DANGER))
                    .padding(s.sp(9.0))
                    .width(Length::Fill)
                    .style(pill_style(DANGER_BG, DANGER, DANGER)),
            );
        }

        container(container(form).padding(s.sp(24.0)).style(panel_style))
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .into()
    }

    pub(super) fn view_lobby(&self) -> Element<'_, Message> {
        let s = self.ui_scale;
        let mut header_row = row![
            text("BOARDGAME RUST").size(s.font(17.5)).color(GOLD_BRIGHT),
            Space::with_width(s.sp(12.0)),
            text(format!("Lobby  ·  {}", self.username)).size(s.font(13.0)).color(TEXT_MUTED),
            Space::with_width(Length::Fill),
            font_scale_controls(s, false),
            button(text("Refresh").size(s.font(12.0)))
                .padding(s.pad(6.0, 12.0))
                .style(secondary_button_style)
                .on_press(Message::RefreshLobby),
        ]
        .spacing(s.sp(8.0))
        .align_y(Alignment::Center);

        for factory in self.registry.entries() {
            let style = match factory.lobby_accent() {
                LobbyButtonAccent::Gold => gold_button_style,
                LobbyButtonAccent::Emerald => emerald_button_style,
                LobbyButtonAccent::Secondary => secondary_button_style,
            };
            header_row = header_row.push(
                button(text(format!("+ {}", factory.display_name())).size(s.font(12.0)))
                    .padding(s.pad(6.0, 12.0))
                    .style(style)
                    .on_press(Message::CreateRoom(factory.game_id().to_string())),
            );
        }

        header_row = header_row.push(
            button(text("Disconnect").size(s.font(12.0)))
                .padding(s.pad(6.0, 12.0))
                .style(danger_button_style)
                .on_press(Message::DisconnectPressed),
        );

        let header = container(header_row)
            .padding(s.pad(10.0, 16.0))
            .width(Length::Fill)
            .style(header_style);

        let rooms = self.lobby.as_ref().map(|l| json_slice(&l["rooms"])).unwrap_or(&[]);
        let total_rooms = self
            .lobby
            .as_ref()
            .and_then(|l| l["total_rooms"].as_u64())
            .unwrap_or(rooms.len() as u64);
        let rooms_title = if total_rooms > rooms.len() as u64 {
            format!("GAME ROOMS ({}/{total_rooms})", rooms.len())
        } else {
            format!("GAME ROOMS ({})", rooms.len())
        };
        let mut room_list = Column::new().spacing(s.sp(10.0));
        if rooms.is_empty() {
            room_list = room_list.push(
                text("No rooms yet — click a '+ <Game>' button above to open one.")
                    .size(s.font(13.5))
                    .color(TEXT_MUTED),
            );
        } else {
            for r in rooms {
                room_list = room_list.push(view_lobby_room_card(r, s));
            }
        }

        let left_panel = container(
            column![
                text(rooms_title).size(s.font(12.5)).color(TEXT_MUTED),
                scrollable(room_list).height(Length::Fill),
            ]
            .spacing(s.sp(9.0)),
        )
        .padding(s.sp(14.0))
        .width(Length::FillPortion(7))
        .height(Length::Fill)
        .style(panel_style);

        let players = self.lobby.as_ref().map(|l| json_slice(&l["players"])).unwrap_or(&[]);
        let total_players = self
            .lobby
            .as_ref()
            .and_then(|l| l["total_players"].as_u64())
            .unwrap_or(players.len() as u64);
        let players_title = if total_players > players.len() as u64 {
            format!("ONLINE PLAYERS ({}/{total_players})", players.len())
        } else {
            format!("ONLINE PLAYERS ({})", players.len())
        };
        let mut p_col = Column::new().spacing(s.sp(5.0));
        for p in players {
            let pname = p["name"].as_str().unwrap_or("?");
            let st = p["status"].as_str().unwrap_or("LOBBY");
            let rtag = p["room_id"].as_u64().map(|id| format!(" #{id}")).unwrap_or_default();
            let is_me = pname == self.username;
            p_col = p_col.push(
                row![
                    text(if is_me { format!("{pname} (YOU)") } else { pname.to_string() })
                        .size(s.font(12.5))
                        .color(if is_me { GOLD_BRIGHT } else { TEXT_PRIMARY }),
                    Space::with_width(Length::Fill),
                    text(format!("{st}{rtag}")).size(s.font(11.5)).color(TEXT_MUTED),
                ]
                .align_y(Alignment::Center),
            );
        }

        let players_box = container(
            column![
                text(players_title).size(s.font(12.5)).color(TEXT_MUTED),
                scrollable(p_col).height(Length::Fixed(s.px(160.0).min(240.0))),
            ]
            .spacing(s.sp(7.0)),
        )
        .padding(s.sp(12.0))
        .width(Length::Fill)
        .style(panel_style);

        let right_col = column![players_box, view_chat_panel(&self.feed, &self.chat_input, s)]
            .spacing(s.sp(10.0))
            .width(Length::FillPortion(3))
            .height(Length::Fill);

        view_page_shell(
            header.into(),
            self.status_error.as_deref(),
            row![left_panel, right_col].spacing(s.sp(12.0)).height(Length::Fill).into(),
            12.0,
            s,
        )
    }

    pub(super) fn view_room(&self) -> Element<'_, Message> {
        let s = self.ui_scale;
        let room = self.current_room.as_ref();
        let rid = room.and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let game = room.and_then(|r| r["game"].as_str()).unwrap_or("Game");
        let pcnt = room.and_then(|r| r["player_count"].as_u64()).unwrap_or(0);
        let minp = room.and_then(|r| r["min_players"].as_u64()).unwrap_or(2);
        let maxp = room.and_then(|r| r["max_players"].as_u64()).unwrap_or(4);

        let role_pill = match self.seat {
            Some(seat) => pill(format!("SEAT #{seat}"), 11.5, [4.0, 10.0], GOLD_DARK, GOLD_BRIGHT, GOLD, s),
            None => pill("SPECTATING", 11.5, [4.0, 10.0], CYAN_BG, CYAN, CYAN, s),
        };

        let header = container(
            row![
                text("BOARDGAME RUST").size(s.font(17.5)).color(GOLD_BRIGHT),
                Space::with_width(s.sp(12.0)),
                text(format!("Room #{rid} [{game}]  ·  {pcnt}/{maxp} Seats"))
                    .size(s.font(13.0))
                    .color(TEXT_MUTED),
                role_pill,
                Space::with_width(Length::Fill),
                font_scale_controls(s, false),
                button(text("Leave Room").size(s.font(12.0)))
                    .padding(s.pad(6.0, 12.0))
                    .style(danger_button_style)
                    .on_press(Message::LeaveRoom),
            ]
            .spacing(s.sp(9.0))
            .align_y(Alignment::Center),
        )
        .padding(s.pad(10.0, 16.0))
        .width(Length::Fill)
        .style(header_style);

        let seat_slots = room.map(|r| json_slice(&r["seats"])).unwrap_or(&[]);
        let players_arr = room.map(|r| json_slice(&r["players"])).unwrap_or(&[]);

        let mut seat_col = Column::new().spacing(s.sp(7.0));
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
                let badge = status_pill(is_ready, "READY", "WAITING", s);
                let mut s_row = row![
                    text(format!("Seat {s_num}")).size(s.font(12.5)).color(TEXT_MUTED),
                    text(format!("{pname}{}{bot_tag}", if is_me { " (YOU)" } else { "" }))
                        .size(s.font(13.5))
                        .color(if is_me { GOLD_BRIGHT } else if is_bot { CYAN } else { TEXT_PRIMARY }),
                    Space::with_width(Length::Fill),
                    badge,
                ]
                .spacing(s.sp(10.0))
                .align_y(Alignment::Center);

                if is_me {
                    s_row = s_row.push(
                        button(text("Stand Up").size(s.font(11.5)))
                            .padding(s.pad(4.0, 10.0))
                            .style(secondary_button_style)
                            .on_press(Message::SelectSeat(None)),
                    );
                } else if is_bot {
                    s_row = s_row.push(
                        button(text("Remove").size(s.font(11.0)))
                            .padding(s.pad(4.0, 9.0))
                            .style(danger_button_style)
                            .on_press(Message::RemoveBotByName(pname.to_string())),
                    );
                }
                container(s_row)
                    .padding(s.pad(8.0, 12.0))
                    .width(Length::Fill)
                    .style(player_card_style(false, is_me))
            } else {
                container(
                    row![
                        text(format!("Seat {s_num}")).size(s.font(12.5)).color(TEXT_MUTED),
                        text("(Empty)").size(s.font(12.5)).color(TEXT_MUTED),
                        Space::with_width(Length::Fill),
                        button(text("Sit Here").size(s.font(11.5)))
                            .padding(s.pad(4.0, 13.0))
                            .style(emerald_button_style)
                            .on_press(Message::SelectSeat(Some(s_num))),
                    ]
                    .spacing(s.sp(10.0))
                    .align_y(Alignment::Center),
                )
                .padding(s.pad(8.0, 12.0))
                .width(Length::Fill)
                .style(player_card_style(false, false))
            };
            seat_col = seat_col.push(card);
        }

        let spec_names = format_spectators(room, &self.username);
        let spectators_row = row![
            text(format!("SPECTATORS ({}):", spec_names.len())).size(s.font(11.5)).color(CYAN),
            text(if spec_names.is_empty() { "(none)".to_string() } else { spec_names.join(", ") })
                .size(s.font(12.5))
                .color(TEXT_PRIMARY),
        ]
        .spacing(s.sp(9.0))
        .align_y(Alignment::Center);

        let mut cfg_row = Row::new().spacing(s.sp(9.0)).align_y(Alignment::End);
        for (k, val) in &self.config_inputs {
            let key_clone = k.clone();
            cfg_row = cfg_row.push(
                column![
                    text(k.as_str()).size(s.font(11.0)).color(TEXT_MUTED),
                    text_input("", val)
                        .on_input(move |v| Message::ConfigInputChanged(key_clone.clone(), v))
                        .padding(s.sp(7.0))
                        .size(s.font(12.5))
                        .style(dark_input_style),
                ]
                .spacing(s.sp(4.0))
                .width(Length::FillPortion(1)),
            );
        }
        cfg_row = cfg_row.push(
            button(text("Apply Settings").size(s.font(12.0)))
                .padding(s.pad(8.0, 14.0))
                .style(secondary_button_style)
                .on_press(Message::ApplyRoomConfig),
        );

        let settings_box = container(
            column![text("PRE-GAME SETTINGS").size(s.font(12.0)).color(TEXT_MUTED), cfg_row]
                .spacing(s.sp(8.0)),
        )
        .padding(s.sp(12.0))
        .width(Length::Fill)
        .style(panel_style);

        let has_any_bot = players_arr
            .iter()
            .any(|p| p["is_bot"].as_bool().unwrap_or(false));
        let all_bots = !players_arr.is_empty()
            && players_arr.iter().all(|p| p["is_bot"].as_bool().unwrap_or(false));
        type BtnStyle = fn(&Theme, button::Status) -> button::Style;
        let (btn_text, btn_size, btn_style, btn_msg): (&str, f32, BtnStyle, Option<Message>) =
            if self.seat.is_some() {
                (
                    if self.ready { "Cancel Ready" } else { "READY TO PLAY" },
                    14.5,
                    if self.ready { secondary_button_style } else { gold_button_style },
                    Some(Message::ToggleReady),
                )
            } else if pcnt >= minp && all_bots {
                ("Start Bot Match (Spectate)", 14.5, emerald_button_style, Some(Message::ToggleReady))
            } else {
                ("Pick an empty seat to play, or add 2+ bots to watch", 13.0, secondary_button_style, None)
            };

        let ready_btn = button(
            text(btn_text)
                .size(s.font(btn_size))
                .width(Length::Fill)
                .align_x(iced::alignment::Horizontal::Center),
        )
        .width(Length::Fill)
        .padding(s.sp(11.0))
        .style(btn_style)
        .on_press_maybe(btn_msg);

        let seats_header = row![
            text(format!("ROOM SEATS 1-{maxp} (Click 'Sit Here' to join a seat)"))
                .size(s.font(12.0))
                .color(TEXT_MUTED),
            Space::with_width(Length::Fill),
            button(text("+ Add Bot").size(s.font(11.5)))
                .padding(s.pad(5.0, 12.0))
                .style(emerald_button_style)
                .on_press_maybe((pcnt < maxp).then_some(Message::OpenAddBotModal)),
            button(text("- Remove Bot").size(s.font(11.5)))
                .padding(s.pad(5.0, 10.0))
                .style(danger_button_style)
                .on_press_maybe(has_any_bot.then_some(Message::RemoveBot)),
        ]
        .spacing(s.sp(8.0))
        .align_y(Alignment::Center);

        let left_main = column![
            container(
                column![
                    seats_header,
                    scrollable(seat_col).height(Length::Fill),
                    horizontal_rule(1),
                    spectators_row,
                ]
                .spacing(s.sp(8.0)),
            )
            .padding(s.sp(12.0))
            .width(Length::Fill)
            .height(Length::Fill)
            .style(panel_style),
            settings_box,
            ready_btn,
        ]
        .spacing(s.sp(10.0))
        .width(Length::FillPortion(7))
        .height(Length::Fill);

        let right_col = column![view_chat_panel(&self.feed, &self.chat_input, s)]
            .width(Length::FillPortion(3))
            .height(Length::Fill);
        let base = view_page_shell(
            header.into(),
            self.status_error.as_deref(),
            row![left_main, right_col].spacing(s.sp(12.0)).height(Length::Fill).into(),
            12.0,
            s,
        );
        if self.show_add_bot_modal {
            stack![
                base,
                view_overlay_backdrop(
                    self.view_add_bot_modal(pcnt, maxp),
                    Alignment::Center,
                    Alignment::Center,
                    Padding::from(24.0),
                    Message::CloseAddBotModal,
                ),
            ]
            .into()
        } else {
            base
        }
    }

    fn view_add_bot_modal(&self, pcnt: u64, maxp: u64) -> Element<'_, Message> {
        let s = self.ui_scale;
        let header = row![
            text("ADD SERVER BOT").size(s.font(13.5)).color(GOLD_BRIGHT),
            Space::with_width(s.sp(10.0)),
            text(format!("{pcnt}/{maxp} Seats")).size(s.font(12.0)).color(TEXT_MUTED),
            Space::with_width(Length::Fill),
            button(text("Refresh").size(s.font(11.5)))
                .padding(s.pad(4.0, 10.0))
                .style(secondary_button_style)
                .on_press(Message::FetchBots),
            button(text("Close").size(s.font(11.5)))
                .padding(s.pad(4.0, 10.0))
                .style(secondary_button_style)
                .on_press(Message::CloseAddBotModal),
        ]
        .spacing(s.sp(8.0))
        .align_y(Alignment::Center);

        let mut list = Column::new().spacing(s.sp(7.0));
        if self.loading_bots && self.available_bots.is_empty() {
            list = list.push(
                text("Loading server bots...")
                    .size(s.font(12.5))
                    .color(TEXT_MUTED),
            );
        } else if self.available_bots.is_empty() {
            list = list.push(
                text("No bots registered on this server.")
                    .size(s.font(12.5))
                    .color(TEXT_MUTED),
            );
        } else {
            for b in &self.available_bots {
                let bid = b["id"].as_u64().unwrap_or(0);
                let bname = b["name"].as_str().unwrap_or("?");
                let bdesc = b["description"].as_str().unwrap_or("");
                list = list.push(
                    container(
                        row![
                            column![
                                row![
                                    text(format!("#{bid}")).size(s.font(11.5)).color(GOLD),
                                    text(bname).size(s.font(13.0)).color(TEXT_PRIMARY),
                                ]
                                .spacing(s.sp(8.0))
                                .align_y(Alignment::Center),
                                text(bdesc).size(s.font(11.5)).color(TEXT_MUTED),
                            ]
                            .spacing(s.sp(3.0))
                            .width(Length::Fill),
                            button(text("+ Add").size(s.font(11.5)))
                                .padding(s.pad(6.0, 13.0))
                                .style(emerald_button_style)
                                .on_press_maybe((pcnt < maxp).then(|| Message::AddBot(bid.to_string()))),
                        ]
                        .spacing(s.sp(10.0))
                        .align_y(Alignment::Center),
                    )
                    .padding(s.pad(8.0, 12.0))
                    .width(Length::Fill)
                    .style(player_card_style(false, false)),
                );
            }
        }

        container(
            column![
                header,
                horizontal_rule(1),
                scrollable(list).height(Length::Fill),
            ]
            .spacing(s.sp(10.0)),
        )
        .padding(s.sp(14.0))
        .width(Length::Fixed(s.px(560.0).min(780.0)))
        .height(Length::Fixed(s.px(380.0).min(560.0)))
        .style(popover_card_style)
        .into()
    }

    pub(super) fn view_autoplay_modal(&self) -> Element<'_, Message> {
        let s = self.ui_scale;
        let mut header = row![
            text("AUTO-PLAY (DELEGATE)").size(s.font(13.5)).color(GOLD_BRIGHT),
            Space::with_width(Length::Fill),
        ]
        .spacing(s.sp(8.0))
        .align_y(Alignment::Center);

        if let Some(active) = self.delegated_model.as_deref() {
            header = header
                .push(text(format!("Active: {active}")).size(s.font(11.5)).color(CYAN))
                .push(
                    button(text("Stop").size(s.font(11.5)))
                        .padding(s.pad(4.0, 10.0))
                        .style(danger_button_style)
                        .on_press(Message::StopDelegate),
                );
        }
        header = header
            .push(
                button(text("Refresh").size(s.font(11.5)))
                    .padding(s.pad(4.0, 10.0))
                    .style(secondary_button_style)
                    .on_press(Message::FetchBots),
            )
            .push(
                button(text("Close").size(s.font(11.5)))
                    .padding(s.pad(4.0, 10.0))
                    .style(secondary_button_style)
                    .on_press(Message::CloseAutoPlayModal),
            );

        let mut list = Column::new().spacing(s.sp(7.0));
        if self.loading_bots && self.available_bots.is_empty() {
            list = list.push(
                text("Loading server bots...")
                    .size(s.font(12.5))
                    .color(TEXT_MUTED),
            );
        } else if self.available_bots.is_empty() {
            list = list.push(
                text("No bots registered on this server.")
                    .size(s.font(12.5))
                    .color(TEXT_MUTED),
            );
        } else {
            for b in &self.available_bots {
                let bid = b["id"].as_u64().unwrap_or(0);
                let bname = b["name"].as_str().unwrap_or("?");
                let bdesc = b["description"].as_str().unwrap_or("");
                let is_active = self.delegated_model.as_deref() == Some(bname);
                list = list.push(
                    container(
                        row![
                            column![
                                row![
                                    text(format!("#{bid}")).size(s.font(11.5)).color(GOLD),
                                    text(bname).size(s.font(13.0)).color(if is_active { CYAN } else { TEXT_PRIMARY }),
                                ]
                                .spacing(s.sp(8.0))
                                .align_y(Alignment::Center),
                                text(bdesc).size(s.font(11.5)).color(TEXT_MUTED),
                            ]
                            .spacing(s.sp(3.0))
                            .width(Length::Fill),
                            button(text(if is_active { "Active" } else { "Delegate" }).size(s.font(11.5)))
                                .padding(s.pad(6.0, 13.0))
                                .style(if is_active { secondary_button_style } else { emerald_button_style })
                                .on_press_maybe((!is_active).then(|| Message::DelegateTo(bid.to_string()))),
                        ]
                        .spacing(s.sp(10.0))
                        .align_y(Alignment::Center),
                    )
                    .padding(s.pad(8.0, 12.0))
                    .width(Length::Fill)
                    .style(player_card_style(is_active, false)),
                );
            }
        }

        container(
            column![
                header,
                horizontal_rule(1),
                scrollable(list).height(Length::Fill),
            ]
            .spacing(s.sp(10.0)),
        )
        .padding(s.sp(14.0))
        .width(Length::Fixed(s.px(560.0).min(780.0)))
        .height(Length::Fixed(s.px(380.0).min(560.0)))
        .style(popover_card_style)
        .into()
    }
}

fn view_lobby_room_card<'a>(r: &'a Value, s: UiScale) -> Element<'a, Message> {
    let rid = r["room_id"].as_u64().unwrap_or(0);
    let game = r["game"].as_str().unwrap_or("Game");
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
                    text(format!("Room #{rid}")).size(s.font(15.0)).color(GOLD_BRIGHT),
                    text(format!("[{game}]")).size(s.font(13.5)).color(CYAN),
                    status_pill(status == "WAITING", status, status, s),
                    text(seat_label).size(s.font(12.5)).color(TEXT_MUTED),
                ]
                .spacing(s.sp(9.0))
                .align_y(Alignment::Center),
                text(format!("Seats: {mem_text}")).size(s.font(12.5)).color(TEXT_PRIMARY),
                text(format!("Settings: {cfg_str}")).size(s.font(11.5)).color(TEXT_MUTED),
            ]
            .spacing(s.sp(5.0))
            .width(Length::Fill),
            button(text(if is_playing { "Watch" } else { "Enter" }).size(s.font(12.5)))
                .padding(s.pad(8.0, 16.0))
                .style(if is_playing { secondary_button_style } else { gold_button_style })
                .on_press(Message::JoinRoom(rid)),
        ]
        .align_y(Alignment::Center)
        .spacing(s.sp(11.0)),
    )
    .padding(s.sp(12.0))
    .width(Length::Fill)
    .style(player_card_style(false, false))
    .into()
}
