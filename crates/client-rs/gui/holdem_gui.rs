//! Texas Hold'em GUI state, actions, table layout (2–10 seats), and playing-card styles.

use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, row, scrollable, text,
    text_input,
};
use iced::{Alignment, Color, Element, Length, Shadow, Task, Theme};
use serde_json::{Value, json};

use super::theme::{
    BG_CARD, BORDER_SUBTLE, CYAN, CYAN_BG, EMERALD, EMERALD_BG, GOLD, GOLD_BRIGHT, GOLD_DARK,
    TEXT_DARK, TEXT_MUTED, TEXT_PRIMARY, box_style, danger_button_style, dark_input_style,
    emerald_button_style, gold_button_style, header_style, panel_style, player_card_style,
    secondary_button_style, shadow,
};
use super::{App, Message, format_spectators, json_slice, pill};

#[derive(Default)]
pub(super) struct HoldemUiState {
    pub(super) raise_input: String,
}

impl HoldemUiState {
    pub(super) fn reset(&mut self) {
        self.raise_input.clear();
    }
}

#[derive(Debug, Clone)]
pub(super) enum HoldemMsg {
    Fold,
    CheckCall,
    RaiseTo(u64),
    AllIn,
    RaiseInputChanged(String),
    SubmitCustomRaise,
}

impl App {
    pub(super) fn update_holdem(&mut self, msg: HoldemMsg) -> Task<Message> {
        match msg {
            HoldemMsg::Fold => self.spawn_game_action(json!({ "type": "fold" })),
            HoldemMsg::CheckCall => self.spawn_game_action(json!({ "type": "check_call" })),
            HoldemMsg::RaiseTo(amt) => {
                self.holdem.raise_input.clear();
                self.spawn_game_action(json!({ "type": "raise_to", "amount": amt }))
            }
            HoldemMsg::AllIn => {
                self.holdem.raise_input.clear();
                self.spawn_game_action(json!({ "type": "all_in" }))
            }
            HoldemMsg::RaiseInputChanged(s) => {
                self.holdem.raise_input = s;
                Task::none()
            }
            HoldemMsg::SubmitCustomRaise => {
                let Ok(amt) = self.holdem.raise_input.trim().parse::<u64>() else {
                    self.status_error = Some("Enter a valid integer raise amount.".to_string());
                    return Task::none();
                };
                self.holdem.raise_input.clear();
                self.spawn_game_action(json!({ "type": "raise_to", "amount": amt }))
            }
        }
    }

    pub(super) fn view_holdem_game(&self) -> Element<'_, Message> {
        let Some(view) = &self.game_view else {
            return container(text("Waiting for initial Texas Hold'em state...").size(16).color(TEXT_MUTED))
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into();
        };

        let rid = self.current_room.as_ref().and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let hand_num = view["hand_num"].as_u64().unwrap_or(1);
        let max_hands = view["max_hands"].as_u64().unwrap_or(0);
        let street = view["street"].as_str().unwrap_or("PREFLOP");
        let sb = view["small_blind"].as_u64().unwrap_or(5);
        let bb = view["big_blind"].as_u64().unwrap_or(10);
        let pot = view["pot"].as_u64().unwrap_or(0);
        let cur_bet = view["current_bet"].as_u64().unwrap_or(0);
        let to_call = view["to_call"].as_u64().unwrap_or(0);
        let can_raise = view["can_raise"].as_bool().unwrap_or(false);
        let min_raise_to = view["min_raise_to"].as_u64().unwrap_or(bb);
        let max_raise_to = view["max_raise_to"].as_u64().unwrap_or(bb);
        let curr = view["current_player"].as_str().unwrap_or("-");
        let is_over = view["is_over"].as_bool().unwrap_or(false) || self.game_over_summary.is_some();

        let players = json_slice(&view["players"]);
        let me = players.iter().find(|p| p["name"].as_str() == Some(self.username.as_str()));
        let is_spectator = me.is_none();
        let my_turn = !is_over && self.delegated_model.is_none() && curr == self.username;

        // Header bar
        let hand_lbl = if max_hands > 0 {
            format!("Room #{rid}  ·  Hand #{hand_num}/{max_hands}  ·  Blinds {sb}/{bb}  ·  {street}")
        } else {
            format!("Room #{rid}  ·  Hand #{hand_num}  ·  Blinds {sb}/{bb}  ·  {street}")
        };
        let (turn_text, bg, fg, border) = if is_over {
            ("MATCH FINISHED".to_string(), EMERALD_BG, EMERALD, BORDER_SUBTLE)
        } else if is_spectator {
            (format!("SPECTATING  ·  Turn: {curr}"), CYAN_BG, CYAN, CYAN)
        } else if let Some(model) = &self.delegated_model {
            (format!("AUTO-PLAY: {model}  (Turn: {curr})"), CYAN_BG, CYAN, CYAN)
        } else if my_turn {
            (format!("YOUR TURN ({street})"), GOLD, TEXT_DARK, GOLD_BRIGHT)
        } else {
            (format!("Turn: {curr} ({street})"), BG_CARD, TEXT_PRIMARY, BORDER_SUBTLE)
        };
        let timer = if self.turn_timeout_sec > 0 {
            format!("Timer: {}s", self.turn_timeout_sec)
        } else {
            "Timer: ∞".to_string()
        };

        let header = container(
            row![
                text("TEXAS HOLD'EM").size(18).color(GOLD_BRIGHT),
                Space::with_width(12),
                text(hand_lbl).size(13).color(TEXT_MUTED),
                Space::with_width(Length::Fill),
                pill(turn_text, 13, [6, 18], bg, fg, border),
                Space::with_width(Length::Fill),
                pill(timer, 12, [5, 10], BG_CARD, TEXT_MUTED, BORDER_SUBTLE),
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

        // Center felt table: community cards + pot + last hand summary
        let board = json_slice(&view["board"]);
        let mut board_row = Row::new().spacing(10).align_y(Alignment::Center);
        for i in 0..5 {
            board_row = board_row.push(render_card_widget(board.get(i), 62.0, 86.0, 20));
        }

        let side_pots = json_slice(&view["side_pots"]);
        let pot_detail = if side_pots.len() > 1 {
            let parts: Vec<String> = side_pots
                .iter()
                .enumerate()
                .map(|(i, sp)| format!("Pot {}: {}", i + 1, sp["amount"].as_u64().unwrap_or(0)))
                .collect();
            format!("POT: {pot}   ({})   ·   Current Bet: {cur_bet}", parts.join(" · "))
        } else {
            format!("POT: {pot}   ·   Current Bet: {cur_bet}")
        };

        let mut table_col = column![
            row![
                pill(street, 12, [4, 12], EMERALD_BG, EMERALD, EMERALD),
                Space::with_width(12),
                text(pot_detail).size(16).color(GOLD_BRIGHT),
            ]
            .align_y(Alignment::Center),
            board_row,
        ]
        .spacing(12)
        .align_x(Alignment::Center);

        if let Some(lh) = view["last_hand"]["summary"].as_str() {
            table_col = table_col.push(text(format!("Last: {lh}")).size(12).color(TEXT_MUTED));
        }

        let felt_table = container(table_col)
            .padding([18, 22])
            .width(Length::Fill)
            .center_x(Length::Fill)
            .style(felt_table_style);

        // 2-column seat grid (fits 2..=10 players cleanly)
        let mut seats_col = Column::new().spacing(8);
        for pair in players.chunks(2) {
            let mut r = Row::new().spacing(10).width(Length::Fill);
            for p in pair {
                r = r.push(self.view_holdem_seat_card(p, curr, is_over));
            }
            if pair.len() == 1 {
                r = r.push(Space::with_width(Length::Fill));
            }
            seats_col = seats_col.push(r);
        }

        let seats_panel = container(
            column![
                row![
                    text(format!("TABLE SEATS ({})", players.len())).size(12).color(TEXT_MUTED),
                    Space::with_width(Length::Fill),
                ],
                scrollable(seats_col).height(Length::Fill),
            ]
            .spacing(8),
        )
        .padding(12)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(panel_style);

        // Bottom bar: game-over banner OR player's hole cards + action buttons
        let bottom_bar: Element<'_, Message> = if let Some(summary) = &self.game_over_summary {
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
            .padding([12, 16])
            .width(Length::Fill)
            .style(felt_table_style)
            .into()
        } else if is_spectator {
            container(
                row![
                    pill("Spectating live table (hole cards hidden)", 12, [8, 14], CYAN_BG, CYAN, CYAN),
                    Space::with_width(Length::Fill),
                ]
                .align_y(Alignment::Center),
            )
            .padding([12, 16])
            .width(Length::Fill)
            .style(panel_style)
            .into()
        } else {
            let my_hole = me.map(|m| json_slice(&m["hole"])).unwrap_or(&[]);
            let my_chips = me.and_then(|m| m["chips"].as_u64()).unwrap_or(0);
            let hole_row = row![
                render_card_widget(my_hole.first(), 48.0, 66.0, 16),
                render_card_widget(my_hole.get(1), 48.0, 66.0, 16),
                column![
                    text("YOUR HAND").size(10).color(TEXT_MUTED),
                    text(format!("Stack: {my_chips}")).size(14).color(GOLD_BRIGHT),
                ]
                .spacing(3),
            ]
            .spacing(8)
            .align_y(Alignment::Center);

            let eff_pot = (pot + to_call).max(bb);
            let pot_target = |pct: u64| -> u64 {
                let inc = (eff_pot * pct / 100).max(view["min_raise"].as_u64().unwrap_or(bb));
                cur_bet.saturating_add(inc).max(min_raise_to).min(max_raise_to)
            };

            let call_label = if to_call == 0 {
                "Check".to_string()
            } else {
                format!("Call {to_call}")
            };

            let mut act_row = Row::new()
                .spacing(8)
                .align_y(Alignment::Center)
                .push(
                    button(text("Fold").size(13))
                        .padding([9, 14])
                        .style(danger_button_style)
                        .on_press_maybe((my_turn && to_call > 0).then_some(Message::Holdem(HoldemMsg::Fold))),
                )
                .push(
                    button(text(call_label).size(13))
                        .padding([9, 16])
                        .style(emerald_button_style)
                        .on_press_maybe(my_turn.then_some(Message::Holdem(HoldemMsg::CheckCall))),
                );

            for (lbl, pct) in [("1/3 Pot", 33u64), ("2/3 Pot", 66), ("Pot", 100)] {
                let tgt = pot_target(pct);
                act_row = act_row.push(
                    button(text(format!("{lbl} ({tgt})")).size(12))
                        .padding([9, 11])
                        .style(secondary_button_style)
                        .on_press_maybe(
                            (my_turn && can_raise && tgt < max_raise_to)
                                .then_some(Message::Holdem(HoldemMsg::RaiseTo(tgt))),
                        ),
                );
            }

            act_row = act_row
                .push(
                    button(text(format!("All-in ({max_raise_to})")).size(12))
                        .padding([9, 12])
                        .style(gold_button_style)
                        .on_press_maybe((my_turn && can_raise).then_some(Message::Holdem(HoldemMsg::AllIn))),
                )
                .push(
                    text_input(&format!("{min_raise_to}"), &self.holdem.raise_input)
                        .on_input(|s| Message::Holdem(HoldemMsg::RaiseInputChanged(s)))
                        .on_submit(Message::Holdem(HoldemMsg::SubmitCustomRaise))
                        .padding(8)
                        .width(Length::Fixed(72.0))
                        .style(dark_input_style),
                )
                .push(
                    button(text("Raise").size(12))
                        .padding([9, 12])
                        .style(secondary_button_style)
                        .on_press_maybe(
                            (my_turn && can_raise).then_some(Message::Holdem(HoldemMsg::SubmitCustomRaise)),
                        ),
                );

            container(
                row![hole_row, Space::with_width(Length::Fill), act_row]
                    .spacing(12)
                    .align_y(Alignment::Center),
            )
            .padding([10, 14])
            .width(Length::Fill)
            .style(panel_style)
            .into()
        };

        // Main left column + auto-play delegate bar
        let mut left_col = column![felt_table, seats_panel].spacing(10);
        if !is_over && !is_spectator {
            left_col = left_col.push(self.view_holdem_auto_bar());
        }
        left_col = left_col.push(bottom_bar);

        let specs = format_spectators(self.current_room.as_ref(), &self.username);
        let mut right_col = Column::new().spacing(10).width(Length::FillPortion(26)).height(Length::Fill);
        if !specs.is_empty() {
            right_col = right_col.push(
                container(
                    text(format!("Spectators ({}): {}", specs.len(), specs.join(", ")))
                        .size(11)
                        .color(CYAN),
                )
                .padding([8, 12])
                .width(Length::Fill)
                .style(panel_style),
            );
        }
        right_col = right_col.push(self.view_chat_panel());

        self.view_page_shell(
            header.into(),
            row![
                container(left_col).width(Length::FillPortion(74)).height(Length::Fill),
                right_col,
            ]
            .spacing(12)
            .height(Length::Fill)
            .into(),
            12,
        )
    }

    fn view_holdem_seat_card<'a>(&self, p: &'a Value, curr: &str, is_over: bool) -> Element<'a, Message> {
        let seat = p["seat"].as_u64().unwrap_or(0);
        let pname = p["name"].as_str().unwrap_or("?");
        let chips = p["chips"].as_u64().unwrap_or(0);
        let bet = p["street_bet"].as_u64().unwrap_or(0);
        let folded = p["folded"].as_bool().unwrap_or(false);
        let all_in = p["all_in"].as_bool().unwrap_or(false);
        let elim = p["eliminated"].as_bool().unwrap_or(false);
        let is_me = pname == self.username;
        let is_turn = !is_over && pname == curr;

        let mut badges = Row::new().spacing(4).align_y(Alignment::Center);
        if p["is_button"].as_bool().unwrap_or(false) {
            badges = badges.push(pill("BTN", 10, [2, 6], GOLD_DARK, GOLD_BRIGHT, GOLD));
        }
        if p["is_sb"].as_bool().unwrap_or(false) {
            badges = badges.push(pill("SB", 10, [2, 6], CYAN_BG, CYAN, CYAN));
        }
        if p["is_bb"].as_bool().unwrap_or(false) {
            badges = badges.push(pill("BB", 10, [2, 6], EMERALD_BG, EMERALD, EMERALD));
        }
        if elim {
            badges = badges.push(pill("OUT", 10, [2, 6], BG_CARD, TEXT_MUTED, BORDER_SUBTLE));
        } else if folded {
            badges = badges.push(pill("FOLD", 10, [2, 6], BG_CARD, TEXT_MUTED, BORDER_SUBTLE));
        } else if all_in {
            badges = badges.push(pill("ALL-IN", 10, [2, 6], GOLD_DARK, GOLD_BRIGHT, GOLD_BRIGHT));
        }

        let hole = json_slice(&p["hole"]);
        let hole_row = row![
            render_card_widget(hole.first(), 34.0, 44.0, 12),
            render_card_widget(hole.get(1), 34.0, 44.0, 12),
        ]
        .spacing(4);

        let name_col = if is_turn {
            GOLD_BRIGHT
        } else if is_me {
            CYAN
        } else if folded || elim {
            TEXT_MUTED
        } else {
            TEXT_PRIMARY
        };

        let title = if is_me {
            format!("S{seat} · {pname} (YOU)")
        } else {
            format!("S{seat} · {pname}")
        };

        container(
            row![
                column![
                    row![text(title).size(13).color(name_col), Space::with_width(6), badges]
                        .align_y(Alignment::Center),
                    horizontal_rule(1),
                    row![
                        text(format!("Chips: {chips}")).size(12).color(GOLD_BRIGHT),
                        Space::with_width(12),
                        text(if bet > 0 { format!("Bet: {bet}") } else { "Bet: -".to_string() })
                            .size(12)
                            .color(if bet > 0 { EMERALD } else { TEXT_MUTED }),
                    ],
                ]
                .spacing(5)
                .width(Length::Fill),
                hole_row,
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([8, 12])
        .width(Length::Fill)
        .style(player_card_style(is_turn, is_me))
        .into()
    }

    fn view_holdem_auto_bar(&self) -> Element<'_, Message> {
        let mut auto_row = Row::new().spacing(8).align_y(Alignment::Center);
        if let Some(model) = &self.delegated_model {
            auto_row = auto_row
                .push(
                    text(format!("Auto-Play active: delegated to '{model}'"))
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
            auto_row = auto_row.push(text("Auto-Play:").size(12).color(TEXT_MUTED));
            for b in &self.available_bots {
                let bid = b["id"].as_u64().unwrap_or(0);
                let bname = b["name"].as_str().unwrap_or("bot");
                auto_row = auto_row.push(
                    button(text(format!("#{bid} {bname}")).size(11))
                        .padding([4, 9])
                        .style(secondary_button_style)
                        .on_press(Message::DelegateTo(bid.to_string())),
                );
            }
            auto_row = auto_row.push(Space::with_width(Length::Fill)).push(
                button(text("Refresh Bots").size(11))
                    .padding([4, 9])
                    .style(secondary_button_style)
                    .on_press(Message::FetchBots),
            );
        }
        container(auto_row).padding([6, 12]).width(Length::Fill).style(panel_style).into()
    }
}

fn render_card_widget<'a>(card: Option<&'a Value>, w: f32, h: f32, text_size: u16) -> Element<'a, Message> {
    let Some(c) = card else {
        return container(text("·").size(text_size).color(TEXT_MUTED))
            .width(Length::Fixed(w))
            .height(Length::Fixed(h))
            .center_x(Length::Fixed(w))
            .center_y(Length::Fixed(h))
            .style(empty_card_style)
            .into();
    };
    if c["hidden"].as_bool().unwrap_or(false) {
        return container(text("?").size(text_size).color(GOLD_BRIGHT))
            .width(Length::Fixed(w))
            .height(Length::Fixed(h))
            .center_x(Length::Fixed(w))
            .center_y(Length::Fixed(h))
            .style(card_back_style)
            .into();
    }
    let lbl = c["label"].as_str().unwrap_or("?");
    let is_red = lbl.contains('♥') || lbl.contains('♦');
    let fg = if is_red {
        Color::from_rgb(0.80, 0.14, 0.18)
    } else {
        Color::from_rgb(0.09, 0.11, 0.16)
    };
    container(text(lbl).size(text_size).color(fg))
        .width(Length::Fixed(w))
        .height(Length::Fixed(h))
        .center_x(Length::Fixed(w))
        .center_y(Length::Fixed(h))
        .style(card_face_style)
        .into()
}

fn felt_table_style(_: &Theme) -> container::Style {
    box_style(
        Color::from_rgb(0.065, 0.185, 0.145),
        TEXT_PRIMARY,
        GOLD,
        1.5,
        14.0,
        shadow(0.35, 3.0, 10.0),
    )
}

fn card_face_style(_: &Theme) -> container::Style {
    box_style(
        Color::from_rgb(0.95, 0.96, 0.98),
        TEXT_DARK,
        Color::from_rgb(0.75, 0.78, 0.84),
        1.2,
        7.0,
        shadow(0.30, 2.0, 5.0),
    )
}

fn card_back_style(_: &Theme) -> container::Style {
    box_style(
        Color::from_rgb(0.14, 0.18, 0.30),
        GOLD_BRIGHT,
        GOLD,
        1.2,
        7.0,
        Shadow::default(),
    )
}

fn empty_card_style(_: &Theme) -> container::Style {
    box_style(
        Color::from_rgba(0.04, 0.08, 0.07, 0.45),
        TEXT_MUTED,
        Color::from_rgba(0.55, 0.65, 0.60, 0.25),
        1.0,
        7.0,
        Shadow::default(),
    )
}
