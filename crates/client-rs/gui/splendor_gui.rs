//! Splendor-specific GUI state, actions, board rendering, and gem/card styles.

use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, mouse_area, opaque, row,
    scrollable, stack, text,
};
use iced::{Alignment, Color, Element, Length, Padding, Shadow, Task, Theme, Vector};
use serde_json::{Value, json};

use super::theme::{
    BG_CARD, BORDER_SUBTLE, CYAN, CYAN_BG, DANGER, EMERALD, EMERALD_BG, GOLD, GOLD_BRIGHT,
    TEXT_DARK, TEXT_MUTED, TEXT_PRIMARY, backdrop_style, box_style, danger_button_style,
    emerald_button_style, gold_button_style, header_style, panel_style, pill_style,
    player_card_style, popover_card_style, secondary_button_style, shadow, solid_btn,
    status_zone_button_style,
};
use super::{App, Message, format_spectators, json_slice, pill};

// ======================================================================
// Splendor UI State & Messages
// ======================================================================

#[derive(Default)]
pub(super) struct SplendorUiState {
    pub(super) selected_gems: Vec<usize>,
    pub(super) inspected_player: Option<String>,
}

impl SplendorUiState {
    pub(super) fn reset(&mut self) {
        self.selected_gems.clear();
        self.inspected_player = None;
    }
}

#[derive(Debug, Clone)]
pub(super) enum SplendorMsg {
    ToggleGem(usize),
    ClearSelectedGems,
    ConfirmTakeGems,
    BuyBoardCard(u64, u64),
    ReserveBoardCard(u64, Option<u64>),
    RedeemReserved(u64),
    DiscardGem(usize),
    ChooseNoble(u64),
    PassTurn,
    ToggleInspectPlayer(String),
    CloseInspectPlayer,
}

struct TurnCtx<'a> {
    view: &'a Value,
    curr: &'a str,
    phase: &'a str,
    is_over: bool,
    my_turn: bool,
    is_spectator: bool,
    me: Option<&'a Value>,
}

// ======================================================================
// Splendor Update Handlers & Board Views
// ======================================================================

impl App {
    pub(super) fn update_splendor(&mut self, msg: SplendorMsg) -> Task<Message> {
        match msg {
            SplendorMsg::ToggleGem(c_idx) => {
                self.toggle_gem(c_idx);
                Task::none()
            }
            SplendorMsg::ClearSelectedGems => {
                self.splendor.selected_gems.clear();
                Task::none()
            }
            SplendorMsg::ConfirmTakeGems => {
                if self.splendor.selected_gems.is_empty() {
                    return Task::none();
                }
                let colors: Vec<String> = self
                    .splendor
                    .selected_gems
                    .drain(..)
                    .map(|i| GEM_CODES[i].to_lowercase())
                    .collect();
                self.spawn_game_action(json!({ "type": "take_gems", "colors": colors }))
            }
            SplendorMsg::BuyBoardCard(tier, slot) => {
                self.splendor.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "buy_board", "tier": tier, "slot": slot }))
            }
            SplendorMsg::ReserveBoardCard(tier, slot) => {
                self.splendor.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "reserve", "tier": tier, "slot": slot }))
            }
            SplendorMsg::RedeemReserved(idx) => {
                self.splendor.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "buy_reserved", "index": idx }))
            }
            SplendorMsg::DiscardGem(c_idx) => {
                let code = GEM_CODES[c_idx.min(5)].to_lowercase();
                self.spawn_game_action(json!({ "type": "discard_gems", "colors": [code] }))
            }
            SplendorMsg::ChooseNoble(idx) => {
                self.spawn_game_action(json!({ "type": "choose_noble", "index": idx }))
            }
            SplendorMsg::PassTurn => {
                self.splendor.selected_gems.clear();
                self.spawn_game_action(json!({ "type": "pass" }))
            }
            SplendorMsg::ToggleInspectPlayer(name) => {
                self.splendor.inspected_player =
                    (self.splendor.inspected_player.as_deref() != Some(name.as_str())).then_some(name);
                Task::none()
            }
            SplendorMsg::CloseInspectPlayer => {
                self.splendor.inspected_player = None;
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
        let selected = &mut self.splendor.selected_gems;
        let count = selected.iter().filter(|&&x| x == c_idx).count();
        if count == 2 {
            selected.retain(|&x| x != c_idx);
        } else if count == 1 {
            if selected.len() == 1 && bank_qty >= 4 {
                selected.push(c_idx);
            } else {
                selected.retain(|&x| x != c_idx);
            }
        } else {
            if selected.len() == 2 && selected[0] == selected[1] {
                selected.clear();
            }
            if selected.len() < 3 {
                selected.push(c_idx);
            }
        }
    }

    pub(super) fn view_splendor_game(&self) -> Element<'_, Message> {
        let Some(view) = &self.game_view else {
            return container(text("Waiting for initial game state...").size(16).color(TEXT_MUTED))
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into();
        };

        let curr = view["current_player"].as_str().unwrap_or("-");
        let phase = view["phase"].as_str().unwrap_or("MAIN");
        let is_over = view["is_over"].as_bool().unwrap_or(false) || self.game_over_summary.is_some();
        let me = json_slice(&view["players"])
            .iter()
            .find(|p| p["name"].as_str() == Some(self.username.as_str()));
        let ctx = TurnCtx {
            view,
            curr,
            phase,
            is_over,
            my_turn: !is_over && self.delegated_model.is_none() && curr == self.username,
            is_spectator: me.is_none(),
            me,
        };

        let header = self.view_game_header(&ctx);
        let mut board_col = column![self.view_nobles_strip(&ctx), self.view_market(&ctx)].spacing(10);
        if !ctx.is_over && !ctx.is_spectator {
            board_col = board_col.push(self.view_auto_bar());
        }
        if let Some(banner) = self.view_subphase_banner(&ctx) {
            board_col = board_col.push(banner);
        }
        board_col = board_col.push(Space::with_height(Length::Fill)).push(self.view_bank_bar(&ctx));

        let left_board = container(board_col).width(Length::FillPortion(72)).height(Length::Fill);
        let right_sidebar = column![self.view_players_sidebar(&ctx), self.view_chat_panel()]
            .spacing(10)
            .width(Length::FillPortion(28))
            .height(Length::Fill);

        let base_view = self.view_page_shell(
            header,
            row![left_board, right_sidebar].spacing(12).height(Length::Fill).into(),
            12,
        );

        if let Some(target_name) = self.splendor.inspected_player.as_deref()
            && let Some(target_p) = json_slice(&view["players"])
                .iter()
                .find(|p| p["name"].as_str() == Some(target_name))
        {
            let popover = self.view_player_detail_popover(target_p, &ctx);
            let overlay = mouse_area(
                container(opaque(popover))
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .align_x(Alignment::End)
                    .align_y(Alignment::Start)
                    .padding(Padding { top: 62.0, right: 24.0, bottom: 20.0, left: 20.0 })
                    .style(backdrop_style),
            )
            .on_press(Message::Splendor(SplendorMsg::CloseInspectPlayer));
            return stack![base_view, overlay].into();
        }
        base_view
    }

    fn view_game_header(&self, ctx: &TurnCtx<'_>) -> Element<'_, Message> {
        let rid = self.current_room.as_ref().and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let round = ctx.view["round"].as_u64().unwrap_or(1);
        let goal = ctx.view["winning_score"].as_u64().unwrap_or(15);
        let final_round = ctx.view["final_round"].as_bool().unwrap_or(false);

        let (turn_text, bg, fg, border) = if ctx.is_over {
            ("MATCH FINISHED".to_string(), EMERALD_BG, EMERALD, BORDER_SUBTLE)
        } else if ctx.is_spectator {
            (format!("SPECTATING  ·  Turn: {} ({})", ctx.curr, ctx.phase), CYAN_BG, CYAN, CYAN)
        } else if let Some(model) = &self.delegated_model {
            (format!("AUTO-PLAY: {model}  (Turn: {})", ctx.curr), CYAN_BG, CYAN, CYAN)
        } else if ctx.my_turn {
            (format!("YOUR TURN ({})", ctx.phase), GOLD, TEXT_DARK, GOLD_BRIGHT)
        } else {
            (format!("Turn: {} ({})", ctx.curr, ctx.phase), BG_CARD, TEXT_PRIMARY, BORDER_SUBTLE)
        };

        let timer = if self.turn_timeout_sec > 0 {
            format!("Timer: {}s", self.turn_timeout_sec)
        } else {
            "Timer: ∞".to_string()
        };
        let round_label = if final_round {
            format!("Room #{rid}  ·  Round {round} [FINAL]  ·  Goal: {goal} pts")
        } else {
            format!("Room #{rid}  ·  Round {round}  ·  Goal: {goal} pts")
        };

        container(
            row![
                text("SPLENDOR RUST").size(18).color(GOLD_BRIGHT),
                Space::with_width(12),
                text(round_label).size(13).color(if final_round { DANGER } else { TEXT_MUTED }),
                Space::with_width(Length::Fill),
                pill(turn_text, 13, [6, 18], bg, fg, border),
                Space::with_width(Length::Fill),
                pill(timer, 12, [5, 10], BG_CARD, TEXT_MUTED, BORDER_SUBTLE),
                button(text(if ctx.is_spectator { "Leave Watch" } else { "Leave" }).size(12))
                    .padding([6, 12])
                    .style(danger_button_style)
                    .on_press(Message::LeaveRoom),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([10, 16])
        .width(Length::Fill)
        .style(header_style)
        .into()
    }

    fn view_nobles_strip(&self, ctx: &TurnCtx<'_>) -> Element<'_, Message> {
        let eligible: Vec<u64> = json_slice(&ctx.view["eligible_nobles"])
            .iter()
            .filter_map(|v| v.as_u64())
            .collect();

        let mut nobles_row = Row::new().spacing(12).align_y(Alignment::Center);
        for (idx, n) in json_slice(&ctx.view["nobles"]).iter().enumerate() {
            let n_num = (idx + 1) as u64;
            let pts = n["points"].as_u64().unwrap_or(3);
            let is_elig = ctx.my_turn && ctx.phase == "CHOOSE_NOBLE" && eligible.contains(&n_num);

            let mut n_col = column![
                row![
                    text(format!("+{pts} pt")).size(14).color(GOLD_BRIGHT),
                    Space::with_width(Length::Fill),
                    text(format!("#{n_num}")).size(11).color(TEXT_MUTED),
                ],
                cost_pills(&n["cost"], true, false, 11, None),
            ]
            .spacing(6);

            if is_elig {
                n_col = n_col.push(
                    button(text("Claim").size(11))
                        .padding([3, 10])
                        .style(gold_button_style)
                        .on_press(Message::Splendor(SplendorMsg::ChooseNoble(n_num))),
                );
            }
            nobles_row = nobles_row.push(
                container(n_col)
                    .padding([8, 12])
                    .width(Length::Fixed(152.0))
                    .style(noble_card_style(is_elig)),
            );
        }

        container(
            column![text("NOBLES").size(11).color(TEXT_MUTED), nobles_row]
                .spacing(6)
                .align_x(Alignment::Center),
        )
        .padding([8, 14])
        .width(Length::Fill)
        .style(panel_style)
        .into()
    }

    fn view_market(&self, ctx: &TurnCtx<'_>) -> Element<'_, Message> {
        let main_turn = ctx.my_turn && ctx.phase == "MAIN";
        let can_reserve = main_turn && ctx.me.is_some_and(|m| json_slice(&m["reserved"]).len() < 3);

        let mut tiers_col = Column::new().spacing(10);
        for (tier, dots) in [(3u64, "• • •"), (2, "• •"), (1, "•")] {
            let t_key = tier.to_string();
            let deck_left = ctx.view["deck_counts"][&t_key]
                .as_u64()
                .or_else(|| ctx.view["decks"][&t_key].as_u64())
                .unwrap_or(0);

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
            .on_press_maybe(
                (can_reserve && deck_left > 0)
                    .then_some(Message::Splendor(SplendorMsg::ReserveBoardCard(tier, None))),
            );

            let mut tier_row = Row::new().spacing(10).align_y(Alignment::Center).push(deck_btn);
            let cards = json_slice(&ctx.view["board"][&t_key]);

            for slot_idx in 0..4usize {
                let slot_widget: Element<'_, Message> = if let Some(card) = cards.get(slot_idx) {
                    let slot_num = (slot_idx + 1) as u64;
                    let bonus = (card["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                    let pts = card["points"].as_u64().unwrap_or(0);
                    let affordable = main_turn && ctx.me.is_some_and(|m| can_afford_card(m, card));

                    let actions = row![
                        button(text("Buy").size(11))
                            .padding([3, 10])
                            .style(if affordable { emerald_button_style } else { secondary_button_style })
                            .on_press_maybe(
                                affordable.then_some(Message::Splendor(SplendorMsg::BuyBoardCard(tier, slot_num)))
                            ),
                        button(text("Rsv").size(11))
                            .padding([3, 8])
                            .style(secondary_button_style)
                            .on_press_maybe(can_reserve.then_some(Message::Splendor(
                                SplendorMsg::ReserveBoardCard(tier, Some(slot_num))
                            ))),
                    ]
                    .spacing(6);

                    container(
                        column![
                            card_top_row(pts, bonus, 20, 12, [3, 8]),
                            Space::with_height(Length::Fill),
                            row![
                                cost_pills(&card["cost"], false, false, 11, None),
                                Space::with_width(Length::Fill),
                                actions,
                            ]
                            .align_y(Alignment::Center),
                        ]
                        .spacing(6)
                        .height(Length::Fill),
                    )
                    .padding([8, 10])
                    .width(Length::Fill)
                    .height(Length::Fixed(106.0))
                    .style(dev_card_style(bonus, affordable))
                    .into()
                } else {
                    container(text("Empty").size(12).color(TEXT_MUTED))
                        .width(Length::Fill)
                        .height(Length::Fixed(106.0))
                        .center_x(Length::Fill)
                        .center_y(Length::Fill)
                        .style(panel_style)
                        .into()
                };
                tier_row = tier_row.push(slot_widget);
            }
            tiers_col = tiers_col.push(tier_row);
        }
        tiers_col.into()
    }

    fn view_auto_bar(&self) -> Element<'_, Message> {
        let mut auto_row = Row::new().spacing(8).align_y(Alignment::Center);
        if let Some(model) = &self.delegated_model {
            auto_row = auto_row
                .push(
                    text(format!("Auto-Play active: delegated to '{model}' — watching live moves..."))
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
            auto_row = auto_row.push(Space::with_width(Length::Fill)).push(
                button(text("Refresh Bots").size(11))
                    .padding([4, 9])
                    .style(secondary_button_style)
                    .on_press(Message::FetchBots),
            );
        }
        container(auto_row).padding([6, 12]).width(Length::Fill).style(panel_style).into()
    }

    fn view_subphase_banner(&self, ctx: &TurnCtx<'_>) -> Option<Element<'_, Message>> {
        if let Some(summary) = &self.game_over_summary {
            return Some(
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
                .style(noble_card_style(true))
                .into(),
            );
        }
        if ctx.my_turn && ctx.phase == "DISCARD_GEMS" {
            let excess = ctx.view["excess_gems"].as_u64().unwrap_or(1);
            let mut disc_row = Row::new().spacing(8).align_y(Alignment::Center).push(
                text(format!("Token cap exceeded! Discard {excess} token(s):")).size(13).color(GOLD_BRIGHT),
            );
            for c in 0..6usize {
                let held = if c < 5 {
                    ctx.me.and_then(|m| m["gems"][c].as_u64()).unwrap_or(0)
                } else {
                    ctx.me.and_then(|m| m["gold"].as_u64()).unwrap_or(0)
                };
                if held > 0 {
                    disc_row = disc_row.push(
                        button(text(format!("-1 {} ({held})", GEM_CODES[c])).size(12))
                            .padding([6, 12])
                            .style(gem_bank_button_style(c, 0))
                            .on_press(Message::Splendor(SplendorMsg::DiscardGem(c))),
                    );
                }
            }
            return Some(
                container(disc_row).padding([8, 14]).width(Length::Fill).style(noble_card_style(true)).into(),
            );
        }
        if ctx.my_turn && ctx.phase == "CHOOSE_NOBLE" {
            return Some(
                container(
                    text("Multiple Nobles qualify! Click 'Claim' on one of the highlighted Nobles above.")
                        .size(13)
                        .color(GOLD_BRIGHT),
                )
                .padding([8, 14])
                .width(Length::Fill)
                .style(noble_card_style(true))
                .into(),
            );
        }
        None
    }

    fn view_bank_bar(&self, ctx: &TurnCtx<'_>) -> Element<'_, Message> {
        let can_pick = ctx.my_turn && ctx.phase == "MAIN";
        let mut bank_row = Row::new().spacing(10).align_y(Alignment::Center);

        for c in 0..5usize {
            let qty = ctx.view["bank"]["gems"][c].as_u64().unwrap_or(0);
            let sel = self.splendor.selected_gems.iter().filter(|&&x| x == c).count();
            let lbl = if sel > 0 {
                format!("{}\nx{qty} (+{sel})", GEM_CODES[c])
            } else {
                format!("{}\nx{qty}", GEM_CODES[c])
            };
            bank_row = bank_row.push(
                button(text(lbl).size(12).align_x(iced::alignment::Horizontal::Center).width(Length::Fill))
                    .width(Length::Fixed(62.0))
                    .height(Length::Fixed(52.0))
                    .padding(4)
                    .style(gem_bank_button_style(c, sel))
                    .on_press_maybe((can_pick && qty > 0).then_some(Message::Splendor(SplendorMsg::ToggleGem(c)))),
            );
        }

        let gold_qty = ctx.view["bank"]["gold"].as_u64().unwrap_or(0);
        let gold_fg = if gold_qty > 0 { TEXT_DARK } else { TEXT_MUTED };
        bank_row = bank_row.push(
            container(
                text(format!("Y (Rsv)\nx{gold_qty}"))
                    .size(11)
                    .align_x(iced::alignment::Horizontal::Center)
                    .color(gold_fg),
            )
            .width(Length::Fixed(68.0))
            .height(Length::Fixed(52.0))
            .center_x(Length::Fixed(68.0))
            .center_y(Length::Fixed(52.0))
            .style(pill_style(if gold_qty > 0 { gem_color(5) } else { BG_CARD }, gold_fg, GOLD_BRIGHT)),
        );

        if ctx.is_spectator {
            bank_row = bank_row
                .push(Space::with_width(Length::Fill))
                .push(pill("Spectating live match (read-only)", 12, [8, 14], CYAN_BG, CYAN, CYAN));
        } else {
            let sel_preview = if self.splendor.selected_gems.is_empty() {
                "Take Gems".to_string()
            } else {
                let picked: Vec<&str> = self.splendor.selected_gems.iter().map(|&i| GEM_CODES[i]).collect();
                format!("Take [{}]", picked.join(" "))
            };
            bank_row = bank_row
                .push(Space::with_width(Length::Fill))
                .push(
                    button(text(sel_preview).size(13))
                        .padding([10, 18])
                        .style(gold_button_style)
                        .on_press_maybe(
                            (can_pick && !self.splendor.selected_gems.is_empty())
                                .then_some(Message::Splendor(SplendorMsg::ConfirmTakeGems)),
                        ),
                )
                .push(
                    button(text("Clear").size(12))
                        .padding([10, 12])
                        .style(secondary_button_style)
                        .on_press_maybe(
                            (!self.splendor.selected_gems.is_empty())
                                .then_some(Message::Splendor(SplendorMsg::ClearSelectedGems)),
                        ),
                )
                .push(
                    button(text("Pass").size(13))
                        .padding([10, 14])
                        .style(secondary_button_style)
                        .on_press_maybe(can_pick.then_some(Message::Splendor(SplendorMsg::PassTurn))),
                );
        }

        container(bank_row).padding([10, 14]).width(Length::Fill).style(panel_style).into()
    }

    fn view_players_sidebar<'a>(&'a self, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let mut players_col = Column::new().spacing(8);
        for p in json_slice(&ctx.view["players"]) {
            players_col = players_col.push(self.view_player_card(p, ctx));
        }

        let specs = format_spectators(self.current_room.as_ref(), &self.username);
        let mut panel_col = column![
            row![
                text("PLAYERS").size(12).color(TEXT_MUTED),
                Space::with_width(Length::Fill),
                text("Click status for details").size(10).color(TEXT_MUTED),
            ]
            .align_y(Alignment::Center),
            scrollable(players_col).height(Length::FillPortion(5)),
        ]
        .spacing(6);

        if !specs.is_empty() {
            panel_col = panel_col.push(
                text(format!("Spectators ({}): {}", specs.len(), specs.join(", "))).size(11).color(CYAN),
            );
        }

        container(panel_col)
            .padding(12)
            .width(Length::Fill)
            .height(Length::FillPortion(55))
            .style(panel_style)
            .into()
    }

    fn view_player_card<'a>(&'a self, p: &'a Value, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let pname = p["name"].as_str().unwrap_or("?");
        let is_me = pname == self.username;
        let is_turn = !ctx.is_over && pname == ctx.curr;
        let score = p["score"].as_u64().unwrap_or(0);
        let pcards = p["purchased_count"].as_u64().unwrap_or(0);
        let tokens = p["total_tokens"].as_u64().unwrap_or(0);
        let gold = p["gold"].as_u64().unwrap_or(0);
        let rsv = json_slice(&p["reserved"]);
        let main_my_turn = is_me && ctx.my_turn && ctx.phase == "MAIN";

        // Gems & Gold chips (non-zero only)
        let mut token_row = Row::new()
            .spacing(5)
            .align_y(Alignment::Center)
            .push(text("Gems").size(10).color(TEXT_MUTED).width(Length::Fixed(34.0)));
        let mut any_token = false;
        for c in 0..5usize {
            let g = p["gems"][c].as_u64().unwrap_or(0);
            if g > 0 {
                any_token = true;
                token_row = token_row.push(gem_chip(c, g.to_string(), 22.0, 11, false));
            }
        }
        if gold > 0 {
            if any_token {
                token_row = token_row.push(Space::with_width(Length::Fixed(3.0)));
            }
            any_token = true;
            token_row = token_row.push(gem_chip(5, gold.to_string(), 22.0, 11, false));
        }
        if !any_token {
            token_row = token_row.push(text("-").size(11).color(TEXT_MUTED));
        }

        // Permanent bonus badges + miniature reserved cards
        let mut card_row = Row::new()
            .spacing(5)
            .align_y(Alignment::Center)
            .push(text("Cards").size(10).color(TEXT_MUTED).width(Length::Fixed(34.0)));
        let mut any_bonus = false;
        for c in 0..5usize {
            let b = p["bonuses"][c].as_u64().unwrap_or(0);
            if b > 0 {
                any_bonus = true;
                card_row = card_row.push(bonus_badge(c, b.to_string(), 20.0, 24.0, 11, false));
            }
        }
        if !any_bonus && rsv.is_empty() {
            card_row = card_row.push(text("-").size(11).color(TEXT_MUTED));
        }
        if !rsv.is_empty() {
            if any_bonus {
                card_row = card_row.push(
                    container(Space::with_width(Length::Fixed(1.0)))
                        .height(Length::Fixed(18.0))
                        .style(|_| container::Style {
                            background: Some(iced::Background::Color(BORDER_SUBTLE)),
                            ..Default::default()
                        }),
                );
            }
            for rc in rsv {
                let mini: Element<'_, Message> = if rc["hidden"].as_bool().unwrap_or(false) {
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    container(
                        column![text(format!("T{t}")).size(8).color(GOLD), text("?").size(10).color(GOLD_BRIGHT)]
                            .align_x(Alignment::Center)
                            .spacing(0),
                    )
                    .width(Length::Fixed(22.0))
                    .height(Length::Fixed(26.0))
                    .center_x(Length::Fixed(22.0))
                    .center_y(Length::Fixed(26.0))
                    .style(reserved_mini_card_style(None, false))
                    .into()
                } else {
                    let b = (rc["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                    let pts = rc["points"].as_u64().unwrap_or(0);
                    let can_redeem = main_my_turn && ctx.me.is_some_and(|m| can_afford_card(m, rc));
                    container(
                        column![
                            container(Space::new(Length::Fixed(8.0), Length::Fixed(5.0)))
                                .style(bonus_card_badge_style(b, false)),
                            text(pts.to_string())
                                .size(10)
                                .color(if can_redeem { EMERALD } else { GOLD_BRIGHT }),
                        ]
                        .align_x(Alignment::Center)
                        .spacing(1),
                    )
                    .width(Length::Fixed(22.0))
                    .height(Length::Fixed(26.0))
                    .center_x(Length::Fixed(22.0))
                    .center_y(Length::Fixed(26.0))
                    .style(reserved_mini_card_style(Some(b), can_redeem))
                    .into()
                };
                card_row = card_row.push(mini);
            }
        }

        let is_inspected = self.splendor.inspected_player.as_deref() == Some(pname);
        let status_zone = button(
            row![
                column![token_row, card_row].spacing(5).width(Length::Fill),
                text(if is_inspected { "v" } else { ">" })
                    .size(11)
                    .color(if is_inspected { GOLD_BRIGHT } else { TEXT_MUTED }),
            ]
            .align_y(Alignment::Center)
            .spacing(4),
        )
        .padding([6, 8])
        .width(Length::Fill)
        .style(status_zone_button_style(is_inspected))
        .on_press(Message::Splendor(SplendorMsg::ToggleInspectPlayer(pname.to_string())));

        let display_name = player_display_name(self.current_room.as_ref(), &self.username, pname, false);
        let mut p_col = column![
            row![
                text(display_name).size(13).color(name_color(is_turn, is_me)),
                Space::with_width(Length::Fill),
                text(format!("{score} pt · {pcards}c")).size(13).color(GOLD_BRIGHT),
                text(format!("  {tokens}/10")).size(11).color(if tokens >= 10 { DANGER } else { TEXT_MUTED }),
            ]
            .align_y(Alignment::Center),
            status_zone,
        ]
        .spacing(6);

        // Quick one-click Redeem strip for affordable reserved cards on my turn
        if main_my_turn && !rsv.is_empty() {
            let mut redeem_row = Row::new().spacing(6);
            let mut any = false;
            for (r_idx, rc) in rsv.iter().enumerate() {
                if !rc["hidden"].as_bool().unwrap_or(false) && ctx.me.is_some_and(|m| can_afford_card(m, rc)) {
                    any = true;
                    let r_num = (r_idx + 1) as u64;
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    let pts = rc["points"].as_u64().unwrap_or(0);
                    redeem_row = redeem_row.push(
                        button(text(format!("Redeem R{r_num} (T{t} {pts}pt)")).size(10))
                            .padding([3, 8])
                            .style(emerald_button_style)
                            .on_press(Message::Splendor(SplendorMsg::RedeemReserved(r_num))),
                    );
                }
            }
            if any {
                p_col = p_col.push(scrollable(redeem_row).direction(scrollable::Direction::Horizontal(
                    scrollable::Scrollbar::new().width(3).scroller_width(3),
                )));
            }
        }

        container(p_col)
            .padding([8, 10])
            .width(Length::Fill)
            .style(player_card_style(is_turn, is_me))
            .into()
    }

    fn view_player_detail_popover<'a>(&self, p: &'a Value, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let pname = p["name"].as_str().unwrap_or("?");
        let is_me = pname == self.username;
        let is_turn = !ctx.is_over && pname == ctx.curr;
        let score = p["score"].as_u64().unwrap_or(0);
        let pcards = p["purchased_count"].as_u64().unwrap_or(0);
        let tokens = p["total_tokens"].as_u64().unwrap_or(0);
        let gold = p["gold"].as_u64().unwrap_or(0);
        let rsv = json_slice(&p["reserved"]);
        let title_name = player_display_name(self.current_room.as_ref(), &self.username, pname, true);

        let header = row![
            column![
                text(title_name).size(15).color(name_color(is_turn, is_me)),
                text(format!(
                    "{score} pt  ·  {pcards} purchased  ·  {tokens}/10 tokens  ·  {}/3 reserved",
                    rsv.len()
                ))
                .size(11)
                .color(TEXT_MUTED),
            ]
            .spacing(2),
            Space::with_width(Length::Fill),
            button(text("Close").size(11))
                .padding([4, 10])
                .style(secondary_button_style)
                .on_press(Message::Splendor(SplendorMsg::CloseInspectPlayer)),
        ]
        .align_y(Alignment::Center);

        // 6-color breakdown table: Tokens / Cards / Power
        const COLOR_NAMES: [&str; 6] = ["White", "Blue", "Green", "Red", "Black", "Gold"];
        let mut grid_cols = Row::new().spacing(8).align_y(Alignment::Start).push(
            column![
                Space::with_height(Length::Fixed(16.0)),
                container(text("Tokens").size(11).color(TEXT_MUTED))
                    .height(Length::Fixed(24.0))
                    .center_y(Length::Fixed(24.0)),
                container(text("Cards").size(11).color(TEXT_MUTED))
                    .height(Length::Fixed(26.0))
                    .center_y(Length::Fixed(26.0)),
                container(text("Power").size(11).color(GOLD))
                    .height(Length::Fixed(18.0))
                    .center_y(Length::Fixed(18.0)),
            ]
            .spacing(6)
            .width(Length::Fixed(46.0)),
        );

        for c in 0..6usize {
            let g = if c < 5 { p["gems"][c].as_u64().unwrap_or(0) } else { gold };
            let b = if c < 5 { p["bonuses"][c].as_u64().unwrap_or(0) } else { 0 };
            let power = g + b;
            let card_badge: Element<'_, Message> = if c < 5 {
                bonus_badge(c, b.to_string(), 22.0, 26.0, 12, b == 0)
            } else {
                container(text("-").size(11).color(TEXT_MUTED))
                    .width(Length::Fixed(22.0))
                    .height(Length::Fixed(26.0))
                    .center_x(Length::Fixed(22.0))
                    .center_y(Length::Fixed(26.0))
                    .into()
            };
            let power_col = if power == 0 { TEXT_MUTED } else if c == 5 { GOLD_BRIGHT } else { TEXT_PRIMARY };
            grid_cols = grid_cols.push(
                column![
                    text(COLOR_NAMES[c]).size(10).color(TEXT_MUTED),
                    gem_chip(c, g.to_string(), 24.0, 12, g == 0),
                    card_badge,
                    container(text(power.to_string()).size(12).color(power_col))
                        .height(Length::Fixed(18.0))
                        .center_y(Length::Fixed(18.0)),
                ]
                .spacing(6)
                .width(Length::Fill)
                .align_x(Alignment::Center),
            );
        }

        // Owned cards (2 per row)
        let owned = json_slice(&p["purchased"]);
        let owned_total = if owned.is_empty() { pcards as usize } else { owned.len() };
        let mut owned_sec = Column::new()
            .spacing(6)
            .push(text(format!("OWNED CARDS ({owned_total})")).size(11).color(TEXT_MUTED));
        if owned.is_empty() {
            owned_sec = owned_sec.push(
                text(if pcards > 0 { "Purchased cards unavailable from server." } else { "No owned cards yet." })
                    .size(11)
                    .color(TEXT_MUTED),
            );
        } else {
            for pair in owned.chunks(2) {
                let mut pair_row = Row::new().spacing(8).width(Length::Fill);
                for card in pair {
                    let bonus = (card["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                    let pts = card["points"].as_u64().unwrap_or(0);
                    pair_row = pair_row.push(
                        container(
                            column![
                                card_top_row(pts, bonus, 18, 11, [2, 7]),
                                Space::with_height(Length::Fill),
                                cost_pills(&card["cost"], false, true, 10, None),
                            ]
                            .spacing(6)
                            .height(Length::Fill),
                        )
                        .padding([7, 9])
                        .width(Length::Fill)
                        .height(Length::Fixed(78.0))
                        .style(dev_card_style(bonus, false)),
                    );
                }
                if pair.len() == 1 {
                    pair_row = pair_row.push(Space::with_width(Length::Fill));
                }
                owned_sec = owned_sec.push(pair_row);
            }
        }

        // Reserved cards list
        let mut rsv_sec = Column::new()
            .spacing(6)
            .push(text(format!("RESERVED CARDS ({}/3)", rsv.len())).size(11).color(TEXT_MUTED));
        if rsv.is_empty() {
            rsv_sec = rsv_sec.push(text("No reserved cards.").size(11).color(TEXT_MUTED));
        } else {
            for (r_idx, rc) in rsv.iter().enumerate() {
                let r_num = (r_idx + 1) as u64;
                if rc["hidden"].as_bool().unwrap_or(false) {
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    rsv_sec = rsv_sec.push(
                        container(
                            row![
                                container(text("?").size(11).color(GOLD_BRIGHT))
                                    .width(Length::Fixed(22.0))
                                    .height(Length::Fixed(24.0))
                                    .center_x(Length::Fixed(22.0))
                                    .center_y(Length::Fixed(24.0))
                                    .style(reserved_mini_card_style(None, false)),
                                text(format!("R{r_num} · Blind Tier {t} (hidden)")).size(12).color(TEXT_MUTED),
                            ]
                            .spacing(8)
                            .align_y(Alignment::Center),
                        )
                        .padding([7, 10])
                        .width(Length::Fill)
                        .style(reserved_mini_card_style(None, false)),
                    );
                } else {
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    let b = (rc["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                    let pts = rc["points"].as_u64().unwrap_or(0);
                    let can_redeem = is_me
                        && ctx.my_turn
                        && ctx.phase == "MAIN"
                        && ctx.me.is_some_and(|m| can_afford_card(m, rc));

                    let mut card_row = row![
                        bonus_badge(b, GEM_CODES[b].to_string(), 22.0, 26.0, 10, false),
                        column![
                            row![
                                text(format!("R{r_num} · T{t}")).size(11).color(TEXT_MUTED),
                                text(format!("  {pts} pt")).size(12).color(GOLD_BRIGHT),
                            ]
                            .align_y(Alignment::Center),
                            cost_pills(&rc["cost"], false, true, 10, Some(19.0)),
                        ]
                        .spacing(3),
                        Space::with_width(Length::Fill),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center);

                    if is_me {
                        card_row = card_row.push(
                            button(text("Redeem").size(11))
                                .padding([5, 10])
                                .style(if can_redeem { emerald_button_style } else { secondary_button_style })
                                .on_press_maybe(
                                    can_redeem.then_some(Message::Splendor(SplendorMsg::RedeemReserved(r_num))),
                                ),
                        );
                    }
                    rsv_sec = rsv_sec.push(
                        container(card_row).padding([7, 10]).width(Length::Fill).style(dev_card_style(b, can_redeem)),
                    );
                }
            }
        }

        let scroll_body = scrollable(
            column![grid_cols, horizontal_rule(1), owned_sec, horizontal_rule(1), rsv_sec]
                .spacing(10)
                .padding(Padding { top: 0.0, right: 6.0, bottom: 0.0, left: 0.0 }),
        )
        .height(Length::Shrink);

        container(
            column![
                header,
                horizontal_rule(1),
                container(scroll_body).max_height(620.0),
                text("Tip: Click outside this box or press Close to dismiss.").size(10).color(TEXT_MUTED),
            ]
            .spacing(10),
        )
        .padding(14)
        .width(Length::Fixed(404.0))
        .style(popover_card_style)
        .into()
    }
}

// ======================================================================
// Splendor Colors & Widget Styles
// ======================================================================

// Splendor gem colors: 0=W, 1=U, 2=G, 3=R, 4=B, 5=Y(Gold)
const GEM_CODES: [&str; 6] = ["W", "U", "G", "R", "B", "Y"];

fn gem_color(idx: usize) -> Color {
    match idx {
        0 => Color::from_rgb(0.898, 0.918, 0.949), // White Diamond
        1 => Color::from_rgb(0.220, 0.525, 0.922), // Blue Sapphire
        2 => Color::from_rgb(0.165, 0.686, 0.435), // Green Emerald
        3 => Color::from_rgb(0.859, 0.255, 0.294), // Red Ruby
        4 => Color::from_rgb(0.275, 0.302, 0.365), // Black Onyx
        5 => Color::from_rgb(0.918, 0.722, 0.243), // Gold Wildcard
        _ => BORDER_SUBTLE,
    }
}

fn gem_text_color(idx: usize) -> Color {
    if matches!(idx, 0 | 5) { TEXT_DARK } else { Color::WHITE }
}

fn card_tint_bg(bonus_idx: usize) -> Color {
    match bonus_idx {
        0 => Color::from_rgb(0.155, 0.176, 0.235),
        1 => Color::from_rgb(0.102, 0.157, 0.263),
        2 => Color::from_rgb(0.090, 0.188, 0.176),
        3 => Color::from_rgb(0.220, 0.118, 0.161),
        4 => Color::from_rgb(0.133, 0.145, 0.188),
        _ => BG_CARD,
    }
}

fn noble_card_style(eligible: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        let (bg, border, w) = if eligible {
            (Color::from_rgb(0.35, 0.27, 0.12), GOLD_BRIGHT, 2.0)
        } else {
            (Color::from_rgb(0.22, 0.18, 0.10), GOLD, 1.2)
        };
        box_style(bg, TEXT_PRIMARY, border, w, 8.0, shadow(0.30, 2.0, 6.0))
    }
}

fn dev_card_style(bonus_idx: usize, affordable: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        let sh = if affordable {
            Shadow { color: Color::from_rgba(0.95, 0.81, 0.48, 0.22), offset: Vector::new(0.0, 2.0), blur_radius: 10.0 }
        } else {
            shadow(0.25, 2.0, 5.0)
        };
        box_style(
            card_tint_bg(bonus_idx),
            TEXT_PRIMARY,
            if affordable { GOLD_BRIGHT } else { BORDER_SUBTLE },
            if affordable { 2.0 } else { 1.0 },
            9.0,
            sh,
        )
    }
}

fn gem_dot_style(gem_idx: usize) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        box_style(
            gem_color(gem_idx),
            gem_text_color(gem_idx),
            Color::from_rgba(1.0, 1.0, 1.0, 0.25),
            1.0,
            10.0,
            Shadow::default(),
        )
    }
}

fn gem_badge(gem_idx: usize, dimmed: bool, radius: f32, with_shadow: bool) -> container::Style {
    let base = gem_color(gem_idx);
    let bg = if dimmed { Color::from_rgba(base.r, base.g, base.b, 0.15) } else { base };
    let border = if dimmed {
        Color::from_rgba(base.r, base.g, base.b, 0.29)
    } else if gem_idx == 5 {
        GOLD_BRIGHT
    } else if gem_idx == 4 {
        Color::from_rgba(0.76, 0.81, 0.91, 0.58)
    } else {
        Color::from_rgba(1.0, 1.0, 1.0, 0.40)
    };
    let fg = if dimmed { TEXT_MUTED } else { gem_text_color(gem_idx) };
    let w = if gem_idx == 5 && !dimmed && !with_shadow { 1.8 } else { 1.2 };
    let sh = if with_shadow && !dimmed { shadow(0.35, 1.0, 3.0) } else { Shadow::default() };
    box_style(bg, fg, border, w, radius, sh)
}

/// Circular token chip for player gem/gold counts.
fn gem_token_chip_style(gem_idx: usize, dimmed: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| gem_badge(gem_idx, dimmed, 12.0, false)
}

/// Rounded-square mini card badge for permanent bonus cards.
fn bonus_card_badge_style(gem_idx: usize, dimmed: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| gem_badge(gem_idx, dimmed, 4.5, true)
}

/// Miniature golden-bordered card slot representing a reserved card.
fn reserved_mini_card_style(bonus_idx: Option<usize>, can_redeem: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        let bg = bonus_idx.map(card_tint_bg).unwrap_or(Color::from_rgb(0.09, 0.11, 0.17));
        let border = if can_redeem { EMERALD } else if bonus_idx.is_some() { GOLD_BRIGHT } else { GOLD };
        box_style(bg, TEXT_PRIMARY, border, if can_redeem { 1.8 } else { 1.3 }, 4.5, shadow(0.30, 1.0, 3.0))
    }
}

fn gem_bank_button_style(gem_idx: usize, selected_count: usize) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| {
        let base = gem_color(gem_idx);
        let (bg, fg) = match status {
            button::Status::Disabled => (Color::from_rgba(base.r, base.g, base.b, 0.28), TEXT_MUTED),
            button::Status::Hovered => (
                Color::from_rgba((base.r + 0.08).min(1.0), (base.g + 0.08).min(1.0), (base.b + 0.08).min(1.0), 1.0),
                gem_text_color(gem_idx),
            ),
            _ => (base, gem_text_color(gem_idx)),
        };
        let border = if selected_count > 0 { GOLD_BRIGHT } else { Color::from_rgba(1.0, 1.0, 1.0, 0.30) };
        solid_btn(bg, fg, border, if selected_count > 0 { 2.5 } else { 1.2 }, 24.0)
    }
}

// ======================================================================
// Pure Splendor UI Helpers
// ======================================================================

fn name_color(is_turn: bool, is_me: bool) -> Color {
    if is_turn { GOLD_BRIGHT } else if is_me { CYAN } else { TEXT_PRIMARY }
}

fn player_display_name(room: Option<&Value>, viewer: &str, pname: &str, dot_sep: bool) -> String {
    let seat = room
        .map(|r| json_slice(&r["players"]))
        .unwrap_or(&[])
        .iter()
        .find(|s| s["name"].as_str() == Some(pname));
    let is_bot = seat.and_then(|s| s["is_bot"].as_bool()).unwrap_or(false);
    let del = seat.and_then(|s| s["delegate_model"].as_str());
    let is_me = pname == viewer;
    if dot_sep {
        match (is_me, is_bot, del) {
            (true, _, Some(dm)) => format!("{pname} (YOU) · AUTO: {dm}"),
            (true, _, None) => format!("{pname} (YOU)"),
            (false, true, _) => format!("{pname} · BOT"),
            (false, false, Some(dm)) => format!("{pname} · AUTO: {dm}"),
            (false, false, None) => pname.to_string(),
        }
    } else {
        match (is_me, is_bot, del) {
            (true, _, Some(dm)) => format!("{pname} (YOU) [AUTO: {dm}]"),
            (true, _, None) => format!("{pname} (YOU)"),
            (false, true, _) => format!("{pname} [BOT]"),
            (false, false, Some(dm)) => format!("{pname} [AUTO: {dm}]"),
            (false, false, None) => pname.to_string(),
        }
    }
}

fn gem_chip<'a>(c: usize, label: String, size: f32, text_size: u16, dimmed: bool) -> Element<'a, Message> {
    container(text(label).size(text_size))
        .width(Length::Fixed(size))
        .height(Length::Fixed(size))
        .center_x(Length::Fixed(size))
        .center_y(Length::Fixed(size))
        .style(gem_token_chip_style(c, dimmed))
        .into()
}

fn bonus_badge<'a>(
    c: usize,
    label: String,
    w: f32,
    h: f32,
    text_size: u16,
    dimmed: bool,
) -> Element<'a, Message> {
    container(text(label).size(text_size))
        .width(Length::Fixed(w))
        .height(Length::Fixed(h))
        .center_x(Length::Fixed(w))
        .center_y(Length::Fixed(h))
        .style(bonus_card_badge_style(c, dimmed))
        .into()
}

fn card_top_row<'a>(pts: u64, bonus: usize, pts_size: u16, badge_size: u16, pad: [u16; 2]) -> Row<'a, Message> {
    let badge = container(text(GEM_CODES[bonus]).size(badge_size).color(gem_text_color(bonus)))
        .padding(pad)
        .style(gem_dot_style(bonus));
    row![
        text(pts.to_string()).size(pts_size).color(if pts > 0 { GOLD_BRIGHT } else { TEXT_MUTED }),
        Space::with_width(Length::Fill),
        badge,
    ]
    .align_y(Alignment::Center)
}

fn cost_pills<'a>(
    cost: &Value,
    show_code: bool,
    show_free: bool,
    text_size: u16,
    circle_size: Option<f32>,
) -> Row<'a, Message> {
    let mut row_w = Row::new().spacing(4).align_y(Alignment::Center);
    let mut any = false;
    for (c, v) in json_slice(cost).iter().take(5).enumerate() {
        let amt = v.as_u64().unwrap_or(0);
        if amt == 0 {
            continue;
        }
        any = true;
        let lbl = if show_code { format!("{amt}{}", GEM_CODES[c]) } else { amt.to_string() };
        let item: Element<'a, Message> = match circle_size {
            Some(sz) => gem_chip(c, lbl, sz, text_size, false),
            None => container(text(lbl).size(text_size).color(gem_text_color(c)))
                .padding([2, 6])
                .style(gem_dot_style(c))
                .into(),
        };
        row_w = row_w.push(item);
    }
    if show_free && !any {
        row_w = row_w.push(text("FREE").size(text_size).color(EMERALD));
    }
    row_w
}

fn can_afford_card(me: &Value, card: &Value) -> bool {
    let gold_needed: u64 = (0..5)
        .map(|c| {
            let cost = card["cost"][c].as_u64().unwrap_or(0);
            let bonus = me["bonuses"][c].as_u64().unwrap_or(0);
            let gems = me["gems"][c].as_u64().unwrap_or(0);
            cost.saturating_sub(bonus).saturating_sub(gems)
        })
        .sum();
    gold_needed <= me["gold"].as_u64().unwrap_or(0)
}
