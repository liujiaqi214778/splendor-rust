//! Splendor `GameGui` plugin: state, actions, board rendering, and gem/card styles (`UiScale`-adaptive).

use iced::alignment::Horizontal;
use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, row, scrollable, stack, text,
};
use iced::{Alignment, Color, Element, Length, Padding, Shadow, Theme, Vector};
use serde_json::{Value, json};

use super::Message;
use super::plugin::{
    GameGui, GameGuiFactory, GameUiEffect, GameUiMsg, GameViewCtx, LobbyButtonAccent, game_msg,
};
use super::theme::{
    BG_CARD, BORDER_SUBTLE, CYAN, CYAN_BG, DANGER, EMERALD, EMERALD_BG, GOLD, GOLD_BRIGHT,
    TEXT_DARK, TEXT_MUTED, TEXT_PRIMARY, UiScale, box_style, danger_button_style,
    emerald_button_style, gold_button_style, header_style, panel_style, pill_style,
    player_card_style, popover_card_style, secondary_button_style, shadow, solid_btn,
    status_zone_button_style,
};
use super::widgets::{
    font_scale_controls, format_spectators, json_slice, pill, view_auto_play_strip,
    view_chat_panel, view_overlay_backdrop, view_page_shell,
};

pub(super) struct SplendorGuiFactory;

impl GameGuiFactory for SplendorGuiFactory {
    fn game_id(&self) -> &'static str {
        "Splendor"
    }

    fn display_name(&self) -> &'static str {
        "Splendor"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["splendor"]
    }

    fn lobby_accent(&self) -> LobbyButtonAccent {
        LobbyButtonAccent::Gold
    }

    fn create(&self) -> Box<dyn GameGui> {
        Box::new(SplendorGui::default())
    }
}

#[derive(Default)]
struct SplendorGui {
    selected_gems: Vec<usize>,
    inspected_player: Option<String>,
}

#[derive(Debug, Clone)]
enum SplendorMsg {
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
    shell: GameViewCtx<'a>,
    curr: &'a str,
    phase: &'a str,
    is_over: bool,
    my_turn: bool,
    is_spectator: bool,
    me: Option<&'a Value>,
}

impl GameGui for SplendorGui {
    fn reset(&mut self) {
        self.selected_gems.clear();
        self.inspected_player = None;
    }

    fn on_delegate_started(&mut self) {
        self.selected_gems.clear();
    }

    fn update(&mut self, raw_msg: &GameUiMsg, ctx: GameViewCtx<'_>) -> GameUiEffect {
        let Some(msg) = raw_msg.downcast_ref::<SplendorMsg>() else {
            return GameUiEffect::None;
        };
        match msg {
            SplendorMsg::ToggleGem(c_idx) => {
                self.toggle_gem(*c_idx, ctx.view);
                GameUiEffect::None
            }
            SplendorMsg::ClearSelectedGems => {
                self.selected_gems.clear();
                GameUiEffect::None
            }
            SplendorMsg::ConfirmTakeGems => {
                if self.selected_gems.is_empty() {
                    return GameUiEffect::None;
                }
                let colors: Vec<String> = self
                    .selected_gems
                    .drain(..)
                    .map(|i| GEM_CODES[i].to_lowercase())
                    .collect();
                GameUiEffect::Action(json!({ "type": "take_gems", "colors": colors }))
            }
            SplendorMsg::BuyBoardCard(tier, slot) => {
                self.selected_gems.clear();
                GameUiEffect::Action(json!({ "type": "buy_board", "tier": tier, "slot": slot }))
            }
            SplendorMsg::ReserveBoardCard(tier, slot) => {
                self.selected_gems.clear();
                GameUiEffect::Action(json!({ "type": "reserve", "tier": tier, "slot": slot }))
            }
            SplendorMsg::RedeemReserved(idx) => {
                self.selected_gems.clear();
                GameUiEffect::Action(json!({ "type": "buy_reserved", "index": idx }))
            }
            SplendorMsg::DiscardGem(c_idx) => {
                let code = GEM_CODES[(*c_idx).min(5)].to_lowercase();
                GameUiEffect::Action(json!({ "type": "discard_gems", "colors": [code] }))
            }
            SplendorMsg::ChooseNoble(idx) => {
                GameUiEffect::Action(json!({ "type": "choose_noble", "index": idx }))
            }
            SplendorMsg::PassTurn => {
                self.selected_gems.clear();
                GameUiEffect::Action(json!({ "type": "pass" }))
            }
            SplendorMsg::ToggleInspectPlayer(name) => {
                self.inspected_player = (self.inspected_player.as_deref() != Some(name.as_str()))
                    .then(|| name.clone());
                GameUiEffect::None
            }
            SplendorMsg::CloseInspectPlayer => {
                self.inspected_player = None;
                GameUiEffect::None
            }
        }
    }

    fn view<'a>(&'a self, shell: GameViewCtx<'a>) -> Element<'a, Message> {
        let s = shell.scale;
        let view = shell.view;
        let curr = view["current_player"].as_str().unwrap_or("-");
        let phase = view["phase"].as_str().unwrap_or("MAIN");
        let is_over = view["is_over"].as_bool().unwrap_or(false) || shell.game_over_summary.is_some();
        let me = json_slice(&view["players"])
            .iter()
            .find(|p| p["name"].as_str() == Some(shell.username));

        let ctx = TurnCtx {
            shell,
            curr,
            phase,
            is_over,
            my_turn: !is_over && shell.delegated_model.is_none() && curr == shell.username,
            is_spectator: me.is_none(),
            me,
        };

        let header = self.view_header(&ctx);
        let mut board_col = column![self.view_nobles_strip(&ctx), self.view_market(&ctx)].spacing(s.sp(9.0));
        if !ctx.is_over && !ctx.is_spectator {
            board_col = board_col.push(view_auto_play_strip(
                shell.delegated_model,
                shell.available_bots.len(),
                s,
            ));
        }
        if let Some(banner) = self.view_subphase_banner(&ctx) {
            board_col = board_col.push(banner);
        }
        board_col = board_col
            .push(Space::with_height(Length::Fill))
            .push(self.view_bank_bar(&ctx));

        let left_board = container(board_col).width(Length::FillPortion(72)).height(Length::Fill);
        let right_sidebar = column![
            self.view_players_sidebar(&ctx),
            view_chat_panel(shell.feed, shell.chat_input, s),
        ]
        .spacing(s.sp(9.0))
        .width(Length::FillPortion(28))
        .height(Length::Fill);

        let base_view = view_page_shell(
            header,
            shell.status_error,
            row![left_board, right_sidebar].spacing(s.sp(11.0)).height(Length::Fill).into(),
            10.0,
            s,
        );

        if let Some(target_name) = self.inspected_player.as_deref()
            && let Some(target_p) = json_slice(&view["players"])
                .iter()
                .find(|p| p["name"].as_str() == Some(target_name))
        {
            let popover = self.view_player_detail_popover(target_p, &ctx);
            let overlay = view_overlay_backdrop(
                popover,
                Alignment::End,
                Alignment::Start,
                Padding { top: s.px(52.0), right: 20.0, bottom: 18.0, left: 18.0 },
                game_msg(SplendorMsg::CloseInspectPlayer),
            );
            return stack![base_view, overlay].into();
        }
        base_view
    }
}

impl SplendorGui {
    fn toggle_gem(&mut self, c_idx: usize, view: &Value) {
        if c_idx >= 5 {
            return;
        }
        let bank_qty = view["bank"]["gems"][c_idx].as_u64().unwrap_or(0);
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

    fn view_header<'a>(&self, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let rid = ctx.shell.room.and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let round = ctx.shell.view["round"].as_u64().unwrap_or(1);
        let goal = ctx.shell.view["winning_score"].as_u64().unwrap_or(15);
        let final_round = ctx.shell.view["final_round"].as_bool().unwrap_or(false);

        let (turn_text, bg, fg, border) = if ctx.is_over {
            ("MATCH FINISHED".to_string(), EMERALD_BG, EMERALD, BORDER_SUBTLE)
        } else if ctx.is_spectator {
            (format!("SPECTATING  ·  Turn: {} ({})", ctx.curr, ctx.phase), CYAN_BG, CYAN, CYAN)
        } else if let Some(model) = ctx.shell.delegated_model {
            (format!("AUTO-PLAY: {model}  (Turn: {})", ctx.curr), CYAN_BG, CYAN, CYAN)
        } else if ctx.my_turn {
            (format!("YOUR TURN ({})", ctx.phase), GOLD, TEXT_DARK, GOLD_BRIGHT)
        } else {
            (format!("Turn: {} ({})", ctx.curr, ctx.phase), BG_CARD, TEXT_PRIMARY, BORDER_SUBTLE)
        };

        let timer = if ctx.shell.turn_timeout_sec > 0 {
            format!("Timer: {}s", ctx.shell.turn_timeout_sec)
        } else {
            "Timer: ∞".to_string()
        };
        let round_label = if final_round {
            format!("Room #{rid} · Round {round} [FINAL] · Goal {goal}")
        } else {
            format!("Room #{rid} · Round {round} · Goal {goal}")
        };

        container(
            row![
                text("SPLENDOR RUST").size(s.font(16.0)).color(GOLD_BRIGHT),
                Space::with_width(s.sp(10.0)),
                text(round_label).size(s.font(12.0)).color(if final_round { DANGER } else { TEXT_MUTED }),
                Space::with_width(Length::Fill),
                pill(turn_text, 12.0, [5.0, 15.0], bg, fg, border, s),
                Space::with_width(Length::Fill),
                font_scale_controls(s, false),
                pill(timer, 11.0, [4.0, 9.0], BG_CARD, TEXT_MUTED, BORDER_SUBTLE, s),
                button(text(if ctx.is_spectator { "Leave Watch" } else { "Leave" }).size(s.font(11.5)))
                    .padding(s.pad(5.0, 11.0))
                    .style(danger_button_style)
                    .on_press(Message::LeaveRoom),
            ]
            .spacing(s.sp(8.0))
            .align_y(Alignment::Center),
        )
        .padding(s.pad(8.0, 14.0))
        .width(Length::Fill)
        .style(header_style)
        .into()
    }

    fn view_nobles_strip<'a>(&self, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let eligible: Vec<u64> = json_slice(&ctx.shell.view["eligible_nobles"])
            .iter()
            .filter_map(|v| v.as_u64())
            .collect();

        let mut nobles_row = Row::new().spacing(s.sp(10.0)).align_y(Alignment::Center);
        for (idx, n) in json_slice(&ctx.shell.view["nobles"]).iter().enumerate() {
            let n_num = (idx + 1) as u64;
            let pts = n["points"].as_u64().unwrap_or(3);
            let is_elig = ctx.my_turn && ctx.phase == "CHOOSE_NOBLE" && eligible.contains(&n_num);

            let mut n_col = column![
                row![
                    text(format!("+{pts} pt")).size(s.font(13.0)).color(GOLD_BRIGHT),
                    Space::with_width(Length::Fill),
                    text(format!("#{n_num}")).size(s.font(10.5)).color(TEXT_MUTED),
                ],
                cost_pills(&n["cost"], true, false, 10.5, None, s),
            ]
            .spacing(s.sp(5.0));

            if is_elig {
                n_col = n_col.push(
                    button(text("Claim").size(s.font(10.5)))
                        .padding(s.pad(3.0, 9.0))
                        .style(gold_button_style)
                        .on_press(game_msg(SplendorMsg::ChooseNoble(n_num))),
                );
            }
            nobles_row = nobles_row.push(
                container(n_col)
                    .padding(s.pad(7.0, 10.0))
                    .width(Length::Fixed(s.px(146.0)))
                    .style(noble_card_style(is_elig)),
            );
        }

        container(
            column![text("NOBLES").size(s.font(10.5)).color(TEXT_MUTED), nobles_row]
                .spacing(s.sp(5.0))
                .align_x(Alignment::Center),
        )
        .padding(s.pad(7.0, 12.0))
        .width(Length::Fill)
        .style(panel_style)
        .into()
    }

    fn view_market<'a>(&self, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let main_turn = ctx.my_turn && ctx.phase == "MAIN";
        let can_reserve = main_turn && ctx.me.is_some_and(|m| json_slice(&m["reserved"]).len() < 3);
        let card_h = s.px(98.0);

        let mut tiers_col = Column::new().spacing(s.sp(9.0));
        for (tier, dots) in [(3u64, "• • •"), (2, "• •"), (1, "•")] {
            let t_key = tier.to_string();
            let deck_left = ctx.shell.view["deck_counts"][&t_key]
                .as_u64()
                .or_else(|| ctx.shell.view["decks"][&t_key].as_u64())
                .unwrap_or(0);

            let deck_btn = button(
                column![
                    text(format!("Tier {tier}")).size(s.font(12.0)).color(TEXT_PRIMARY),
                    text(dots).size(s.font(13.0)).color(GOLD),
                    text(format!("({deck_left})")).size(s.font(10.5)).color(TEXT_MUTED),
                ]
                .spacing(s.sp(3.0))
                .align_x(Alignment::Center)
                .width(Length::Fill),
            )
            .width(Length::Fixed(s.px(76.0)))
            .height(Length::Fixed(card_h))
            .padding(s.sp(7.0))
            .style(secondary_button_style)
            .on_press_maybe(
                (can_reserve && deck_left > 0)
                    .then_some(game_msg(SplendorMsg::ReserveBoardCard(tier, None))),
            );

            let mut tier_row = Row::new().spacing(s.sp(9.0)).align_y(Alignment::Center).push(deck_btn);
            let cards = json_slice(&ctx.shell.view["board"][&t_key]);

            for slot_idx in 0..4usize {
                let slot_widget: Element<'a, Message> = if let Some(card) = cards.get(slot_idx) {
                    let slot_num = (slot_idx + 1) as u64;
                    let bonus = (card["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                    let pts = card["points"].as_u64().unwrap_or(0);
                    let affordable = main_turn && ctx.me.is_some_and(|m| can_afford_card(m, card));

                    let actions = row![
                        button(text("Buy").size(s.font(10.5)))
                            .padding(s.pad(3.0, 9.0))
                            .style(if affordable { emerald_button_style } else { secondary_button_style })
                            .on_press_maybe(
                                affordable.then_some(game_msg(SplendorMsg::BuyBoardCard(tier, slot_num)))
                            ),
                        button(text("Rsv").size(s.font(10.5)))
                            .padding(s.pad(3.0, 7.0))
                            .style(secondary_button_style)
                            .on_press_maybe(can_reserve.then_some(game_msg(
                                SplendorMsg::ReserveBoardCard(tier, Some(slot_num))
                            ))),
                    ]
                    .spacing(s.sp(5.0));

                    container(
                        column![
                            card_top_row(pts, bonus, 18.0, 11.5, 3.0, 7.0, s),
                            Space::with_height(Length::Fill),
                            row![
                                cost_pills(&card["cost"], false, false, 10.5, None, s),
                                Space::with_width(Length::Fill),
                                actions,
                            ]
                            .align_y(Alignment::Center),
                        ]
                        .spacing(s.sp(5.0))
                        .height(Length::Fill),
                    )
                    .padding(s.pad(7.0, 9.0))
                    .width(Length::Fill)
                    .height(Length::Fixed(card_h))
                    .style(dev_card_style(bonus, affordable))
                    .into()
                } else {
                    container(text("Empty").size(s.font(11.5)).color(TEXT_MUTED))
                        .width(Length::Fill)
                        .height(Length::Fixed(card_h))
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

    fn view_subphase_banner<'a>(&self, ctx: &TurnCtx<'a>) -> Option<Element<'a, Message>> {
        let s = ctx.shell.scale;
        if let Some(summary) = ctx.shell.game_over_summary {
            return Some(
                container(
                    row![
                        text(summary).size(s.font(14.0)).color(GOLD_BRIGHT),
                        Space::with_width(Length::Fill),
                        button(text("Return to Waiting Room").size(s.font(12.0)))
                            .padding(s.pad(7.0, 14.0))
                            .style(gold_button_style)
                            .on_press(Message::ReturnToRoomAfterGame),
                    ]
                    .align_y(Alignment::Center),
                )
                .padding(s.pad(9.0, 14.0))
                .width(Length::Fill)
                .style(noble_card_style(true))
                .into(),
            );
        }
        if ctx.my_turn && ctx.phase == "DISCARD_GEMS" {
            let excess = ctx.shell.view["excess_gems"].as_u64().unwrap_or(1);
            let mut disc_row = Row::new().spacing(s.sp(7.0)).align_y(Alignment::Center).push(
                text(format!("Token cap exceeded! Discard {excess} token(s):"))
                    .size(s.font(12.0))
                    .color(GOLD_BRIGHT),
            );
            for c in 0..6usize {
                let held = if c < 5 {
                    ctx.me.and_then(|m| m["gems"][c].as_u64()).unwrap_or(0)
                } else {
                    ctx.me.and_then(|m| m["gold"].as_u64()).unwrap_or(0)
                };
                if held > 0 {
                    disc_row = disc_row.push(
                        button(text(format!("-1 {} ({held})", GEM_CODES[c])).size(s.font(11.5)))
                            .padding(s.pad(5.0, 10.0))
                            .style(gem_bank_button_style(c, 0))
                            .on_press(game_msg(SplendorMsg::DiscardGem(c))),
                    );
                }
            }
            return Some(
                container(disc_row)
                    .padding(s.pad(7.0, 12.0))
                    .width(Length::Fill)
                    .style(noble_card_style(true))
                    .into(),
            );
        }
        if ctx.my_turn && ctx.phase == "CHOOSE_NOBLE" {
            return Some(
                container(
                    text("Multiple Nobles qualify! Click 'Claim' on one of the highlighted Nobles above.")
                        .size(s.font(12.0))
                        .color(GOLD_BRIGHT),
                )
                .padding(s.pad(7.0, 12.0))
                .width(Length::Fill)
                .style(noble_card_style(true))
                .into(),
            );
        }
        None
    }

    fn view_bank_bar<'a>(&self, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let can_pick = ctx.my_turn && ctx.phase == "MAIN";
        let btn_h = s.px(50.0);
        let mut bank_row = Row::new().spacing(s.sp(9.0)).align_y(Alignment::Center);

        for c in 0..5usize {
            let qty = ctx.shell.view["bank"]["gems"][c].as_u64().unwrap_or(0);
            let sel = self.selected_gems.iter().filter(|&&x| x == c).count();
            let lbl = if sel > 0 {
                format!("{}\nx{qty} (+{sel})", GEM_CODES[c])
            } else {
                format!("{}\nx{qty}", GEM_CODES[c])
            };
            bank_row = bank_row.push(
                button(
                    text(lbl)
                        .size(s.font(11.5))
                        .align_x(Horizontal::Center)
                        .width(Length::Fill),
                )
                .width(Length::Fixed(s.px(60.0)))
                .height(Length::Fixed(btn_h))
                .padding(s.sp(4.0))
                .style(gem_bank_button_style(c, sel))
                .on_press_maybe((can_pick && qty > 0).then_some(game_msg(SplendorMsg::ToggleGem(c)))),
            );
        }

        let gold_qty = ctx.shell.view["bank"]["gold"].as_u64().unwrap_or(0);
        let gold_fg = if gold_qty > 0 { TEXT_DARK } else { TEXT_MUTED };
        let gold_w = s.px(66.0);
        bank_row = bank_row.push(
            container(
                text(format!("Y (Rsv)\nx{gold_qty}"))
                    .size(s.font(10.5))
                    .align_x(Horizontal::Center)
                    .color(gold_fg),
            )
            .width(Length::Fixed(gold_w))
            .height(Length::Fixed(btn_h))
            .center_x(Length::Fixed(gold_w))
            .center_y(Length::Fixed(btn_h))
            .style(pill_style(if gold_qty > 0 { gem_color(5) } else { BG_CARD }, gold_fg, GOLD_BRIGHT)),
        );

        if ctx.is_spectator {
            bank_row = bank_row
                .push(Space::with_width(Length::Fill))
                .push(pill("Spectating live match (read-only)", 11.5, [7.0, 13.0], CYAN_BG, CYAN, CYAN, s));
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
                    button(text(sel_preview).size(s.font(12.5)))
                        .padding(s.pad(9.0, 16.0))
                        .style(gold_button_style)
                        .on_press_maybe(
                            (can_pick && !self.selected_gems.is_empty())
                                .then_some(game_msg(SplendorMsg::ConfirmTakeGems)),
                        ),
                )
                .push(
                    button(text("Clear").size(s.font(11.5)))
                        .padding(s.pad(9.0, 11.0))
                        .style(secondary_button_style)
                        .on_press_maybe(
                            (!self.selected_gems.is_empty())
                                .then_some(game_msg(SplendorMsg::ClearSelectedGems)),
                        ),
                )
                .push(
                    button(text("Pass").size(s.font(12.5)))
                        .padding(s.pad(9.0, 13.0))
                        .style(secondary_button_style)
                        .on_press_maybe(can_pick.then_some(game_msg(SplendorMsg::PassTurn))),
                );
        }

        container(bank_row)
            .padding(s.pad(9.0, 12.0))
            .width(Length::Fill)
            .style(panel_style)
            .into()
    }

    fn view_players_sidebar<'a>(&'a self, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let mut players_col = Column::new().spacing(s.sp(7.0));
        for p in json_slice(&ctx.shell.view["players"]) {
            players_col = players_col.push(self.view_player_card(p, ctx));
        }

        let specs = format_spectators(ctx.shell.room, ctx.shell.username);
        let mut panel_col = column![
            row![
                text("PLAYERS").size(s.font(11.5)).color(TEXT_MUTED),
                Space::with_width(Length::Fill),
                text("Click status for details").size(s.font(10.0)).color(TEXT_MUTED),
            ]
            .align_y(Alignment::Center),
            scrollable(players_col).height(Length::FillPortion(5)),
        ]
        .spacing(s.sp(6.0));

        if !specs.is_empty() {
            panel_col = panel_col.push(
                text(format!("Spectators ({}): {}", specs.len(), specs.join(", ")))
                    .size(s.font(10.5))
                    .color(CYAN),
            );
        }

        container(panel_col)
            .padding(s.sp(10.0))
            .width(Length::Fill)
            .height(Length::FillPortion(55))
            .style(panel_style)
            .into()
    }

    fn view_player_card<'a>(&'a self, p: &'a Value, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let pname = p["name"].as_str().unwrap_or("?");
        let is_me = pname == ctx.shell.username;
        let is_turn = !ctx.is_over && pname == ctx.curr;
        let score = p["score"].as_u64().unwrap_or(0);
        let pcards = p["purchased_count"].as_u64().unwrap_or(0);
        let tokens = p["total_tokens"].as_u64().unwrap_or(0);
        let gold = p["gold"].as_u64().unwrap_or(0);
        let rsv = json_slice(&p["reserved"]);
        let main_my_turn = is_me && ctx.my_turn && ctx.phase == "MAIN";

        let mut token_row = Row::new()
            .spacing(s.sp(4.0))
            .align_y(Alignment::Center)
            .push(text("Gems").size(s.font(10.0)).color(TEXT_MUTED).width(Length::Fixed(s.px(36.0))));
        let mut any_token = false;
        for c in 0..5usize {
            let g = p["gems"][c].as_u64().unwrap_or(0);
            if g > 0 {
                any_token = true;
                token_row = token_row.push(gem_chip(c, g.to_string(), s.px(21.0), s.font(10.5), false));
            }
        }
        if gold > 0 {
            if any_token {
                token_row = token_row.push(Space::with_width(Length::Fixed(3.0)));
            }
            any_token = true;
            token_row = token_row.push(gem_chip(5, gold.to_string(), s.px(21.0), s.font(10.5), false));
        }
        if !any_token {
            token_row = token_row.push(text("-").size(s.font(10.5)).color(TEXT_MUTED));
        }

        let mut card_row = Row::new()
            .spacing(s.sp(4.0))
            .align_y(Alignment::Center)
            .push(text("Cards").size(s.font(10.0)).color(TEXT_MUTED).width(Length::Fixed(s.px(36.0))));
        let mut any_bonus = false;
        for c in 0..5usize {
            let b = p["bonuses"][c].as_u64().unwrap_or(0);
            if b > 0 {
                any_bonus = true;
                card_row = card_row.push(bonus_badge(c, b.to_string(), s.px(19.0), s.px(23.0), s.font(10.5), false));
            }
        }
        if !any_bonus && rsv.is_empty() {
            card_row = card_row.push(text("-").size(s.font(10.5)).color(TEXT_MUTED));
        }
        if !rsv.is_empty() {
            if any_bonus {
                card_row = card_row.push(
                    container(Space::with_width(Length::Fixed(1.0)))
                        .height(Length::Fixed(s.px(16.0)))
                        .style(|_| container::Style {
                            background: Some(iced::Background::Color(BORDER_SUBTLE)),
                            ..Default::default()
                        }),
                );
            }
            let mw = s.px(21.0);
            let mh = s.px(25.0);
            for rc in rsv {
                let mini: Element<'a, Message> = if rc["hidden"].as_bool().unwrap_or(false) {
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    container(
                        column![
                            text(format!("T{t}")).size(s.font(8.0)).color(GOLD),
                            text("?").size(s.font(9.5)).color(GOLD_BRIGHT),
                        ]
                        .align_x(Alignment::Center)
                        .spacing(0),
                    )
                    .width(Length::Fixed(mw))
                    .height(Length::Fixed(mh))
                    .center_x(Length::Fixed(mw))
                    .center_y(Length::Fixed(mh))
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
                                .size(s.font(9.5))
                                .color(if can_redeem { EMERALD } else { GOLD_BRIGHT }),
                        ]
                        .align_x(Alignment::Center)
                        .spacing(1),
                    )
                    .width(Length::Fixed(mw))
                    .height(Length::Fixed(mh))
                    .center_x(Length::Fixed(mw))
                    .center_y(Length::Fixed(mh))
                    .style(reserved_mini_card_style(Some(b), can_redeem))
                    .into()
                };
                card_row = card_row.push(mini);
            }
        }

        let is_inspected = self.inspected_player.as_deref() == Some(pname);
        let status_zone = button(
            row![
                column![token_row, card_row].spacing(s.sp(4.0)).width(Length::Fill),
                text(if is_inspected { "v" } else { ">" })
                    .size(s.font(10.5))
                    .color(if is_inspected { GOLD_BRIGHT } else { TEXT_MUTED }),
            ]
            .align_y(Alignment::Center)
            .spacing(s.sp(4.0)),
        )
        .padding(s.pad(5.0, 7.0))
        .width(Length::Fill)
        .style(status_zone_button_style(is_inspected))
        .on_press(game_msg(SplendorMsg::ToggleInspectPlayer(pname.to_string())));

        let (display_name, delegate_model) =
            player_display_name(ctx.shell.room, ctx.shell.username, pname, false);
        let mut header_col = Column::new().spacing(2).push(
            row![
                text(display_name).size(s.font(12.0)).color(name_color(is_turn, is_me)),
                Space::with_width(Length::Fill),
                text(format!("{score} pt · {pcards}c")).size(s.font(12.0)).color(GOLD_BRIGHT),
                text(format!("  {tokens}/10"))
                    .size(s.font(10.5))
                    .color(if tokens >= 10 { DANGER } else { TEXT_MUTED }),
            ]
            .align_y(Alignment::Center),
        );
        if let Some(dm) = delegate_model {
            header_col = header_col.push(
                text(format!("AUTO: {dm}")).size(s.font(9.5)).color(CYAN),
            );
        }
        let mut p_col = column![header_col, status_zone].spacing(s.sp(5.0));

        if main_my_turn && !rsv.is_empty() {
            let mut redeem_row = Row::new().spacing(s.sp(5.0));
            let mut any = false;
            for (r_idx, rc) in rsv.iter().enumerate() {
                if !rc["hidden"].as_bool().unwrap_or(false) && ctx.me.is_some_and(|m| can_afford_card(m, rc)) {
                    any = true;
                    let r_num = (r_idx + 1) as u64;
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    let pts = rc["points"].as_u64().unwrap_or(0);
                    redeem_row = redeem_row.push(
                        button(text(format!("Redeem R{r_num} (T{t} {pts}pt)")).size(s.font(10.0)))
                            .padding(s.pad(3.0, 7.0))
                            .style(emerald_button_style)
                            .on_press(game_msg(SplendorMsg::RedeemReserved(r_num))),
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
            .padding(s.pad(7.0, 9.0))
            .width(Length::Fill)
            .style(player_card_style(is_turn, is_me))
            .into()
    }

    fn view_player_detail_popover<'a>(&self, p: &'a Value, ctx: &TurnCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let pname = p["name"].as_str().unwrap_or("?");
        let is_me = pname == ctx.shell.username;
        let is_turn = !ctx.is_over && pname == ctx.curr;
        let score = p["score"].as_u64().unwrap_or(0);
        let pcards = p["purchased_count"].as_u64().unwrap_or(0);
        let tokens = p["total_tokens"].as_u64().unwrap_or(0);
        let gold = p["gold"].as_u64().unwrap_or(0);
        let rsv = json_slice(&p["reserved"]);
        let (title_name, delegate_model) =
            player_display_name(ctx.shell.room, ctx.shell.username, pname, true);

        let mut title_col = Column::new()
            .spacing(2)
            .push(text(title_name).size(s.font(14.0)).color(name_color(is_turn, is_me)));
        if let Some(dm) = delegate_model {
            title_col = title_col.push(text(format!("AUTO: {dm}")).size(s.font(10.0)).color(CYAN));
        }
        title_col = title_col.push(
            text(format!(
                "{score} pt  ·  {pcards} purchased  ·  {tokens}/10 tokens  ·  {}/3 reserved",
                rsv.len()
            ))
            .size(s.font(10.5))
            .color(TEXT_MUTED),
        );

        let header = row![
            title_col,
            Space::with_width(Length::Fill),
            button(text("Close").size(s.font(10.5)))
                .padding(s.pad(4.0, 9.0))
                .style(secondary_button_style)
                .on_press(game_msg(SplendorMsg::CloseInspectPlayer)),
        ]
        .align_y(Alignment::Center);

        const COLOR_NAMES: [&str; 6] = ["White", "Blue", "Green", "Red", "Black", "Gold"];
        let mut grid_cols = Row::new().spacing(s.sp(7.0)).align_y(Alignment::Start).push(
            column![
                Space::with_height(Length::Fixed(s.px(15.0))),
                container(text("Tokens").size(s.font(10.5)).color(TEXT_MUTED))
                    .height(Length::Fixed(s.px(23.0)))
                    .center_y(Length::Fixed(s.px(23.0))),
                container(text("Cards").size(s.font(10.5)).color(TEXT_MUTED))
                    .height(Length::Fixed(s.px(25.0)))
                    .center_y(Length::Fixed(s.px(25.0))),
                container(text("Power").size(s.font(10.5)).color(GOLD))
                    .height(Length::Fixed(s.px(17.0)))
                    .center_y(Length::Fixed(s.px(17.0))),
            ]
            .spacing(s.sp(5.0))
            .width(Length::Fixed(s.px(48.0))),
        );

        for c in 0..6usize {
            let g = if c < 5 { p["gems"][c].as_u64().unwrap_or(0) } else { gold };
            let b = if c < 5 { p["bonuses"][c].as_u64().unwrap_or(0) } else { 0 };
            let power = g + b;
            let bw = s.px(21.0);
            let bh = s.px(25.0);
            let card_badge: Element<'a, Message> = if c < 5 {
                bonus_badge(c, b.to_string(), bw, bh, s.font(11.0), b == 0)
            } else {
                container(text("-").size(s.font(10.5)).color(TEXT_MUTED))
                    .width(Length::Fixed(bw))
                    .height(Length::Fixed(bh))
                    .center_x(Length::Fixed(bw))
                    .center_y(Length::Fixed(bh))
                    .into()
            };
            let power_col = if power == 0 { TEXT_MUTED } else if c == 5 { GOLD_BRIGHT } else { TEXT_PRIMARY };
            grid_cols = grid_cols.push(
                column![
                    text(COLOR_NAMES[c]).size(s.font(9.5)).color(TEXT_MUTED),
                    gem_chip(c, g.to_string(), s.px(23.0), s.font(11.0), g == 0),
                    card_badge,
                    container(text(power.to_string()).size(s.font(11.0)).color(power_col))
                        .height(Length::Fixed(s.px(17.0)))
                        .center_y(Length::Fixed(s.px(17.0))),
                ]
                .spacing(s.sp(5.0))
                .width(Length::Fill)
                .align_x(Alignment::Center),
            );
        }

        let owned = json_slice(&p["purchased"]);
        let owned_total = if owned.is_empty() { pcards as usize } else { owned.len() };
        let mut owned_sec = Column::new()
            .spacing(s.sp(4.0))
            .push(text(format!("OWNED CARDS ({owned_total})")).size(s.font(10.5)).color(TEXT_MUTED));
        if owned.is_empty() {
            owned_sec = owned_sec.push(
                text(if pcards > 0 { "Purchased cards unavailable from server." } else { "No owned cards yet." })
                    .size(s.font(10.5))
                    .color(TEXT_MUTED),
            );
        } else {
            for chunk in owned.chunks(4) {
                let mut cards_row = Row::new().spacing(s.sp(5.0)).width(Length::Fill);
                for card in chunk {
                    let bonus = (card["bonus"].as_u64().unwrap_or(0) as usize).min(4);
                    let pts = card["points"].as_u64().unwrap_or(0);
                    cards_row = cards_row.push(
                        container(
                            column![
                                card_top_row(pts, bonus, 12.0, 8.5, 1.0, 4.5, s),
                                Space::with_height(Length::Fill),
                                cost_pills(&card["cost"], false, true, 8.5, Some(s.px(14.0)), s),
                            ]
                            .spacing(s.sp(2.0))
                            .height(Length::Fill),
                        )
                        .padding(s.pad(3.5, 5.5))
                        .width(Length::Fill)
                        .height(Length::Fixed(s.px(44.0)))
                        .style(dev_card_style(bonus, false)),
                    );
                }
                for _ in chunk.len()..4 {
                    cards_row = cards_row.push(Space::with_width(Length::Fill));
                }
                owned_sec = owned_sec.push(cards_row);
            }
        }

        let mut rsv_sec = Column::new()
            .spacing(s.sp(5.0))
            .push(text(format!("RESERVED CARDS ({}/3)", rsv.len())).size(s.font(10.5)).color(TEXT_MUTED));
        if rsv.is_empty() {
            rsv_sec = rsv_sec.push(text("No reserved cards.").size(s.font(10.5)).color(TEXT_MUTED));
        } else {
            let rsv_card_h = s.px(if is_me { 84.0 } else { 58.0 });
            let mut rsv_row = Row::new().spacing(s.sp(6.0)).width(Length::Fill);
            for (r_idx, rc) in rsv.iter().take(3).enumerate() {
                let r_num = (r_idx + 1) as u64;
                if rc["hidden"].as_bool().unwrap_or(false) {
                    let t = rc["tier"].as_u64().unwrap_or(1);
                    let mw = s.px(17.0);
                    let mh = s.px(19.0);
                    rsv_row = rsv_row.push(
                        container(
                            column![
                                row![
                                    text(format!("R{r_num}·T{t}")).size(s.font(9.5)).color(TEXT_MUTED),
                                    Space::with_width(Length::Fill),
                                    container(text("?").size(s.font(9.5)).color(GOLD_BRIGHT))
                                        .width(Length::Fixed(mw))
                                        .height(Length::Fixed(mh))
                                        .center_x(Length::Fixed(mw))
                                        .center_y(Length::Fixed(mh))
                                        .style(reserved_mini_card_style(None, false)),
                                ]
                                .align_y(Alignment::Center),
                                Space::with_height(Length::Fill),
                                text("Blind (hidden)").size(s.font(9.5)).color(TEXT_MUTED),
                            ]
                            .spacing(s.sp(3.0))
                            .height(Length::Fill),
                        )
                        .padding(s.pad(5.0, 6.5))
                        .width(Length::Fill)
                        .height(Length::Fixed(rsv_card_h))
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

                    let mut card_col = column![
                        row![
                            text(format!("R{r_num}·T{t}")).size(s.font(9.5)).color(TEXT_MUTED),
                            Space::with_width(s.sp(4.0)),
                            text(format!("{pts}pt"))
                                .size(s.font(11.0))
                                .color(if pts > 0 { GOLD_BRIGHT } else { TEXT_MUTED }),
                            Space::with_width(Length::Fill),
                            bonus_badge(b, GEM_CODES[b].to_string(), s.px(16.0), s.px(18.0), s.font(9.0), false),
                        ]
                        .align_y(Alignment::Center),
                        cost_pills(&rc["cost"], false, true, 9.0, Some(s.px(15.5)), s),
                    ]
                    .spacing(s.sp(4.0))
                    .height(Length::Fill);

                    if is_me {
                        card_col = card_col.push(Space::with_height(Length::Fill)).push(
                            button(
                                text("Redeem")
                                    .size(s.font(9.5))
                                    .align_x(Horizontal::Center)
                                    .width(Length::Fill),
                            )
                            .padding(s.pad(3.0, 6.0))
                            .width(Length::Fill)
                            .style(if can_redeem { emerald_button_style } else { secondary_button_style })
                            .on_press_maybe(
                                can_redeem.then_some(game_msg(SplendorMsg::RedeemReserved(r_num))),
                            ),
                        );
                    }
                    rsv_row = rsv_row.push(
                        container(card_col)
                            .padding(s.pad(5.0, 6.5))
                            .width(Length::Fill)
                            .height(Length::Fixed(rsv_card_h))
                            .style(dev_card_style(b, can_redeem)),
                    );
                }
            }
            for _ in rsv.len().min(3)..3 {
                rsv_row = rsv_row.push(Space::with_width(Length::Fill));
            }
            rsv_sec = rsv_sec.push(rsv_row);
        }

        let scroll_body = scrollable(
            column![grid_cols, horizontal_rule(1), owned_sec, horizontal_rule(1), rsv_sec]
                .spacing(s.sp(9.0))
                .padding(Padding { top: 0.0, right: 6.0, bottom: 0.0, left: 0.0 }),
        )
        .height(Length::Shrink);

        container(
            column![
                header,
                horizontal_rule(1),
                container(scroll_body).max_height(s.px(560.0).min(700.0)),
                text("Tip: Click outside this box or press Close to dismiss.")
                    .size(s.font(10.0))
                    .color(TEXT_MUTED),
            ]
            .spacing(s.sp(9.0)),
        )
        .padding(s.sp(12.0))
        .width(Length::Fixed(s.px(440.0).min(580.0)))
        .style(popover_card_style)
        .into()
    }
}

// ======================================================================
// Splendor Colors, Widget Styles & Pure Helpers
// ======================================================================

const GEM_CODES: [&str; 6] = ["W", "U", "G", "R", "B", "Y"];

fn gem_color(idx: usize) -> Color {
    match idx {
        0 => Color::from_rgb(0.898, 0.918, 0.949),
        1 => Color::from_rgb(0.220, 0.525, 0.922),
        2 => Color::from_rgb(0.165, 0.686, 0.435),
        3 => Color::from_rgb(0.859, 0.255, 0.294),
        4 => Color::from_rgb(0.275, 0.302, 0.365),
        5 => Color::from_rgb(0.918, 0.722, 0.243),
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

fn gem_token_chip_style(gem_idx: usize, dimmed: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| gem_badge(gem_idx, dimmed, 12.0, false)
}

fn bonus_card_badge_style(gem_idx: usize, dimmed: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| gem_badge(gem_idx, dimmed, 4.5, true)
}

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

fn name_color(is_turn: bool, is_me: bool) -> Color {
    if is_turn { GOLD_BRIGHT } else if is_me { CYAN } else { TEXT_PRIMARY }
}

fn player_display_name<'a>(
    room: Option<&'a Value>,
    viewer: &str,
    pname: &str,
    dot_sep: bool,
) -> (String, Option<&'a str>) {
    let seat = room
        .map(|r| json_slice(&r["players"]))
        .unwrap_or(&[])
        .iter()
        .find(|s| s["name"].as_str() == Some(pname));
    let is_bot = seat.and_then(|s| s["is_bot"].as_bool()).unwrap_or(false);
    let del = (!is_bot)
        .then(|| seat.and_then(|s| s["delegate_model"].as_str()))
        .flatten();
    let is_me = pname == viewer;
    let label = if dot_sep {
        match (is_me, is_bot) {
            (true, _) => format!("{pname} (YOU)"),
            (false, true) => format!("{pname} · BOT"),
            (false, false) => pname.to_string(),
        }
    } else {
        match (is_me, is_bot) {
            (true, _) => format!("{pname} (YOU)"),
            (false, true) => format!("{pname} [BOT]"),
            (false, false) => pname.to_string(),
        }
    };
    (label, del)
}

fn gem_chip<'a>(c: usize, label: String, size: f32, text_size: f32, dimmed: bool) -> Element<'a, Message> {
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
    text_size: f32,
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

fn card_top_row<'a>(
    pts: u64,
    bonus: usize,
    pts_base: f32,
    badge_base: f32,
    pad_v: f32,
    pad_h: f32,
    s: UiScale,
) -> Row<'a, Message> {
    let badge = container(text(GEM_CODES[bonus]).size(s.font(badge_base)).color(gem_text_color(bonus)))
        .padding(s.pad(pad_v, pad_h))
        .style(gem_dot_style(bonus));
    row![
        text(pts.to_string()).size(s.font(pts_base)).color(if pts > 0 { GOLD_BRIGHT } else { TEXT_MUTED }),
        Space::with_width(Length::Fill),
        badge,
    ]
    .align_y(Alignment::Center)
}

fn cost_pills<'a>(
    cost: &Value,
    show_code: bool,
    show_free: bool,
    text_base: f32,
    circle_size: Option<f32>,
    s: UiScale,
) -> Row<'a, Message> {
    let mut row_w = Row::new().spacing(s.sp(3.5)).align_y(Alignment::Center);
    let mut any = false;
    for (c, v) in json_slice(cost).iter().take(5).enumerate() {
        let amt = v.as_u64().unwrap_or(0);
        if amt == 0 {
            continue;
        }
        any = true;
        let lbl = if show_code { format!("{amt}{}", GEM_CODES[c]) } else { amt.to_string() };
        let item: Element<'a, Message> = match circle_size {
            Some(sz) => gem_chip(c, lbl, sz, s.font(text_base), false),
            None => container(text(lbl).size(s.font(text_base)).color(gem_text_color(c)))
                .padding(s.pad(2.0, 5.5))
                .style(gem_dot_style(c))
                .into(),
        };
        row_w = row_w.push(item);
    }
    if show_free && !any {
        row_w = row_w.push(text("FREE").size(s.font(text_base)).color(EMERALD));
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
