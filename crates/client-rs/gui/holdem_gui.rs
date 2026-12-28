//! Texas Hold'em single-screen `GameGui` plugin (2–10 seats, pure English, `UiScale`-adaptive).
//!
//! Layout:
//! 1. Fixed top info bar (Hand/Blinds + Rules/Settings/Leave)
//! 2. Centered oval felt table (~72-75% height) with symmetric clockwise opponent seats
//! 3. Fixed bottom dock (expandable Action Log, Hero hand/rank, Bet sizing + core actions, expandable Chat)

use iced::alignment::{Horizontal, Vertical};
use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, row, scrollable, slider, stack,
    text, text_input,
};
use iced::{Alignment, Color, Element, Length, Padding, Shadow, Theme};
use serde_json::{Value, json};

use super::Message;
use super::plugin::{
    GameGui, GameGuiFactory, GameUiEffect, GameUiMsg, GameViewCtx, LobbyButtonAccent, game_msg,
};
use super::theme::{
    BG_CARD, BG_INPUT, BG_PANEL, BORDER_SUBTLE, CYAN, CYAN_BG, DANGER, DANGER_BG, EMERALD,
    EMERALD_BG, GOLD, GOLD_BRIGHT, GOLD_DARK, TEXT_DARK, TEXT_MUTED, TEXT_PRIMARY, UiScale,
    accent_slider_style, box_style, danger_button_style, dark_input_style, dock_style,
    emerald_button_style, gold_button_style, header_style, panel_style, popover_card_style,
    secondary_button_style, shadow,
};
use super::widgets::{
    CornerFeedSpec, FeedKind, font_scale_controls, format_chips, format_spectators, json_slice,
    pill, truncate_line, view_auto_play_section, view_corner_feed_drawer,
    view_corner_feed_preview, view_overlay_backdrop,
};

pub(super) struct HoldemGuiFactory;

impl GameGuiFactory for HoldemGuiFactory {
    fn game_id(&self) -> &'static str {
        "TexasHoldem"
    }

    fn display_name(&self) -> &'static str {
        "Hold'em"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["texasholdem", "holdem", "poker"]
    }

    fn lobby_accent(&self) -> LobbyButtonAccent {
        LobbyButtonAccent::Emerald
    }

    fn create(&self) -> Box<dyn GameGui> {
        Box::new(HoldemGui::default())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HoldemOverlay {
    Rules,
    Settings,
    ActionLog,
    Chat,
}

#[derive(Debug, Clone)]
enum HoldemMsg {
    Fold,
    CheckCall,
    SelectRaiseAmount(u64),
    RaiseSliderChanged(u32),
    RaiseInputChanged(String),
    SubmitBetOrRaise,
    ToggleOverlay(HoldemOverlay),
    CloseOverlay,
}

#[derive(Default)]
struct HoldemGui {
    raise_amount: Option<u64>,
    raise_input: String,
    overlay: Option<HoldemOverlay>,
}

struct TableCtx<'a> {
    shell: GameViewCtx<'a>,
    players: &'a [Value],
    me: Option<&'a Value>,
    hero_idx: Option<usize>,
    curr: &'a str,
    street: &'a str,
    pot: u64,
    cur_bet: u64,
    to_call: u64,
    min_raise: u64,
    can_raise: bool,
    min_raise_to: u64,
    max_raise_to: u64,
    bb: u64,
    is_over: bool,
    is_spectator: bool,
    my_turn: bool,
}

impl GameGui for HoldemGui {
    fn reset(&mut self) {
        self.raise_amount = None;
        self.raise_input.clear();
        self.overlay = None;
    }

    fn on_state_update(&mut self, view: &Value) {
        let can_raise = view["can_raise"].as_bool().unwrap_or(false);
        let min_to = view["min_raise_to"].as_u64().unwrap_or(0);
        let max_to = view["max_raise_to"].as_u64().unwrap_or(0);
        if !can_raise || max_to == 0 {
            self.raise_amount = None;
            self.raise_input.clear();
            return;
        }
        let lo = min_to.min(max_to);
        let clamped = self.raise_amount.map(|v| v.clamp(lo, max_to)).unwrap_or(lo);
        self.raise_amount = Some(clamped);
        self.raise_input = clamped.to_string();
    }

    fn update(&mut self, raw_msg: &GameUiMsg, ctx: GameViewCtx<'_>) -> GameUiEffect {
        let Some(msg) = raw_msg.downcast_ref::<HoldemMsg>() else {
            return GameUiEffect::None;
        };
        let min_to = ctx.view["min_raise_to"].as_u64().unwrap_or(0);
        let max_to = ctx.view["max_raise_to"].as_u64().unwrap_or(0);
        let lo = min_to.min(max_to);

        match msg {
            HoldemMsg::Fold => {
                self.clear_bet_input();
                GameUiEffect::Action(json!({ "type": "fold" }))
            }
            HoldemMsg::CheckCall => {
                self.clear_bet_input();
                GameUiEffect::Action(json!({ "type": "check_call" }))
            }
            HoldemMsg::SelectRaiseAmount(amt) => {
                let clamped = if max_to > 0 { (*amt).clamp(lo, max_to) } else { *amt };
                self.raise_amount = Some(clamped);
                self.raise_input = clamped.to_string();
                GameUiEffect::ClearError
            }
            HoldemMsg::RaiseSliderChanged(v) => {
                if max_to > 0 {
                    let clamped = (*v as u64).clamp(lo, max_to);
                    self.raise_amount = Some(clamped);
                    self.raise_input = clamped.to_string();
                    GameUiEffect::ClearError
                } else {
                    GameUiEffect::None
                }
            }
            HoldemMsg::RaiseInputChanged(s) => {
                if let Ok(parsed) = s.trim().parse::<u64>()
                    && max_to > 0
                {
                    self.raise_amount = Some(parsed.clamp(lo, max_to));
                }
                self.raise_input = s.clone();
                GameUiEffect::None
            }
            HoldemMsg::SubmitBetOrRaise => {
                if !ctx.view["can_raise"].as_bool().unwrap_or(false) {
                    return GameUiEffect::None;
                }
                let raw = self.raise_input.trim();
                let amt = if raw.is_empty() {
                    self.raise_amount.unwrap_or(min_to)
                } else {
                    match raw.parse::<u64>() {
                        Ok(v) => v,
                        Err(_) => {
                            return GameUiEffect::Error(
                                "Enter a valid integer bet amount.".to_string(),
                            );
                        }
                    }
                };
                self.clear_bet_input();
                if max_to > 0 && amt >= max_to {
                    GameUiEffect::Action(json!({ "type": "all_in" }))
                } else {
                    GameUiEffect::Action(json!({ "type": "raise_to", "amount": amt }))
                }
            }
            HoldemMsg::ToggleOverlay(target) => {
                self.overlay = if self.overlay == Some(*target) { None } else { Some(*target) };
                GameUiEffect::None
            }
            HoldemMsg::CloseOverlay => {
                self.overlay = None;
                GameUiEffect::None
            }
        }
    }

    fn view<'a>(&'a self, shell: GameViewCtx<'a>) -> Element<'a, Message> {
        let view = shell.view;
        let players = json_slice(&view["players"]);
        let hero_idx = players.iter().position(|p| p["name"].as_str() == Some(shell.username));
        let me = hero_idx.and_then(|i| players.get(i));
        let curr = view["current_player"].as_str().unwrap_or("-");
        let is_over = view["is_over"].as_bool().unwrap_or(false) || shell.game_over_summary.is_some();
        let bb = view["big_blind"].as_u64().unwrap_or(10);

        let ctx = TableCtx {
            shell,
            players,
            me,
            hero_idx,
            curr,
            street: view["street"].as_str().unwrap_or("PREFLOP"),
            pot: view["pot"].as_u64().unwrap_or(0),
            cur_bet: view["current_bet"].as_u64().unwrap_or(0),
            to_call: view["to_call"].as_u64().unwrap_or(0),
            min_raise: view["min_raise"].as_u64().unwrap_or(bb),
            can_raise: view["can_raise"].as_bool().unwrap_or(false),
            min_raise_to: view["min_raise_to"].as_u64().unwrap_or(bb),
            max_raise_to: view["max_raise_to"].as_u64().unwrap_or(bb),
            bb,
            is_over,
            is_spectator: me.is_none(),
            my_turn: !is_over && shell.delegated_model.is_none() && curr == shell.username,
        };

        let s = shell.scale;
        let mut root = column![self.view_top_bar(&ctx)].width(Length::Fill).height(Length::Fill);
        if let Some(err) = shell.status_error {
            root = root.push(
                container(text(err).size(s.font(11.5)).color(DANGER))
                    .padding(s.pad(4.0, 14.0))
                    .width(Length::Fill)
                    .style(|_| box_style(DANGER_BG, DANGER, DANGER, 1.0, 0.0, Shadow::default())),
            );
        }
        root = root.push(self.view_center_area(&ctx)).push(self.view_bottom_bar(&ctx));
        let base_view: Element<'a, Message> = root.into();

        if let Some(kind) = self.overlay {
            return stack![base_view, self.view_overlay(kind, &ctx)].into();
        }
        base_view
    }
}

impl HoldemGui {
    fn clear_bet_input(&mut self) {
        self.raise_amount = None;
        self.raise_input.clear();
    }

    // ======================================================================
    // Region 1: Fixed Top Info Bar
    // ======================================================================

    fn view_top_bar<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let rid = ctx.shell.room.and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let hand_num = ctx.shell.view["hand_num"].as_u64().unwrap_or(1);
        let max_hands = ctx.shell.view["max_hands"].as_u64().unwrap_or(0);
        let sb = ctx.shell.view["small_blind"].as_u64().unwrap_or(5);
        let bb = ctx.bb;

        let hand_text = if max_hands > 0 {
            format!("Hand #{hand_num}/{max_hands}")
        } else {
            format!("Hand #{hand_num}")
        };
        let specs = format_spectators(ctx.shell.room, ctx.shell.username);

        let mut left = row![
            text("TEXAS HOLD'EM").size(s.font(15.5)).color(GOLD_BRIGHT),
            text("·").size(s.font(13.0)).color(BORDER_SUBTLE),
            text(format!("Room #{rid}")).size(s.font(12.0)).color(TEXT_MUTED),
            text("·").size(s.font(13.0)).color(BORDER_SUBTLE),
            text(hand_text).size(s.font(12.5)).color(TEXT_PRIMARY),
            pill(format!("Blinds {sb}/{bb}"), 11.5, [3.0, 10.0], BG_CARD, GOLD_BRIGHT, BORDER_SUBTLE, s),
        ]
        .spacing(s.sp(8.0))
        .align_y(Alignment::Center);

        if ctx.is_spectator {
            left = left.push(pill("SPECTATING", 10.5, [3.0, 9.0], CYAN_BG, CYAN, CYAN, s));
        }
        if !specs.is_empty() {
            left = left.push(pill(
                format!("Watchers: {}", specs.len()),
                10.5,
                [3.0, 9.0],
                BG_CARD,
                CYAN,
                BORDER_SUBTLE,
                s,
            ));
        }

        let mut right = Row::new().spacing(s.sp(7.0)).align_y(Alignment::Center);
        if let Some(model) = ctx.shell.delegated_model {
            right = right
                .push(pill(format!("Auto: {model}"), 10.5, [3.0, 9.0], CYAN_BG, CYAN, CYAN, s))
                .push(
                    button(text("Stop Auto").size(s.font(11.0)))
                        .padding(s.pad(4.0, 9.0))
                        .style(danger_button_style)
                        .on_press(Message::StopDelegate),
                );
        }

        let timer_label = if ctx.shell.turn_timeout_sec > 0 {
            format!("Timer {}s", ctx.shell.turn_timeout_sec)
        } else {
            "Timer ∞".to_string()
        };
        right = right
            .push(pill(timer_label, 11.0, [3.0, 9.0], BG_CARD, TEXT_MUTED, BORDER_SUBTLE, s))
            .push(
                button(text("Rules").size(s.font(11.5)))
                    .padding(s.pad(5.0, 11.0))
                    .style(if self.overlay == Some(HoldemOverlay::Rules) {
                        gold_button_style
                    } else {
                        secondary_button_style
                    })
                    .on_press(game_msg(HoldemMsg::ToggleOverlay(HoldemOverlay::Rules))),
            )
            .push(
                button(text("Settings").size(s.font(11.5)))
                    .padding(s.pad(5.0, 11.0))
                    .style(if self.overlay == Some(HoldemOverlay::Settings) {
                        gold_button_style
                    } else {
                        secondary_button_style
                    })
                    .on_press(game_msg(HoldemMsg::ToggleOverlay(HoldemOverlay::Settings))),
            )
            .push(
                button(text(if ctx.is_spectator { "Leave Watch" } else { "Leave" }).size(s.font(11.5)))
                    .padding(s.pad(5.0, 11.0))
                    .style(danger_button_style)
                    .on_press(Message::LeaveRoom),
            );

        container(
            row![left, Space::with_width(Length::Fill), right]
                .spacing(s.sp(10.0))
                .align_y(Alignment::Center),
        )
        .padding(s.pad(7.0, 14.0))
        .width(Length::Fill)
        .height(Length::Fixed(s.px(42.0)))
        .style(header_style)
        .into()
    }

    // ======================================================================
    // Region 2: Centered Felt Table & Symmetric Clockwise Opponent Ring
    // ======================================================================

    fn view_center_area<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let (bottom_spectator_seat, ring_seats): (Option<&'a Value>, Vec<&'a Value>) =
            if let Some(h_idx) = ctx.hero_idx {
                let ordered = (1..ctx.players.len())
                    .map(|off| &ctx.players[(h_idx + off) % ctx.players.len()])
                    .collect();
                (None, ordered)
            } else if let Some(first) = ctx.players.first() {
                (Some(first), ctx.players.iter().skip(1).collect())
            } else {
                (None, Vec::new())
            };

        let n = ring_seats.len();
        let (left_cnt, top_cnt, _right_cnt) = match n {
            0 => (0, 0, 0),
            1 => (0, 1, 0),
            2 => (1, 0, 1),
            3 => (1, 1, 1),
            4 => (1, 2, 1),
            5 => (1, 3, 1),
            6 => (2, 2, 2),
            7 => (2, 3, 2),
            8 => (2, 4, 2),
            _ => (3, n.saturating_sub(6), 3),
        };

        let left_slice = &ring_seats[..left_cnt];
        let top_slice = &ring_seats[left_cnt..left_cnt + top_cnt];
        let right_slice = &ring_seats[left_cnt + top_cnt..];

        let top_card_w = s.px(if top_cnt >= 4 { 142.0 } else { 158.0 });
        let top_spacing = s.sp(if top_cnt >= 4 { 7.0 } else { 11.0 });
        let side_card_w = s.px(156.0);

        let left_col: Option<Element<'a, Message>> = (!left_slice.is_empty()).then(|| {
            let mut col = Column::new().spacing(s.sp(12.0)).align_x(Alignment::End);
            for p in left_slice.iter().rev() {
                col = col.push(view_ring_seat(p, SeatSide::Left, side_card_w, ctx));
            }
            col.into()
        });

        let top_row: Option<Element<'a, Message>> = (!top_slice.is_empty()).then(|| {
            let mut r = Row::new().spacing(top_spacing).align_y(Alignment::End);
            for p in top_slice {
                r = r.push(view_ring_seat(p, SeatSide::Top, top_card_w, ctx));
            }
            r.into()
        });

        let right_col: Option<Element<'a, Message>> = (!right_slice.is_empty()).then(|| {
            let mut col = Column::new().spacing(s.sp(12.0)).align_x(Alignment::Start);
            for p in right_slice {
                col = col.push(view_ring_seat(p, SeatSide::Right, side_card_w, ctx));
            }
            col.into()
        });

        let bottom_edge: Element<'a, Message> = if let Some(hero) = ctx.me {
            let edge_h = s.px(26.0);
            container(view_seat_table_marker(hero, true, s))
                .height(Length::Fixed(edge_h))
                .center_x(Length::Shrink)
                .center_y(Length::Fixed(edge_h))
                .into()
        } else if let Some(sp) = bottom_spectator_seat {
            view_ring_seat(sp, SeatSide::Bottom, side_card_w, ctx)
        } else {
            Space::with_height(s.px(22.0)).into()
        };

        let mut mid_col = Column::new()
            .spacing(s.sp(9.0))
            .width(Length::Fill)
            .align_x(Alignment::Center);
        if let Some(tr) = top_row {
            mid_col = mid_col.push(tr);
        }
        mid_col = mid_col.push(self.view_felt_table(ctx)).push(bottom_edge);

        let mut arena_row = Row::new()
            .spacing(s.sp(12.0))
            .width(Length::Fill)
            .align_y(Alignment::Center);
        if let Some(lc) = left_col {
            arena_row = arena_row.push(lc);
        }
        arena_row = arena_row.push(mid_col);
        if let Some(rc) = right_col {
            arena_row = arena_row.push(rc);
        }

        container(
            container(arena_row)
                .width(Length::Fill)
                .max_width(s.px(1080.0)),
        )
        .padding(s.pad(8.0, 14.0))
        .width(Length::Fill)
        .height(Length::Fill)
        .center_x(Length::Fill)
        .center_y(Length::Fill)
        .into()
    }

    fn view_felt_table<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let side_pots = json_slice(&ctx.shell.view["side_pots"]);
        let mut pot_row = row![pill(
            format!("POT  {}", format_chips(ctx.pot)),
            15.0,
            [4.5, 15.0],
            Color::from_rgba(0.03, 0.06, 0.05, 0.72),
            GOLD_BRIGHT,
            GOLD,
            s,
        )]
        .spacing(s.sp(8.0))
        .align_y(Alignment::Center);

        if side_pots.len() > 1 {
            let parts: Vec<String> = side_pots
                .iter()
                .enumerate()
                .map(|(i, sp)| {
                    let amt = format_chips(sp["amount"].as_u64().unwrap_or(0));
                    if i == 0 { format!("Main {amt}") } else { format!("Side {i}: {amt}") }
                })
                .collect();
            pot_row = pot_row.push(pill(
                parts.join("  ·  "),
                11.0,
                [4.0, 10.0],
                Color::from_rgba(0.03, 0.07, 0.06, 0.60),
                TEXT_PRIMARY,
                Color::from_rgba(0.89, 0.71, 0.35, 0.45),
                s,
            ));
        } else if ctx.cur_bet > 0 {
            pot_row = pot_row.push(pill(
                format!("Bet {}", format_chips(ctx.cur_bet)),
                11.0,
                [4.0, 10.0],
                Color::from_rgba(0.03, 0.07, 0.06, 0.55),
                TEXT_MUTED,
                Color::from_rgba(0.50, 0.65, 0.58, 0.35),
                s,
            ));
        }

        let board = json_slice(&ctx.shell.view["board"]);
        let slot_labels = ["FLOP", "FLOP", "FLOP", "TURN", "RIVER"];
        let mut board_row = Row::new().spacing(s.sp(9.0)).align_y(Alignment::Center);
        for (i, slot_lbl) in slot_labels.iter().enumerate() {
            board_row = board_row.push(render_card_widget(
                board.get(i),
                s.px(62.0),
                s.px(88.0),
                s.font(20.0),
                Some(slot_lbl),
                s,
            ));
        }

        let street_name = format_street(ctx.street);
        let (prompt_label, p_bg, p_fg, p_border) = if ctx.is_over {
            ("Match Finished".to_string(), EMERALD_BG, EMERALD, EMERALD)
        } else if ctx.my_turn {
            (format!("{street_name}  ·  Your Turn"), GOLD, TEXT_DARK, GOLD_BRIGHT)
        } else if let Some(model) = ctx.shell.delegated_model {
            (format!("{street_name}  ·  Auto-Play ({model})"), CYAN_BG, CYAN, CYAN)
        } else if ctx.is_spectator {
            (format!("{street_name}  ·  Turn: {}", ctx.curr), CYAN_BG, CYAN, CYAN)
        } else {
            (
                format!("{street_name}  ·  Turn: {}", ctx.curr),
                Color::from_rgba(0.03, 0.07, 0.06, 0.62),
                TEXT_PRIMARY,
                Color::from_rgba(0.32, 0.62, 0.45, 0.45),
            )
        };

        let mut center_col = column![
            pot_row,
            board_row,
            pill(prompt_label, 12.0, [4.0, 14.0], p_bg, p_fg, p_border, s),
        ]
        .spacing(s.sp(10.0))
        .align_x(Alignment::Center);

        if let Some(lh) = ctx.shell.view["last_hand"]["summary"].as_str() {
            center_col = center_col.push(
                text(format!("Last: {}", truncate_line(lh, 64)))
                    .size(s.font(10.5))
                    .color(Color::from_rgba(0.76, 0.85, 0.80, 0.80)),
            );
        }

        let felt_h = s.px(246.0);
        let rail_r = (felt_h * 0.48).round();
        let inner_r = (rail_r - 8.0).max(20.0);

        let inner_felt = container(center_col)
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .padding(s.pad(12.0, 24.0))
            .style(move |_| felt_inner_style(inner_r));

        container(inner_felt)
            .padding(7)
            .width(Length::Fill)
            .max_width(s.px(590.0))
            .height(Length::Fixed(felt_h))
            .style(move |_| felt_rail_style(rail_r))
            .into()
    }

    // ======================================================================
    // Region 3: Fixed-Height Adaptive Bottom Dock
    // ======================================================================

    fn view_bottom_bar<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let log_preview = view_corner_feed_preview(
            CornerFeedSpec {
                title: "ACTION LOG",
                accent: GOLD,
                empty_msg: "No table actions yet.",
                lines: ctx.shell.feed.by_kind(FeedKind::Action),
                color_by_prefix: true,
            },
            self.overlay == Some(HoldemOverlay::ActionLog),
            game_msg(HoldemMsg::ToggleOverlay(HoldemOverlay::ActionLog)),
            s,
        );
        let chat_preview = view_corner_feed_preview(
            CornerFeedSpec {
                title: "CHAT",
                accent: CYAN,
                empty_msg: "No chat messages yet.",
                lines: ctx.shell.feed.by_kind(FeedKind::Chat),
                color_by_prefix: false,
            },
            self.overlay == Some(HoldemOverlay::Chat),
            game_msg(HoldemMsg::ToggleOverlay(HoldemOverlay::Chat)),
            s,
        );

        let middle: Element<'a, Message> = if let Some(summary) = ctx.shell.game_over_summary {
            container(
                row![
                    column![
                        text("MATCH FINISHED").size(s.font(11.0)).color(EMERALD),
                        text(truncate_line(summary, 76)).size(s.font(13.5)).color(GOLD_BRIGHT),
                    ]
                    .spacing(s.sp(4.0))
                    .width(Length::Fill),
                    button(text("Return to Room").size(s.font(12.5)))
                        .padding(s.pad(9.0, 18.0))
                        .style(gold_button_style)
                        .on_press(Message::ReturnToRoomAfterGame),
                ]
                .spacing(s.sp(12.0))
                .align_y(Alignment::Center),
            )
            .padding(s.pad(10.0, 14.0))
            .width(Length::FillPortion(64))
            .height(Length::Fill)
            .center_y(Length::Fill)
            .style(panel_style)
            .into()
        } else if ctx.is_spectator {
            container(
                column![
                    pill("SPECTATING LIVE TABLE", 12.0, [5.0, 14.0], CYAN_BG, CYAN, CYAN, s),
                    text("Hole cards are hidden until showdown. Click Action Log or Chat to expand.")
                        .size(s.font(11.5))
                        .color(TEXT_MUTED),
                ]
                .spacing(s.sp(7.0))
                .align_x(Alignment::Center),
            )
            .padding(s.pad(10.0, 14.0))
            .width(Length::FillPortion(64))
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .style(panel_style)
            .into()
        } else {
            row![self.view_hero_seat_zone(ctx), self.view_action_controls(ctx)]
                .spacing(s.sp(9.0))
                .width(Length::FillPortion(64))
                .height(Length::Fill)
                .into()
        };

        container(
            row![log_preview, middle, chat_preview]
                .spacing(s.sp(9.0))
                .height(Length::Fill)
                .align_y(Alignment::Center),
        )
        .padding(s.pad(8.0, 11.0))
        .width(Length::Fill)
        .height(Length::Fixed(s.px(124.0)))
        .style(dock_style)
        .into()
    }

    fn view_hero_seat_zone<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let Some(me) = ctx.me else {
            return Space::with_width(Length::FillPortion(25)).into();
        };

        let my_hole = json_slice(&me["hole"]);
        let my_chips = me["chips"].as_u64().unwrap_or(0);
        let folded = me["folded"].as_bool().unwrap_or(false);
        let all_in = me["all_in"].as_bool().unwrap_or(false);
        let elim = me["eliminated"].as_bool().unwrap_or(false);
        let hand_rank = me["hand_rank"].as_str();

        let cards_row = row![
            render_card_widget(my_hole.first(), s.px(52.0), s.px(74.0), s.font(19.0), None, s),
            render_card_widget(my_hole.get(1), s.px(52.0), s.px(74.0), s.font(19.0), None, s),
        ]
        .spacing(s.sp(6.0))
        .align_y(Alignment::Center);

        let mut name_row = row![
            text(truncate_line(ctx.shell.username, 11))
                .size(s.font(13.0))
                .color(if ctx.my_turn { GOLD_BRIGHT } else { CYAN }),
        ]
        .spacing(s.sp(5.0))
        .align_y(Alignment::Center);

        if me["is_button"].as_bool().unwrap_or(false) {
            name_row = name_row.push(dealer_button_badge(s.px(18.0), s.font(10.0)));
        }
        if me["is_sb"].as_bool().unwrap_or(false) {
            name_row = name_row.push(pill("SB", 9.0, [2.0, 5.0], CYAN_BG, CYAN, CYAN, s));
        }
        if me["is_bb"].as_bool().unwrap_or(false) {
            name_row = name_row.push(pill("BB", 9.0, [2.0, 5.0], EMERALD_BG, EMERALD, EMERALD, s));
        }

        let (rank_lbl, r_bg, r_fg, r_border) = if elim {
            ("Eliminated", BG_INPUT, TEXT_MUTED, BORDER_SUBTLE)
        } else if folded {
            ("Folded", BG_INPUT, TEXT_MUTED, BORDER_SUBTLE)
        } else if all_in {
            (hand_rank.unwrap_or("All-in"), GOLD_DARK, GOLD_BRIGHT, GOLD)
        } else if let Some(hr) = hand_rank {
            (hr, EMERALD_BG, EMERALD, EMERALD)
        } else {
            ("No Hand", BG_INPUT, TEXT_MUTED, BORDER_SUBTLE)
        };

        let info_col = column![
            name_row,
            text(format!("Chips: {}", format_chips(my_chips)))
                .size(s.font(14.0))
                .color(GOLD_BRIGHT),
            pill(rank_lbl, 11.5, [3.0, 9.0], r_bg, r_fg, r_border, s),
        ]
        .spacing(s.sp(5.0))
        .width(Length::Fill);

        container(
            row![cards_row, info_col]
                .spacing(s.sp(10.0))
                .align_y(Alignment::Center),
        )
        .padding(s.pad(7.0, 10.0))
        .width(Length::FillPortion(23))
        .height(Length::Fill)
        .center_y(Length::Fill)
        .style(hero_seat_style(ctx.my_turn))
        .into()
    }

    fn view_action_controls<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let can_bet_raise = ctx.my_turn && ctx.can_raise && ctx.max_raise_to > 0;
        let lo = ctx.min_raise_to.min(ctx.max_raise_to);
        let hi = ctx.max_raise_to;
        let selected_amt = self.raise_amount.unwrap_or(lo).clamp(lo, hi.max(lo));

        let eff_pot = (ctx.pot + ctx.to_call).max(ctx.bb);
        let pot_target = |num: u64, den: u64| -> u64 {
            let inc = (eff_pot * num / den).max(ctx.min_raise);
            ctx.cur_bet.saturating_add(inc).clamp(lo, hi.max(lo))
        };
        let third_pot = pot_target(1, 3);
        let half_pot = pot_target(1, 2);
        let two_thirds_pot = pot_target(2, 3);
        let full_pot = pot_target(1, 1);
        let all_in_amt = hi;

        // Generous full-height sizing preset buttons (no cramped tiny buttons)
        let quick_btn = |label: &'static str, target: u64, active: bool, enabled: bool| {
            button(
                text(label)
                    .size(s.font(12.0))
                    .height(Length::Fill)
                    .align_x(Horizontal::Center)
                    .align_y(Vertical::Center),
            )
            .padding(s.pad(4.0, 10.0))
            .height(Length::Fill)
            .style(if active && enabled { gold_button_style } else { secondary_button_style })
            .on_press_maybe(enabled.then_some(game_msg(HoldemMsg::SelectRaiseAmount(target))))
        };

        let slider_widget: Element<'a, Message> = if can_bet_raise && lo < hi {
            let s_lo = lo.min(u32::MAX as u64) as u32;
            let s_hi = hi.min(u32::MAX as u64) as u32;
            let s_val = selected_amt.clamp(lo, hi).min(u32::MAX as u64) as u32;
            slider(s_lo..=s_hi, s_val, |v| game_msg(HoldemMsg::RaiseSliderChanged(v)))
                .width(Length::Fill)
                .step(1u32)
                .style(accent_slider_style)
                .into()
        } else {
            container(
                container(Space::with_height(5))
                    .width(Length::Fill)
                    .height(Length::Fixed(5.0))
                    .style(|_| {
                        box_style(
                            Color::from_rgb(0.16, 0.20, 0.28),
                            TEXT_MUTED,
                            BORDER_SUBTLE,
                            0.0,
                            3.0,
                            Shadow::default(),
                        )
                    }),
            )
            .width(Length::Fill)
            .height(Length::Fill)
            .center_y(Length::Fill)
            .into()
        };

        let placeholder = if hi > 0 { lo.to_string() } else { "0".to_string() };
        let input_box = {
            let base = text_input(&placeholder, &self.raise_input)
                .padding(s.pad(7.0, 8.0))
                .size(s.font(13.0))
                .width(Length::Fixed(s.px(74.0)))
                .style(dark_input_style);
            if can_bet_raise {
                base.on_input(|v| game_msg(HoldemMsg::RaiseInputChanged(v)))
                    .on_submit(game_msg(HoldemMsg::SubmitBetOrRaise))
            } else {
                base
            }
        };

        // Row 1 (46% height): Quick bet buttons (1/3, 1/2, 2/3, Pot, All-in) + Slider + Numeric input
        let row1 = row![
            quick_btn("1/3", third_pot, selected_amt == third_pot && third_pot < hi, can_bet_raise),
            quick_btn("1/2", half_pot, selected_amt == half_pot && half_pot < hi, can_bet_raise),
            quick_btn("2/3", two_thirds_pot, selected_amt == two_thirds_pot && two_thirds_pot < hi, can_bet_raise),
            quick_btn("Pot", full_pot, selected_amt == full_pot && full_pot < hi, can_bet_raise),
            quick_btn("All-in", all_in_amt, selected_amt >= hi && hi > 0, can_bet_raise),
            slider_widget,
            input_box,
        ]
        .spacing(s.sp(6.0))
        .height(Length::FillPortion(46))
        .align_y(Alignment::Center);

        // Row 2 (54% height): Full-height core action buttons — zero wasted vertical gap
        let call_label = if ctx.to_call == 0 {
            "Check".to_string()
        } else {
            format!("Call {}", format_chips(ctx.to_call))
        };

        let raise_label = if !can_bet_raise {
            if ctx.cur_bet == 0 { "Bet".to_string() } else { "Raise".to_string() }
        } else if selected_amt >= hi {
            format!("All-in {}", format_chips(hi))
        } else if ctx.cur_bet == 0 {
            format!("Bet {}", format_chips(selected_amt))
        } else {
            format!("Raise {}", format_chips(selected_amt))
        };

        let core_btn = |lbl: String,
                        style: fn(&Theme, button::Status) -> button::Style,
                        msg_opt: Option<Message>| {
            button(
                text(lbl)
                    .size(s.font(14.0))
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .align_x(Horizontal::Center)
                    .align_y(Vertical::Center),
            )
            .width(Length::FillPortion(1))
            .height(Length::Fill)
            .padding(s.pad(6.0, 10.0))
            .style(style)
            .on_press_maybe(msg_opt)
        };

        let row2 = row![
            core_btn(
                "Fold".to_string(),
                danger_button_style,
                (ctx.my_turn && ctx.to_call > 0).then_some(game_msg(HoldemMsg::Fold)),
            ),
            core_btn(
                call_label,
                emerald_button_style,
                ctx.my_turn.then_some(game_msg(HoldemMsg::CheckCall)),
            ),
            core_btn(
                raise_label,
                gold_button_style,
                can_bet_raise.then_some(game_msg(HoldemMsg::SubmitBetOrRaise)),
            ),
        ]
        .spacing(s.sp(8.0))
        .height(Length::FillPortion(54))
        .align_y(Alignment::Center);

        container(column![row1, row2].spacing(s.sp(8.0)).height(Length::Fill))
            .padding(s.pad(8.0, 10.0))
            .width(Length::FillPortion(41))
            .height(Length::Fill)
            .style(panel_style)
            .into()
    }

    // ======================================================================
    // Overlays: Corner Action Log / Chat Drawers, Rules, Settings (+ Text Size)
    // ======================================================================

    fn view_overlay<'a>(&'a self, kind: HoldemOverlay, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let close = game_msg(HoldemMsg::CloseOverlay);
        let top_offset = s.px(48.0);
        let (card, ax, ay, pad) = match kind {
            HoldemOverlay::ActionLog => (
                view_corner_feed_drawer(
                    CornerFeedSpec {
                        title: "ACTION LOG",
                        accent: GOLD_BRIGHT,
                        empty_msg: "No table actions recorded yet.",
                        lines: ctx.shell.feed.by_kind(FeedKind::Action),
                        color_by_prefix: true,
                    },
                    None,
                    [390.0, 340.0],
                    close.clone(),
                    s,
                ),
                Alignment::Start,
                Alignment::End,
                Padding { top: top_offset, right: 16.0, bottom: 12.0, left: 12.0 },
            ),
            HoldemOverlay::Chat => (
                view_corner_feed_drawer(
                    CornerFeedSpec {
                        title: "TABLE CHAT",
                        accent: CYAN,
                        empty_msg: "No chat messages yet. Use /w <user> <msg> to whisper.",
                        lines: ctx.shell.feed.by_kind(FeedKind::Chat),
                        color_by_prefix: false,
                    },
                    Some(ctx.shell.chat_input),
                    [390.0, 360.0],
                    close.clone(),
                    s,
                ),
                Alignment::End,
                Alignment::End,
                Padding { top: top_offset, right: 12.0, bottom: 12.0, left: 16.0 },
            ),
            HoldemOverlay::Rules => (
                self.view_rules_popover(s),
                Alignment::Center,
                Alignment::Center,
                Padding::from(24),
            ),
            HoldemOverlay::Settings => (
                self.view_settings_popover(ctx),
                Alignment::End,
                Alignment::Start,
                Padding { top: top_offset, right: 14.0, bottom: 16.0, left: 16.0 },
            ),
        };
        view_overlay_backdrop(card, ax, ay, pad, close)
    }

    fn view_rules_popover<'a>(&self, s: UiScale) -> Element<'a, Message> {
        let header = row![
            text("NO-LIMIT TEXAS HOLD'EM RULES").size(s.font(13.5)).color(GOLD_BRIGHT),
            Space::with_width(Length::Fill),
            button(text("Close").size(s.font(11.0)))
                .padding(s.pad(4.0, 10.0))
                .style(secondary_button_style)
                .on_press(game_msg(HoldemMsg::CloseOverlay)),
        ]
        .align_y(Alignment::Center);

        let rankings = [
            ("1. Royal Flush", "A-K-Q-J-10 of the same suit"),
            ("2. Straight Flush", "Five sequential cards of the same suit"),
            ("3. Four of a Kind", "Four cards of identical rank"),
            ("4. Full House", "Three of a Kind plus a Pair"),
            ("5. Flush", "Any five cards of the same suit"),
            ("6. Straight", "Five sequential cards of mixed suits"),
            ("7. Three of a Kind", "Three cards of identical rank"),
            ("8. Two Pair", "Two different pairs plus highest kicker"),
            ("9. One Pair", "Two cards of identical rank"),
            ("10. High Card", "Highest card plays when no hand is made"),
        ];

        let mut rank_col = Column::new().spacing(s.sp(4.0));
        for (name, desc) in rankings {
            rank_col = rank_col.push(
                row![
                    text(name).size(s.font(11.5)).color(GOLD_BRIGHT).width(Length::Fixed(s.px(145.0))),
                    text(desc).size(s.font(11.5)).color(TEXT_MUTED),
                ]
                .spacing(s.sp(8.0)),
            );
        }

        let content = column![
            text("Flow of Play").size(s.font(12.0)).color(CYAN),
            text("Each player is dealt 2 private hole cards. Five community cards are dealt across Pre-flop, Flop (3), Turn (1), and River (1). Make the best 5-card hand using any combination of hole and board cards.")
                .size(s.font(11.5))
                .color(TEXT_PRIMARY),
            text("Blinds & Betting").size(s.font(12.0)).color(CYAN),
            text("The Dealer Button (D) rotates clockwise every hand. Small Blind (SB) and Big Blind (BB) post forced bets. Players may Fold, Check/Call, Bet/Raise, or go All-in (creating Main & Side Pots when stacks differ).")
                .size(s.font(11.5))
                .color(TEXT_PRIMARY),
            horizontal_rule(1),
            text("Hand Rankings (Strongest to Weakest)").size(s.font(12.0)).color(CYAN),
            rank_col,
        ]
        .spacing(s.sp(8.0));

        container(
            column![header, horizontal_rule(1), scrollable(content).height(Length::Fill)]
                .spacing(s.sp(10.0)),
        )
        .padding(s.sp(14.0))
        .width(Length::Fixed(s.px(480.0).min(660.0)))
        .height(Length::Fixed(s.px(440.0).min(600.0)))
        .style(popover_card_style)
        .into()
    }

    fn view_settings_popover<'a>(&'a self, ctx: &TableCtx<'a>) -> Element<'a, Message> {
        let s = ctx.shell.scale;
        let rid = ctx.shell.room.and_then(|r| r["room_id"].as_u64()).unwrap_or(0);
        let sb = ctx.shell.view["small_blind"].as_u64().unwrap_or(5);
        let max_hands = ctx.shell.view["max_hands"].as_u64().unwrap_or(0);
        let specs = format_spectators(ctx.shell.room, ctx.shell.username);
        let lbl_w = s.px(105.0);

        let header = row![
            text("SETTINGS & AUTO-PLAY").size(s.font(12.5)).color(GOLD_BRIGHT),
            Space::with_width(Length::Fill),
            button(text("Close").size(s.font(11.0)))
                .padding(s.pad(4.0, 10.0))
                .style(secondary_button_style)
                .on_press(game_msg(HoldemMsg::CloseOverlay)),
        ]
        .align_y(Alignment::Center);

        let text_size_block = column![
            text("Interface Text Size").size(s.font(11.0)).color(TEXT_MUTED),
            font_scale_controls(s, true),
        ]
        .spacing(s.sp(6.0));

        let info_block = column![
            text("Table Information").size(s.font(11.0)).color(TEXT_MUTED),
            row![
                text("Room:").size(s.font(11.5)).color(TEXT_MUTED).width(Length::Fixed(lbl_w)),
                text(format!("#{rid} ({} players)", ctx.players.len())).size(s.font(11.5)).color(TEXT_PRIMARY),
            ],
            row![
                text("Blinds:").size(s.font(11.5)).color(TEXT_MUTED).width(Length::Fixed(lbl_w)),
                text(format!("{sb} / {}", ctx.bb)).size(s.font(11.5)).color(GOLD_BRIGHT),
            ],
            row![
                text("Match Limit:").size(s.font(11.5)).color(TEXT_MUTED).width(Length::Fixed(lbl_w)),
                text(if max_hands > 0 { format!("{max_hands} hands") } else { "Sit & Go (last standing)".to_string() })
                    .size(s.font(11.5))
                    .color(TEXT_PRIMARY),
            ],
            row![
                text("Turn Timeout:").size(s.font(11.5)).color(TEXT_MUTED).width(Length::Fixed(lbl_w)),
                text(if ctx.shell.turn_timeout_sec > 0 {
                    format!("{}s", ctx.shell.turn_timeout_sec)
                } else {
                    "Unlimited".to_string()
                })
                .size(s.font(11.5))
                .color(TEXT_PRIMARY),
            ],
            row![
                text("Spectators:").size(s.font(11.5)).color(TEXT_MUTED).width(Length::Fixed(lbl_w)),
                text(if specs.is_empty() { "None".to_string() } else { specs.join(", ") })
                    .size(s.font(11.5))
                    .color(CYAN),
            ],
        ]
        .spacing(s.sp(5.0));

        let mut body = column![
            header,
            horizontal_rule(1),
            text_size_block,
            horizontal_rule(1),
            info_block,
        ]
        .spacing(s.sp(9.0));

        if !ctx.is_over && !ctx.is_spectator {
            body = body.push(horizontal_rule(1)).push(view_auto_play_section(
                ctx.shell.delegated_model,
                ctx.shell.available_bots,
                s,
            ));
        }

        container(body)
            .padding(s.sp(14.0))
            .width(Length::Fixed(s.px(380.0).min(520.0)))
            .style(popover_card_style)
            .into()
    }
}

// ==========================================================================
// Hold'em Table Seat, Card & Felt Helpers
// ==========================================================================

#[derive(Clone, Copy)]
enum SeatSide {
    Left,
    Top,
    Right,
    Bottom,
}

fn view_ring_seat<'a>(
    p: &'a Value,
    side: SeatSide,
    card_w: f32,
    ctx: &TableCtx<'a>,
) -> Element<'a, Message> {
    let s = ctx.shell.scale;
    let seat_box = view_opponent_seat_box(p, card_w, ctx);
    let marker = view_seat_table_marker(p, matches!(side, SeatSide::Top | SeatSide::Bottom), s);
    let side_marker_w = s.px(52.0);
    let vert_marker_h = s.px(24.0);

    match side {
        SeatSide::Left => row![
            seat_box,
            container(marker)
                .width(Length::Fixed(side_marker_w))
                .align_x(Alignment::Start)
                .center_y(Length::Shrink),
        ]
        .spacing(s.sp(5.0))
        .align_y(Alignment::Center)
        .into(),
        SeatSide::Right => row![
            container(marker)
                .width(Length::Fixed(side_marker_w))
                .align_x(Alignment::End)
                .center_y(Length::Shrink),
            seat_box,
        ]
        .spacing(s.sp(5.0))
        .align_y(Alignment::Center)
        .into(),
        SeatSide::Top => column![
            seat_box,
            container(marker)
                .height(Length::Fixed(vert_marker_h))
                .center_x(Length::Shrink)
                .center_y(Length::Fixed(vert_marker_h)),
        ]
        .spacing(s.sp(4.0))
        .align_x(Alignment::Center)
        .into(),
        SeatSide::Bottom => column![
            container(marker)
                .height(Length::Fixed(vert_marker_h))
                .center_x(Length::Shrink)
                .center_y(Length::Fixed(vert_marker_h)),
            seat_box,
        ]
        .spacing(s.sp(4.0))
        .align_x(Alignment::Center)
        .into(),
    }
}

fn view_opponent_seat_box<'a>(p: &'a Value, card_w: f32, ctx: &TableCtx<'a>) -> Element<'a, Message> {
    let s = ctx.shell.scale;
    let pname = p["name"].as_str().unwrap_or("?");
    let chips = p["chips"].as_u64().unwrap_or(0);
    let folded = p["folded"].as_bool().unwrap_or(false);
    let all_in = p["all_in"].as_bool().unwrap_or(false);
    let elim = p["eliminated"].as_bool().unwrap_or(false);
    let is_turn = !ctx.is_over && pname == ctx.curr;
    let last_act = p["last_action"].as_str().unwrap_or("");
    let hand_rank = p["hand_rank"].as_str();

    let hole = json_slice(&p["hole"]);
    let hole_row = row![
        render_card_widget(hole.first(), s.px(28.0), s.px(36.0), s.font(10.5), None, s),
        render_card_widget(hole.get(1), s.px(28.0), s.px(36.0), s.font(10.5), None, s),
    ]
    .spacing(s.sp(3.0));

    let name_col = if is_turn {
        GOLD_BRIGHT
    } else if folded || elim {
        TEXT_MUTED
    } else {
        TEXT_PRIMARY
    };

    let (status_txt, st_bg, st_fg, st_border) = if elim {
        ("Out".to_string(), BG_INPUT, TEXT_MUTED, BORDER_SUBTLE)
    } else if folded {
        ("Folded".to_string(), BG_INPUT, TEXT_MUTED, BORDER_SUBTLE)
    } else if is_turn {
        ("Acting...".to_string(), GOLD_DARK, GOLD_BRIGHT, GOLD)
    } else if all_in {
        ("All-in".to_string(), DANGER_BG, GOLD_BRIGHT, GOLD)
    } else if ctx.is_over
        && let Some(hr) = hand_rank
    {
        (hr.to_string(), EMERALD_BG, EMERALD, EMERALD)
    } else if !last_act.is_empty() {
        if last_act.starts_with("Raise") || last_act.starts_with("Bet") {
            (last_act.to_string(), GOLD_DARK, GOLD_BRIGHT, GOLD)
        } else if last_act.starts_with("Call") || last_act == "Check" {
            (last_act.to_string(), EMERALD_BG, EMERALD, EMERALD)
        } else {
            (last_act.to_string(), CYAN_BG, CYAN, BORDER_SUBTLE)
        }
    } else {
        ("Waiting".to_string(), BG_INPUT, TEXT_MUTED, BORDER_SUBTLE)
    };

    let mut footer = Row::new()
        .spacing(s.sp(4.0))
        .align_y(Alignment::Center)
        .push(pill(status_txt, 10.0, [2.0, 7.0], st_bg, st_fg, st_border, s));

    if p["is_sb"].as_bool().unwrap_or(false) && !last_act.starts_with("SB") {
        footer = footer.push(pill("SB", 9.0, [2.0, 5.0], CYAN_BG, CYAN, CYAN, s));
    } else if p["is_bb"].as_bool().unwrap_or(false) && !last_act.starts_with("BB") {
        footer = footer.push(pill("BB", 9.0, [2.0, 5.0], EMERALD_BG, EMERALD, EMERALD, s));
    }

    let top_row = row![
        column![
            text(truncate_line(pname, 10)).size(s.font(11.5)).color(name_col),
            text(format_chips(chips))
                .size(s.font(11.5))
                .color(if folded || elim { TEXT_MUTED } else { GOLD_BRIGHT }),
        ]
        .spacing(s.sp(2.0))
        .width(Length::Fill),
        hole_row,
    ]
    .spacing(s.sp(5.0))
    .align_y(Alignment::Center);

    container(column![top_row, footer].spacing(s.sp(4.0)))
        .padding(s.pad(6.0, 8.0))
        .width(Length::Fixed(card_w))
        .style(opponent_seat_style(is_turn, folded || elim))
        .into()
}

fn view_seat_table_marker<'a>(p: &'a Value, horizontal: bool, s: UiScale) -> Element<'a, Message> {
    let is_btn = p["is_button"].as_bool().unwrap_or(false);
    let bet = p["street_bet"].as_u64().unwrap_or(0);
    if !is_btn && bet == 0 {
        return Space::with_width(0).into();
    }

    let mut items: Vec<Element<'a, Message>> = Vec::new();
    if is_btn {
        items.push(dealer_button_badge(s.px(20.0), s.font(10.5)));
    }
    if bet > 0 {
        items.push(pill(
            format_chips(bet),
            10.5,
            [2.0, 7.0],
            Color::from_rgba(0.18, 0.14, 0.06, 0.92),
            GOLD_BRIGHT,
            GOLD,
            s,
        ));
    }

    if horizontal {
        let mut r = Row::new().spacing(s.sp(4.0)).align_y(Alignment::Center);
        for it in items {
            r = r.push(it);
        }
        r.into()
    } else {
        let mut c = Column::new().spacing(s.sp(3.0)).align_x(Alignment::Center);
        for it in items {
            c = c.push(it);
        }
        c.into()
    }
}

fn dealer_button_badge<'a>(size: f32, font_size: f32) -> Element<'a, Message> {
    container(text("D").size(font_size).color(TEXT_DARK))
        .width(Length::Fixed(size))
        .height(Length::Fixed(size))
        .center_x(Length::Fixed(size))
        .center_y(Length::Fixed(size))
        .style(move |_| {
            box_style(
                GOLD_BRIGHT,
                TEXT_DARK,
                Color::from_rgb(1.0, 0.94, 0.72),
                1.2,
                size / 2.0,
                shadow(0.35, 1.0, 4.0),
            )
        })
        .into()
}

fn render_card_widget<'a>(
    card: Option<&'a Value>,
    w: f32,
    h: f32,
    text_size: f32,
    empty_label: Option<&'static str>,
    s: UiScale,
) -> Element<'a, Message> {
    let Some(c) = card else {
        let lbl = empty_label.unwrap_or("·");
        let sz = if empty_label.is_some() { s.font(9.5) } else { text_size };
        return container(text(lbl).size(sz).color(Color::from_rgba(0.60, 0.72, 0.66, 0.35)))
            .width(Length::Fixed(w))
            .height(Length::Fixed(h))
            .center_x(Length::Fixed(w))
            .center_y(Length::Fixed(h))
            .style(empty_card_style)
            .into();
    };
    if c["hidden"].as_bool().unwrap_or(false) {
        return container(text("♦").size(text_size).color(GOLD))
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
    let fitted_size = if lbl.starts_with("10") { (text_size * 0.86).round().max(9.0) } else { text_size };
    container(text(lbl).size(fitted_size).color(fg))
        .width(Length::Fixed(w))
        .height(Length::Fixed(h))
        .center_x(Length::Fixed(w))
        .center_y(Length::Fixed(h))
        .style(card_face_style)
        .into()
}

fn format_street(street: &str) -> &str {
    match street {
        "PREFLOP" => "Pre-flop",
        "FLOP" => "Flop",
        "TURN" => "Turn",
        "RIVER" => "River",
        other => other,
    }
}

fn felt_rail_style(radius: f32) -> container::Style {
    box_style(
        Color::from_rgb(0.20, 0.14, 0.09),
        TEXT_PRIMARY,
        GOLD,
        1.8,
        radius,
        shadow(0.55, 6.0, 22.0),
    )
}

fn felt_inner_style(radius: f32) -> container::Style {
    box_style(
        Color::from_rgb(0.055, 0.195, 0.135),
        TEXT_PRIMARY,
        Color::from_rgba(0.35, 0.66, 0.48, 0.42),
        1.4,
        radius,
        Shadow::default(),
    )
}

fn opponent_seat_style(is_turn: bool, dimmed: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        let bg = if is_turn {
            Color::from_rgb(0.155, 0.175, 0.235)
        } else if dimmed {
            Color::from_rgba(0.085, 0.110, 0.165, 0.72)
        } else {
            BG_CARD
        };
        let border = if is_turn { GOLD_BRIGHT } else { BORDER_SUBTLE };
        let sh = if is_turn { shadow(0.40, 2.0, 10.0) } else { shadow(0.22, 2.0, 6.0) };
        box_style(bg, TEXT_PRIMARY, border, if is_turn { 1.8 } else { 1.0 }, 10.0, sh)
    }
}

fn hero_seat_style(is_turn: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        let bg = if is_turn { Color::from_rgb(0.13, 0.16, 0.23) } else { BG_PANEL };
        let border = if is_turn { GOLD_BRIGHT } else { CYAN };
        box_style(bg, TEXT_PRIMARY, border, if is_turn { 1.8 } else { 1.1 }, 10.0, shadow(0.25, 2.0, 8.0))
    }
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
        6.0,
        Shadow::default(),
    )
}

fn empty_card_style(_: &Theme) -> container::Style {
    box_style(
        Color::from_rgba(0.03, 0.08, 0.06, 0.42),
        TEXT_MUTED,
        Color::from_rgba(0.55, 0.70, 0.62, 0.28),
        1.0,
        7.0,
        Shadow::default(),
    )
}
