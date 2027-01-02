//! Game-agnostic reusable GUI widgets, unified feed store, and formatting helpers.

use iced::widget::{
    Column, Row, Space, button, column, container, horizontal_rule, mouse_area, opaque, row,
    scrollable, text, text_input,
};
use iced::{Alignment, Color, Element, Length, Padding, Shadow};
use serde_json::Value;

use super::Message;
use super::theme::{
    CYAN, DANGER, DANGER_BG, EMERALD, EMERALD_BG, FONT_SCALE_PRESETS, GOLD, GOLD_BRIGHT, GOLD_DARK,
    MAX_FONT_SCALE, MIN_FONT_SCALE, TEXT_MUTED, TEXT_PRIMARY, UiScale, backdrop_style,
    corner_preview_button_style, danger_button_style, dark_input_style, emerald_button_style,
    gold_button_style, panel_style, pill_style, popover_card_style, secondary_button_style,
};

// ======================================================================
// Unified Feed Store (single source of truth for System / Action / Chat)
// ======================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FeedKind {
    System,
    Action,
    Chat,
}

#[derive(Debug, Clone)]
pub(super) struct FeedEntry {
    pub kind: FeedKind,
    pub text: String,
}

#[derive(Default)]
pub(super) struct FeedStore {
    entries: Vec<FeedEntry>,
}

impl FeedStore {
    const MAX_ENTRIES: usize = 240;

    pub(super) fn push(&mut self, kind: FeedKind, msg: impl Into<String>) {
        let line = msg.into();
        if line.is_empty() {
            return;
        }
        self.entries.push(FeedEntry { kind, text: line });
        if self.entries.len() > Self::MAX_ENTRIES {
            let excess = self.entries.len() - Self::MAX_ENTRIES;
            self.entries.drain(0..excess);
        }
    }

    pub(super) fn clear_all(&mut self) {
        self.entries.clear();
    }

    pub(super) fn clear_actions(&mut self) {
        self.entries.retain(|e| e.kind != FeedKind::Action);
    }

    pub(super) fn clear_room(&mut self) {
        self.entries.retain(|e| e.kind == FeedKind::System);
    }

    pub(super) fn all(&self) -> &[FeedEntry] {
        &self.entries
    }

    pub(super) fn by_kind(&self, kind: FeedKind) -> Vec<&str> {
        self.entries
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.text.as_str())
            .collect()
    }
}

// ======================================================================
// Reusable UI Components (UiScale-adaptive)
// ======================================================================

pub(super) fn pill<'a>(
    label: impl Into<String>,
    font_base: f32,
    pad: [f32; 2],
    bg: Color,
    fg: Color,
    border: Color,
    scale: UiScale,
) -> Element<'a, Message> {
    container(text(label.into()).size(scale.font(font_base)))
        .padding(scale.pad(pad[0], pad[1]))
        .style(pill_style(bg, fg, border))
        .into()
}

pub(super) fn status_pill<'a>(
    positive: bool,
    pos_label: &str,
    neg_label: &str,
    scale: UiScale,
) -> Element<'a, Message> {
    if positive {
        pill(pos_label, 11.0, [3.0, 9.0], EMERALD_BG, EMERALD, EMERALD, scale)
    } else {
        pill(neg_label, 11.0, [3.0, 9.0], GOLD_DARK, GOLD_BRIGHT, GOLD, scale)
    }
}

pub(super) fn font_scale_controls<'a>(scale: UiScale, show_presets: bool) -> Element<'a, Message> {
    let can_dec = scale.0 > MIN_FONT_SCALE + 0.01;
    let can_inc = scale.0 < MAX_FONT_SCALE - 0.01;

    let mut controls = row![
        button(text("A-").size(scale.font(11.0)))
            .padding(scale.pad(4.0, 8.0))
            .style(secondary_button_style)
            .on_press_maybe(can_dec.then_some(Message::AdjustFontScale(-0.10))),
        text(scale.pct_label()).size(scale.font(11.5)).color(GOLD_BRIGHT),
        button(text("A+").size(scale.font(11.0)))
            .padding(scale.pad(4.0, 8.0))
            .style(secondary_button_style)
            .on_press_maybe(can_inc.then_some(Message::AdjustFontScale(0.10))),
    ]
    .spacing(scale.sp(5.0))
    .align_y(Alignment::Center);

    if show_presets {
        controls = controls.push(Space::with_width(scale.sp(6.0)));
        for preset in FONT_SCALE_PRESETS {
            let active = (scale.0 - preset).abs() < 0.03;
            let lbl = format!("{}%", (preset * 100.0).round() as u32);
            controls = controls.push(
                button(text(lbl).size(scale.font(10.5)))
                    .padding(scale.pad(4.0, 8.0))
                    .style(if active { gold_button_style } else { secondary_button_style })
                    .on_press(Message::SetFontScale(preset)),
            );
        }
    }

    controls.into()
}

pub(super) fn view_page_shell<'a>(
    header: Element<'a, Message>,
    status_error: Option<&'a str>,
    body: Element<'a, Message>,
    pad: f32,
    scale: UiScale,
) -> Element<'a, Message> {
    let mut root = column![header].height(Length::Fill);
    if let Some(err) = status_error {
        root = root.push(
            container(text(err).size(scale.font(12.0)).color(DANGER))
                .padding(scale.pad(5.0, 14.0))
                .width(Length::Fill)
                .style(|_| super::theme::box_style(DANGER_BG, DANGER, DANGER, 1.0, 0.0, Shadow::default())),
        );
    }
    root.push(container(body).padding(scale.sp(pad)).height(Length::Fill)).into()
}

pub(super) fn view_chat_panel<'a>(
    feed: &'a FeedStore,
    chat_input: &'a str,
    scale: UiScale,
) -> Element<'a, Message> {
    let mut log_col = Column::new().spacing(scale.sp(4.0));
    for entry in feed.all().iter().rev().take(80).rev() {
        let color = feed_entry_color(entry);
        log_col = log_col.push(text(&entry.text).size(scale.font(11.5)).color(color));
    }

    let input_row = row![
        text_input("Chat or /w <user> <msg>...", chat_input)
            .on_input(Message::ChatInputChanged)
            .on_submit(Message::SendChat)
            .padding(scale.sp(7.0))
            .size(scale.font(11.5))
            .style(dark_input_style),
        button(text("Send").size(scale.font(11.5)))
            .padding(scale.pad(7.0, 11.0))
            .style(secondary_button_style)
            .on_press(Message::SendChat),
    ]
    .spacing(scale.sp(6.0))
    .align_y(Alignment::Center);

    container(
        column![
            text("EVENT LOG & CHAT").size(scale.font(11.5)).color(TEXT_MUTED),
            horizontal_rule(1),
            scrollable(log_col).height(Length::Fill).anchor_bottom(),
            input_row,
        ]
        .spacing(scale.sp(7.0)),
    )
    .padding(Padding::from(scale.pad(9.0, 11.0)))
    .width(Length::Fill)
    .height(Length::FillPortion(45))
    .style(panel_style)
    .into()
}

pub(super) struct CornerFeedSpec<'a> {
    pub title: &'static str,
    pub accent: Color,
    pub empty_msg: &'static str,
    pub lines: Vec<&'a str>,
    pub color_by_prefix: bool,
}

pub(super) fn view_corner_feed_preview<'a>(
    spec: CornerFeedSpec<'a>,
    is_open: bool,
    on_toggle: Message,
    scale: UiScale,
) -> Element<'a, Message> {
    let total = spec.lines.len();
    let max_chars = ((28.0 / scale.0).round() as usize).clamp(18, 36);
    let mut body = Column::new().spacing(scale.sp(3.0));
    if spec.lines.is_empty() {
        body = body.push(text(spec.empty_msg).size(scale.font(10.5)).color(TEXT_MUTED));
    } else {
        for line in spec.lines.iter().rev().take(3).rev() {
            let col = if spec.color_by_prefix { log_line_color(line) } else { TEXT_PRIMARY };
            body = body.push(text(truncate_line(line, max_chars)).size(scale.font(10.5)).color(col));
        }
    }

    let header = row![
        text(spec.title).size(scale.font(10.5)).color(TEXT_MUTED),
        Space::with_width(Length::Fill),
        text(format!("{total} · {}", if is_open { "Close" } else { "Expand" }))
            .size(scale.font(10.0))
            .color(spec.accent),
    ]
    .align_y(Alignment::Center);

    button(
        column![header, horizontal_rule(1), body]
            .spacing(scale.sp(4.0))
            .width(Length::Fill)
            .height(Length::Fill),
    )
    .padding(scale.pad(7.0, 9.0))
    .width(Length::FillPortion(18))
    .height(Length::Fill)
    .style(corner_preview_button_style(is_open))
    .on_press(on_toggle)
    .into()
}

pub(super) fn view_corner_feed_drawer<'a>(
    spec: CornerFeedSpec<'a>,
    chat_input: Option<&'a str>,
    size_base: [f32; 2],
    on_close: Message,
    scale: UiScale,
) -> Element<'a, Message> {
    let mut list_col = Column::new().spacing(scale.sp(5.0));
    if spec.lines.is_empty() {
        list_col = list_col.push(text(spec.empty_msg).size(scale.font(11.5)).color(TEXT_MUTED));
    } else {
        for line in &spec.lines {
            let col = if spec.color_by_prefix { log_line_color(line) } else { TEXT_PRIMARY };
            list_col = list_col.push(text(*line).size(scale.font(11.5)).color(col));
        }
    }

    let header = row![
        text(format!("{} ({})", spec.title, spec.lines.len()))
            .size(scale.font(12.5))
            .color(spec.accent),
        Space::with_width(Length::Fill),
        button(text("Close").size(scale.font(11.0)))
            .padding(scale.pad(4.0, 10.0))
            .style(secondary_button_style)
            .on_press(on_close),
    ]
    .align_y(Alignment::Center);

    let mut content = column![
        header,
        horizontal_rule(1),
        scrollable(list_col).height(Length::Fill).anchor_bottom(),
    ]
    .spacing(scale.sp(8.0));

    if let Some(input_val) = chat_input {
        content = content.push(
            row![
                text_input("Chat or /w <user> <msg>...", input_val)
                    .on_input(Message::ChatInputChanged)
                    .on_submit(Message::SendChat)
                    .padding(scale.sp(7.0))
                    .size(scale.font(11.5))
                    .style(dark_input_style),
                button(text("Send").size(scale.font(11.5)))
                    .padding(scale.pad(7.0, 12.0))
                    .style(gold_button_style)
                    .on_press(Message::SendChat),
            ]
            .spacing(scale.sp(6.0))
            .align_y(Alignment::Center),
        );
    }

    container(content)
        .padding(scale.sp(12.0))
        .width(Length::Fixed(scale.px(size_base[0]).min(540.0)))
        .height(Length::Fixed(scale.px(size_base[1]).min(480.0)))
        .style(popover_card_style)
        .into()
}

pub(super) fn view_overlay_backdrop<'a>(
    card: Element<'a, Message>,
    align_x: Alignment,
    align_y: Alignment,
    pad: Padding,
    on_dismiss: Message,
) -> Element<'a, Message> {
    mouse_area(
        container(opaque(card))
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(align_x)
            .align_y(align_y)
            .padding(pad)
            .style(backdrop_style),
    )
    .on_press(on_dismiss)
    .into()
}

pub(super) fn view_auto_play_strip<'a>(
    delegated_model: Option<&'a str>,
    bot_count: usize,
    scale: UiScale,
) -> Element<'a, Message> {
    let mut auto_row = Row::new().spacing(scale.sp(8.0)).align_y(Alignment::Center);
    if let Some(model) = delegated_model {
        auto_row = auto_row
            .push(
                text(format!("Auto-Play active: delegated to '{model}' — watching live moves..."))
                    .size(scale.font(11.5))
                    .color(CYAN),
            )
            .push(Space::with_width(Length::Fill))
            .push(
                button(text("Switch Bot").size(scale.font(11.0)))
                    .padding(scale.pad(5.0, 11.0))
                    .style(secondary_button_style)
                    .on_press(Message::OpenAutoPlayModal),
            )
            .push(
                button(text("Stop Auto-Play").size(scale.font(11.0)))
                    .padding(scale.pad(5.0, 12.0))
                    .style(danger_button_style)
                    .on_press(Message::StopDelegate),
            );
    } else {
        let pick_label = if bot_count > 0 {
            format!("Auto-Play ({bot_count} bots) ▾")
        } else {
            "Auto-Play (Choose Bot) ▾".to_string()
        };
        auto_row = auto_row
            .push(text("Auto-Play (Delegate):").size(scale.font(11.5)).color(TEXT_MUTED))
            .push(
                button(text(pick_label).size(scale.font(11.0)))
                    .padding(scale.pad(4.0, 11.0))
                    .style(secondary_button_style)
                    .on_press(Message::OpenAutoPlayModal),
            )
            .push(Space::with_width(Length::Fill));
    }
    container(auto_row)
        .padding(scale.pad(6.0, 12.0))
        .width(Length::Fill)
        .style(panel_style)
        .into()
}

pub(super) fn view_auto_play_section<'a>(
    delegated_model: Option<&'a str>,
    available_bots: &'a [Value],
    scale: UiScale,
) -> Element<'a, Message> {
    if let Some(model) = delegated_model {
        return column![
            text("Auto-Play Delegation").size(scale.font(11.0)).color(TEXT_MUTED),
            text(format!("Active bot: {model}")).size(scale.font(12.0)).color(CYAN),
            button(text("Stop Auto-Play").size(scale.font(11.5)))
                .padding(scale.pad(6.0, 12.0))
                .style(danger_button_style)
                .on_press(Message::StopDelegate),
        ]
        .spacing(scale.sp(6.0))
        .into();
    }

    let mut bots_list = Column::new().spacing(scale.sp(5.0));
    if available_bots.is_empty() {
        bots_list = bots_list.push(
            text("No bots loaded. Click Refresh Bots.").size(scale.font(11.0)).color(TEXT_MUTED),
        );
    } else {
        for b in available_bots {
            let bid = b["id"].as_u64().unwrap_or(0);
            let bname = b["name"].as_str().unwrap_or("bot");
            bots_list = bots_list.push(
                row![
                    text(format!("#{bid} {bname}")).size(scale.font(11.5)).color(TEXT_PRIMARY),
                    Space::with_width(Length::Fill),
                    button(text("Delegate").size(scale.font(11.0)))
                        .padding(scale.pad(4.0, 10.0))
                        .style(emerald_button_style)
                        .on_press(Message::DelegateTo(bid.to_string())),
                ]
                .align_y(Alignment::Center),
            );
        }
    }

    column![
        row![
            text("Auto-Play Delegation").size(scale.font(11.0)).color(TEXT_MUTED),
            Space::with_width(Length::Fill),
            button(text("Refresh Bots").size(scale.font(10.5)))
                .padding(scale.pad(3.0, 8.0))
                .style(secondary_button_style)
                .on_press(Message::FetchBots),
        ]
        .align_y(Alignment::Center),
        scrollable(bots_list).height(Length::Fixed(scale.px(110.0).min(170.0))),
    ]
    .spacing(scale.sp(6.0))
    .into()
}

// ======================================================================
// Pure Data & Formatting Helpers
// ======================================================================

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

pub(super) fn format_chips(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub(super) fn truncate_line(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

pub(super) fn log_line_color(line: &str) -> Color {
    if line.starts_with("[Rejected]") || line.starts_with("[Disconnected]") {
        DANGER
    } else if line.starts_with("===") {
        GOLD_BRIGHT
    } else if line.starts_with("[Timer]") {
        GOLD
    } else if line.starts_with('*') {
        TEXT_PRIMARY
    } else {
        TEXT_MUTED
    }
}

fn feed_entry_color(entry: &FeedEntry) -> Color {
    match entry.kind {
        FeedKind::Chat => CYAN,
        FeedKind::Action | FeedKind::System => log_line_color(&entry.text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::theme::{DEFAULT_FONT_SCALE, MAX_FONT_SCALE, MIN_FONT_SCALE};

    #[test]
    fn feed_store_separates_kinds_without_duplication() {
        let mut store = FeedStore::default();
        store.push(FeedKind::System, "Connected");
        store.push(FeedKind::Action, "* Alice raises 40");
        store.push(FeedKind::Chat, "[room] Bob: glhf");

        assert_eq!(store.all().len(), 3);
        assert_eq!(store.by_kind(FeedKind::Action), vec!["* Alice raises 40"]);
        assert_eq!(store.by_kind(FeedKind::Chat), vec!["[room] Bob: glhf"]);

        store.clear_actions();
        assert_eq!(store.all().len(), 2);
        assert!(store.by_kind(FeedKind::Action).is_empty());
        assert_eq!(store.by_kind(FeedKind::Chat), vec!["[room] Bob: glhf"]);
    }

    #[test]
    fn ui_scale_defaults_to_130_percent_and_clamps() {
        let def = UiScale::default();
        assert!((def.0 - DEFAULT_FONT_SCALE).abs() < 1e-6);
        assert_eq!(def.pct_label(), "130%");
        assert!(def.font(12.0) > UiScale(1.0).font(12.0));
        assert!((UiScale::clamped(0.1).0 - MIN_FONT_SCALE).abs() < 1e-6);
        assert!((UiScale::clamped(5.0).0 - MAX_FONT_SCALE).abs() < 1e-6);
    }
}
