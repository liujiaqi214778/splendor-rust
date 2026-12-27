//! Dark-velvet & brushed-gold theme palette and widget styles for the `iced` desktop GUI.

use iced::widget::{button, container, text_input};
use iced::{Background, Border, Color, Shadow, Theme, Vector};

// Base surfaces
pub const BG_OBSIDIAN: Color = Color::from_rgb(0.059, 0.078, 0.118); // #0F141E
pub const BG_PANEL: Color = Color::from_rgb(0.094, 0.125, 0.188); // #182030
pub const BG_CARD: Color = Color::from_rgb(0.118, 0.157, 0.231); // #1E283B
pub const BG_INPUT: Color = Color::from_rgb(0.075, 0.102, 0.153); // #131A27
pub const BORDER_SUBTLE: Color = Color::from_rgb(0.180, 0.231, 0.322); // #2E3B52

// Text colors
pub const TEXT_PRIMARY: Color = Color::from_rgb(0.933, 0.945, 0.969); // #EEF1F7
pub const TEXT_MUTED: Color = Color::from_rgb(0.580, 0.643, 0.745); // #94A4BE
pub const TEXT_DARK: Color = Color::from_rgb(0.078, 0.094, 0.125); // #141820

// Accents
pub const GOLD: Color = Color::from_rgb(0.886, 0.706, 0.353); // #E2B45A
pub const GOLD_BRIGHT: Color = Color::from_rgb(0.953, 0.812, 0.478); // #F3CF7A
pub const GOLD_DARK: Color = Color::from_rgb(0.320, 0.250, 0.118);
pub const EMERALD: Color = Color::from_rgb(0.180, 0.733, 0.467); // #2EBB77
pub const EMERALD_BG: Color = Color::from_rgb(0.090, 0.220, 0.175);
pub const DANGER: Color = Color::from_rgb(0.863, 0.314, 0.333); // #DC5055
pub const DANGER_BG: Color = Color::from_rgb(0.240, 0.085, 0.105);
pub const CYAN: Color = Color::from_rgb(0.322, 0.745, 0.914); // #52BEE9
pub const CYAN_BG: Color = Color::from_rgb(0.080, 0.210, 0.290);

pub fn app_theme() -> Theme {
    Theme::custom(
        "BoardGame Dark Velvet".to_string(),
        iced::theme::Palette {
            background: BG_OBSIDIAN,
            text: TEXT_PRIMARY,
            primary: GOLD,
            success: EMERALD,
            danger: DANGER,
        },
    )
}

pub(super) fn shadow(alpha: f32, dy: f32, blur: f32) -> Shadow {
    Shadow {
        color: Color::from_rgba(0.0, 0.0, 0.0, alpha),
        offset: Vector::new(0.0, dy),
        blur_radius: blur,
    }
}

pub(super) fn box_style(
    bg: Color,
    fg: Color,
    border_col: Color,
    border_w: f32,
    radius: f32,
    sh: Shadow,
) -> container::Style {
    container::Style {
        text_color: Some(fg),
        background: Some(Background::Color(bg)),
        border: Border { color: border_col, width: border_w, radius: radius.into() },
        shadow: sh,
    }
}

pub(super) fn solid_btn(bg: Color, fg: Color, border_col: Color, border_w: f32, radius: f32) -> button::Style {
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: fg,
        border: Border { color: border_col, width: border_w, radius: radius.into() },
        shadow: Shadow::default(),
    }
}

pub fn panel_style(_: &Theme) -> container::Style {
    box_style(BG_PANEL, TEXT_PRIMARY, BORDER_SUBTLE, 1.0, 10.0, shadow(0.25, 2.0, 8.0))
}

pub fn header_style(_: &Theme) -> container::Style {
    box_style(Color::from_rgb(0.075, 0.098, 0.149), TEXT_PRIMARY, BORDER_SUBTLE, 1.0, 0.0, Shadow::default())
}

pub fn player_card_style(is_turn: bool, is_me: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| {
        let bg = if is_turn { Color::from_rgb(0.145, 0.165, 0.225) } else { BG_CARD };
        let border = if is_turn { GOLD_BRIGHT } else if is_me { CYAN } else { BORDER_SUBTLE };
        box_style(bg, TEXT_PRIMARY, border, if is_turn { 1.8 } else { 1.0 }, 9.0, Shadow::default())
    }
}

pub fn pill_style(bg: Color, fg: Color, border_col: Color) -> impl Fn(&Theme) -> container::Style {
    move |_| box_style(bg, fg, border_col, 1.0, 14.0, Shadow::default())
}

pub fn status_zone_button_style(selected: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| {
        let (bg, border) = match status {
            button::Status::Hovered => (
                Color::from_rgba(0.16, 0.21, 0.32, 0.85),
                if selected { GOLD_BRIGHT } else { GOLD },
            ),
            button::Status::Pressed => (Color::from_rgba(0.12, 0.16, 0.25, 0.90), GOLD_BRIGHT),
            _ if selected => (Color::from_rgba(0.15, 0.19, 0.29, 0.85), GOLD_BRIGHT),
            _ => (Color::from_rgba(0.05, 0.07, 0.12, 0.55), Color::from_rgba(0.24, 0.31, 0.44, 0.55)),
        };
        solid_btn(bg, TEXT_PRIMARY, border, if selected { 1.4 } else { 1.0 }, 7.0)
    }
}

pub fn popover_card_style(_: &Theme) -> container::Style {
    box_style(Color::from_rgb(0.102, 0.133, 0.204), TEXT_PRIMARY, GOLD, 1.5, 12.0, shadow(0.60, 6.0, 20.0))
}

pub fn backdrop_style(_: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(Color::from_rgba(0.02, 0.03, 0.06, 0.42))),
        ..Default::default()
    }
}

pub fn gold_button_style(_: &Theme, status: button::Status) -> button::Style {
    let (bg, border, fg) = match status {
        button::Status::Hovered => (GOLD_BRIGHT, GOLD_BRIGHT, TEXT_DARK),
        button::Status::Pressed => (Color::from_rgb(0.75, 0.58, 0.26), GOLD, TEXT_DARK),
        button::Status::Disabled => (Color::from_rgb(0.24, 0.23, 0.20), BORDER_SUBTLE, TEXT_MUTED),
        button::Status::Active => (GOLD, GOLD_BRIGHT, TEXT_DARK),
    };
    solid_btn(bg, fg, border, 1.0, 7.0)
}

pub fn secondary_button_style(_: &Theme, status: button::Status) -> button::Style {
    let (bg, border, fg) = match status {
        button::Status::Hovered => (Color::from_rgb(0.18, 0.23, 0.33), GOLD, TEXT_PRIMARY),
        button::Status::Pressed => (Color::from_rgb(0.12, 0.16, 0.24), GOLD, TEXT_PRIMARY),
        button::Status::Disabled => (Color::from_rgb(0.10, 0.12, 0.17), BORDER_SUBTLE, TEXT_MUTED),
        button::Status::Active => (BG_CARD, BORDER_SUBTLE, TEXT_PRIMARY),
    };
    solid_btn(bg, fg, border, 1.0, 7.0)
}

pub fn emerald_button_style(_: &Theme, status: button::Status) -> button::Style {
    let (bg, fg) = match status {
        button::Status::Hovered => (Color::from_rgb(0.22, 0.80, 0.52), TEXT_DARK),
        button::Status::Pressed => (Color::from_rgb(0.14, 0.60, 0.38), TEXT_DARK),
        button::Status::Disabled => (Color::from_rgb(0.13, 0.20, 0.18), TEXT_MUTED),
        button::Status::Active => (EMERALD, TEXT_DARK),
    };
    solid_btn(bg, fg, EMERALD, 1.0, 6.0)
}

pub fn danger_button_style(_: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgb(0.92, 0.38, 0.40),
        button::Status::Pressed => Color::from_rgb(0.70, 0.24, 0.26),
        button::Status::Disabled => Color::from_rgb(0.22, 0.14, 0.15),
        button::Status::Active => Color::from_rgb(0.55, 0.18, 0.20),
    };
    solid_btn(bg, TEXT_PRIMARY, DANGER, 1.0, 7.0)
}

pub fn dark_input_style(_: &Theme, status: text_input::Status) -> text_input::Style {
    let border = match status {
        text_input::Status::Focused => GOLD,
        text_input::Status::Hovered => Color::from_rgb(0.32, 0.40, 0.54),
        _ => BORDER_SUBTLE,
    };
    text_input::Style {
        background: Background::Color(BG_INPUT),
        border: Border { color: border, width: 1.0, radius: 7.0.into() },
        icon: TEXT_MUTED,
        placeholder: TEXT_MUTED,
        value: TEXT_PRIMARY,
        selection: GOLD_DARK,
    }
}
