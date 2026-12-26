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
pub const CYAN: Color = Color::from_rgb(0.322, 0.745, 0.914); // #52BEE9

// Splendor gem colors: 0=W, 1=U, 2=G, 3=R, 4=B, 5=Y(Gold)
pub const GEM_CODES: [&str; 6] = ["W", "U", "G", "R", "B", "Y"];

pub fn gem_color(idx: usize) -> Color {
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

pub fn gem_text_color(idx: usize) -> Color {
    match idx {
        0 | 5 => TEXT_DARK,
        _ => Color::WHITE,
    }
}

/// Subtle jewel-tinted card surface background matching bonus gem color.
pub fn card_tint_bg(bonus_idx: usize) -> Color {
    match bonus_idx {
        0 => Color::from_rgb(0.155, 0.176, 0.235), // Silver-tinted slate
        1 => Color::from_rgb(0.102, 0.157, 0.263), // Sapphire tint
        2 => Color::from_rgb(0.090, 0.188, 0.176), // Emerald tint
        3 => Color::from_rgb(0.220, 0.118, 0.161), // Ruby tint
        4 => Color::from_rgb(0.133, 0.145, 0.188), // Onyx tint
        _ => BG_CARD,
    }
}

pub fn app_theme() -> Theme {
    Theme::custom(
        "Splendor Dark Velvet".to_string(),
        iced::theme::Palette {
            background: BG_OBSIDIAN,
            text: TEXT_PRIMARY,
            primary: GOLD,
            success: EMERALD,
            danger: DANGER,
        },
    )
}

pub fn panel_style(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT_PRIMARY),
        background: Some(Background::Color(BG_PANEL)),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: 10.0.into(),
        },
        shadow: Shadow {
            color: Color::from_rgba(0.0, 0.0, 0.0, 0.25),
            offset: Vector::new(0.0, 2.0),
            blur_radius: 8.0,
        },
    }
}

pub fn header_style(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT_PRIMARY),
        background: Some(Background::Color(Color::from_rgb(0.075, 0.098, 0.149))),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: 0.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn noble_card_style(eligible: bool) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        text_color: Some(TEXT_PRIMARY),
        background: Some(Background::Color(if eligible {
            Color::from_rgb(0.35, 0.27, 0.12)
        } else {
            Color::from_rgb(0.22, 0.18, 0.10)
        })),
        border: Border {
            color: if eligible { GOLD_BRIGHT } else { GOLD },
            width: if eligible { 2.0 } else { 1.2 },
            radius: 8.0.into(),
        },
        shadow: Shadow {
            color: Color::from_rgba(0.0, 0.0, 0.0, 0.3),
            offset: Vector::new(0.0, 2.0),
            blur_radius: 6.0,
        },
    }
}

pub fn dev_card_style(bonus_idx: usize, affordable: bool) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        text_color: Some(TEXT_PRIMARY),
        background: Some(Background::Color(card_tint_bg(bonus_idx))),
        border: Border {
            color: if affordable { GOLD_BRIGHT } else { BORDER_SUBTLE },
            width: if affordable { 2.0 } else { 1.0 },
            radius: 9.0.into(),
        },
        shadow: Shadow {
            color: if affordable {
                Color::from_rgba(0.95, 0.81, 0.48, 0.22)
            } else {
                Color::from_rgba(0.0, 0.0, 0.0, 0.25)
            },
            offset: Vector::new(0.0, 2.0),
            blur_radius: if affordable { 10.0 } else { 5.0 },
        },
    }
}

pub fn player_card_style(is_turn: bool, is_me: bool) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        text_color: Some(TEXT_PRIMARY),
        background: Some(Background::Color(if is_turn {
            Color::from_rgb(0.145, 0.165, 0.225)
        } else {
            BG_CARD
        })),
        border: Border {
            color: if is_turn {
                GOLD_BRIGHT
            } else if is_me {
                CYAN
            } else {
                BORDER_SUBTLE
            },
            width: if is_turn { 1.8 } else { 1.0 },
            radius: 9.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn pill_style(bg: Color, fg: Color, border_col: Color) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        text_color: Some(fg),
        background: Some(Background::Color(bg)),
        border: Border {
            color: border_col,
            width: 1.0,
            radius: 14.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn gem_dot_style(gem_idx: usize) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        text_color: Some(gem_text_color(gem_idx)),
        background: Some(Background::Color(gem_color(gem_idx))),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.25),
            width: 1.0,
            radius: 10.0.into(),
        },
        shadow: Shadow::default(),
    }
}

/// Circular token chip for player gem/gold counts (radius matches 22-24px circle).
pub fn gem_token_chip_style(
    gem_idx: usize,
    dimmed: bool,
) -> impl Fn(&Theme) -> container::Style {
    move |_theme| {
        let base = gem_color(gem_idx);
        let bg = if dimmed {
            Color::from_rgba(base.r, base.g, base.b, 0.16)
        } else {
            base
        };
        let border_col = if dimmed {
            Color::from_rgba(base.r, base.g, base.b, 0.30)
        } else if gem_idx == 5 {
            GOLD_BRIGHT
        } else if gem_idx == 4 {
            Color::from_rgba(0.75, 0.80, 0.90, 0.55)
        } else {
            Color::from_rgba(1.0, 1.0, 1.0, 0.38)
        };
        container::Style {
            text_color: Some(if dimmed {
                TEXT_MUTED
            } else {
                gem_text_color(gem_idx)
            }),
            background: Some(Background::Color(bg)),
            border: Border {
                color: border_col,
                width: if gem_idx == 5 && !dimmed { 1.8 } else { 1.2 },
                radius: 12.0.into(),
            },
            shadow: Shadow::default(),
        }
    }
}

/// Rounded-square mini card badge for permanent bonus cards.
pub fn bonus_card_badge_style(
    gem_idx: usize,
    dimmed: bool,
) -> impl Fn(&Theme) -> container::Style {
    move |_theme| {
        let base = gem_color(gem_idx);
        let bg = if dimmed {
            Color::from_rgba(base.r, base.g, base.b, 0.14)
        } else {
            base
        };
        let border_col = if dimmed {
            Color::from_rgba(base.r, base.g, base.b, 0.28)
        } else if gem_idx == 4 {
            Color::from_rgba(0.76, 0.82, 0.92, 0.62)
        } else {
            Color::from_rgba(1.0, 1.0, 1.0, 0.42)
        };
        container::Style {
            text_color: Some(if dimmed {
                TEXT_MUTED
            } else {
                gem_text_color(gem_idx)
            }),
            background: Some(Background::Color(bg)),
            border: Border {
                color: border_col,
                width: 1.2,
                radius: 4.5.into(),
            },
            shadow: if dimmed {
                Shadow::default()
            } else {
                Shadow {
                    color: Color::from_rgba(0.0, 0.0, 0.0, 0.35),
                    offset: Vector::new(0.0, 1.0),
                    blur_radius: 3.0,
                }
            },
        }
    }
}

/// Miniature golden-bordered card slot representing a reserved (held) card.
pub fn reserved_mini_card_style(
    bonus_idx: Option<usize>,
    can_redeem: bool,
) -> impl Fn(&Theme) -> container::Style {
    move |_theme| {
        let bg = match bonus_idx {
            Some(b) => card_tint_bg(b),
            None => Color::from_rgb(0.09, 0.11, 0.17),
        };
        let border_col = if can_redeem {
            EMERALD
        } else if bonus_idx.is_some() {
            GOLD_BRIGHT
        } else {
            GOLD
        };
        container::Style {
            text_color: Some(TEXT_PRIMARY),
            background: Some(Background::Color(bg)),
            border: Border {
                color: border_col,
                width: if can_redeem { 1.8 } else { 1.3 },
                radius: 4.5.into(),
            },
            shadow: Shadow {
                color: Color::from_rgba(0.0, 0.0, 0.0, 0.30),
                offset: Vector::new(0.0, 1.0),
                blur_radius: 3.0,
            },
        }
    }
}

/// Clickable token/card status zone inside a player card (opens detail popover).
pub fn status_zone_button_style(
    selected: bool,
) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme, status| {
        let (bg, border_c) = match status {
            button::Status::Hovered => (
                Color::from_rgba(0.16, 0.21, 0.32, 0.85),
                if selected { GOLD_BRIGHT } else { GOLD },
            ),
            button::Status::Pressed => (Color::from_rgba(0.12, 0.16, 0.25, 0.90), GOLD_BRIGHT),
            _ => (
                if selected {
                    Color::from_rgba(0.15, 0.19, 0.29, 0.85)
                } else {
                    Color::from_rgba(0.05, 0.07, 0.12, 0.55)
                },
                if selected {
                    GOLD_BRIGHT
                } else {
                    Color::from_rgba(0.24, 0.31, 0.44, 0.55)
                },
            ),
        };
        button::Style {
            background: Some(Background::Color(bg)),
            text_color: TEXT_PRIMARY,
            border: Border {
                color: border_c,
                width: if selected { 1.4 } else { 1.0 },
                radius: 7.0.into(),
            },
            shadow: Shadow::default(),
        }
    }
}

/// Elevated floating detail popover box for inspecting a player's full status.
pub fn popover_card_style(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT_PRIMARY),
        background: Some(Background::Color(Color::from_rgb(0.102, 0.133, 0.204))),
        border: Border {
            color: GOLD,
            width: 1.5,
            radius: 12.0.into(),
        },
        shadow: Shadow {
            color: Color::from_rgba(0.0, 0.0, 0.0, 0.60),
            offset: Vector::new(0.0, 6.0),
            blur_radius: 20.0,
        },
    }
}

/// Semi-transparent backdrop scrim behind popovers.
pub fn backdrop_style(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: None,
        background: Some(Background::Color(Color::from_rgba(0.02, 0.03, 0.06, 0.42))),
        border: Border::default(),
        shadow: Shadow::default(),
    }
}

pub fn gold_button_style(_theme: &Theme, status: button::Status) -> button::Style {
    let (bg, border_c) = match status {
        button::Status::Hovered => (GOLD_BRIGHT, GOLD_BRIGHT),
        button::Status::Pressed => (Color::from_rgb(0.75, 0.58, 0.26), GOLD),
        button::Status::Disabled => (Color::from_rgb(0.24, 0.23, 0.20), BORDER_SUBTLE),
        button::Status::Active => (GOLD, GOLD_BRIGHT),
    };
    let text_color = if matches!(status, button::Status::Disabled) {
        TEXT_MUTED
    } else {
        TEXT_DARK
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color,
        border: Border {
            color: border_c,
            width: 1.0,
            radius: 7.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn secondary_button_style(_theme: &Theme, status: button::Status) -> button::Style {
    let (bg, border_c) = match status {
        button::Status::Hovered => (Color::from_rgb(0.18, 0.23, 0.33), GOLD),
        button::Status::Pressed => (Color::from_rgb(0.12, 0.16, 0.24), GOLD),
        button::Status::Disabled => (Color::from_rgb(0.10, 0.12, 0.17), BORDER_SUBTLE),
        button::Status::Active => (BG_CARD, BORDER_SUBTLE),
    };
    let text_color = if matches!(status, button::Status::Disabled) {
        TEXT_MUTED
    } else {
        TEXT_PRIMARY
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color,
        border: Border {
            color: border_c,
            width: 1.0,
            radius: 7.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn emerald_button_style(_theme: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgb(0.22, 0.80, 0.52),
        button::Status::Pressed => Color::from_rgb(0.14, 0.60, 0.38),
        button::Status::Disabled => Color::from_rgb(0.13, 0.20, 0.18),
        button::Status::Active => EMERALD,
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: if matches!(status, button::Status::Disabled) {
            TEXT_MUTED
        } else {
            TEXT_DARK
        },
        border: Border {
            color: EMERALD,
            width: 1.0,
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn danger_button_style(_theme: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgb(0.92, 0.38, 0.40),
        button::Status::Pressed => Color::from_rgb(0.70, 0.24, 0.26),
        button::Status::Disabled => Color::from_rgb(0.22, 0.14, 0.15),
        button::Status::Active => Color::from_rgb(0.55, 0.18, 0.20),
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: TEXT_PRIMARY,
        border: Border {
            color: DANGER,
            width: 1.0,
            radius: 7.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn gem_bank_button_style(
    gem_idx: usize,
    selected_count: usize,
) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme, status| {
        let base = gem_color(gem_idx);
        let bg = match status {
            button::Status::Disabled => Color::from_rgba(base.r, base.g, base.b, 0.28),
            button::Status::Hovered => Color::from_rgba(
                (base.r + 0.08).min(1.0),
                (base.g + 0.08).min(1.0),
                (base.b + 0.08).min(1.0),
                1.0,
            ),
            _ => base,
        };
        button::Style {
            background: Some(Background::Color(bg)),
            text_color: if matches!(status, button::Status::Disabled) {
                TEXT_MUTED
            } else {
                gem_text_color(gem_idx)
            },
            border: Border {
                color: if selected_count > 0 {
                    GOLD_BRIGHT
                } else {
                    Color::from_rgba(1.0, 1.0, 1.0, 0.30)
                },
                width: if selected_count > 0 { 2.5 } else { 1.2 },
                radius: 24.0.into(),
            },
            shadow: Shadow::default(),
        }
    }
}

pub fn dark_input_style(_theme: &Theme, status: text_input::Status) -> text_input::Style {
    let border_c = match status {
        text_input::Status::Focused => GOLD,
        text_input::Status::Hovered => Color::from_rgb(0.32, 0.40, 0.54),
        _ => BORDER_SUBTLE,
    };
    text_input::Style {
        background: Background::Color(BG_INPUT),
        border: Border {
            color: border_c,
            width: 1.0,
            radius: 7.0.into(),
        },
        icon: TEXT_MUTED,
        placeholder: TEXT_MUTED,
        value: TEXT_PRIMARY,
        selection: GOLD_DARK,
    }
}
