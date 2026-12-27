//! Splendor data models, move enum, card loader, and gem payment helpers.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use boardgame_engine::RuleError;

pub const NUM_COLORS: usize = 5;
pub const DEFAULT_WINNING_SCORE: u32 = 15;
pub const MAX_RESERVED: usize = 3;
pub const MAX_TOKENS: u32 = 10;

pub const COLOR_NAMES: [&str; NUM_COLORS] = ["white", "blue", "green", "red", "black"];
pub const COLOR_CODES: [&str; NUM_COLORS] = ["W", "U", "G", "R", "B"];

const EMBEDDED_CARDS_JSON: &str = include_str!("../../../docs/assets/splendor/cards.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TurnPhase {
    Main,
    DiscardGems,
    ChooseNoble,
}

impl TurnPhase {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Main => "MAIN",
            Self::DiscardGems => "DISCARD_GEMS",
            Self::ChooseNoble => "CHOOSE_NOBLE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Card {
    pub tier: u8,
    pub cost: [u32; NUM_COLORS],
    pub bonus: usize,
    pub points: u32,
}

impl Card {
    pub fn to_json(&self) -> Value {
        json!({
            "tier": self.tier,
            "cost": self.cost,
            "bonus": self.bonus,
            "points": self.points,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReservedCard {
    pub card: Card,
    pub blind: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Noble {
    pub id: String,
    pub cost: [u32; NUM_COLORS],
    pub points: u32,
}

impl Noble {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "cost": self.cost,
            "points": self.points,
        })
    }
}

#[derive(Debug, Clone)]
pub struct PlayerState {
    pub name: String,
    pub gems: [u32; NUM_COLORS],
    pub gold: u32,
    pub bonuses: [u32; NUM_COLORS],
    pub reserved: Vec<ReservedCard>,
    pub purchased: Vec<Card>,
    pub nobles: Vec<Noble>,
    pub score: u32,
    pub purchased_count: u32,
}

impl PlayerState {
    pub fn new(name: String) -> Self {
        Self {
            name,
            gems: [0; NUM_COLORS],
            gold: 0,
            bonuses: [0; NUM_COLORS],
            reserved: Vec::new(),
            purchased: Vec::new(),
            nobles: Vec::new(),
            score: 0,
            purchased_count: 0,
        }
    }

    #[inline]
    pub fn total_tokens(&self) -> u32 {
        self.gems.iter().sum::<u32>() + self.gold
    }
}

/// Complete Splendor game state. Players are stored directly in clockwise turn order.
#[derive(Debug, Clone)]
pub struct SplendorState {
    pub players: Vec<PlayerState>,
    pub bank_gems: [u32; NUM_COLORS],
    pub bank_gold: u32,
    pub decks: [Vec<Card>; 3], // 0 = Tier 1, 1 = Tier 2, 2 = Tier 3
    pub board: [Vec<Card>; 3],
    pub nobles: Vec<Noble>,
    pub current_idx: usize,
    pub round_num: u32,
    pub winning_score: u32,
    pub phase: TurnPhase,
    pub eligible_nobles: Vec<usize>,
    pub final_round: bool,
    pub is_over: bool,
    pub result: Option<Value>,
}

impl SplendorState {
    #[inline]
    pub fn current_player_id(&self) -> Option<&str> {
        if self.is_over {
            None
        } else {
            self.players.get(self.current_idx).map(|p| p.name.as_str())
        }
    }

    #[inline]
    pub fn player_idx(&self, name: &str) -> Option<usize> {
        self.players.iter().position(|p| p.name == name)
    }

    #[inline]
    pub fn player(&self, name: &str) -> Option<&PlayerState> {
        self.players.iter().find(|p| p.name == name)
    }

    #[inline]
    pub fn player_mut(&mut self, name: &str) -> Option<&mut PlayerState> {
        self.players.iter_mut().find(|p| p.name == name)
    }

    pub fn player_names(&self) -> Vec<String> {
        self.players.iter().map(|p| p.name.clone()).collect()
    }
}

/// Typed Splendor move shared by both the JSON server API and the zero-JSON RL/MCTS engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplendorMove {
    BuyBoard { tier: usize, slot: usize },
    BuyReserved { index: usize },
    ReserveBoard { tier: usize, slot: usize },
    ReserveBlind { tier: usize },
    TakeGems([u32; NUM_COLORS]),
    Pass,
    Discard { gems: [u32; NUM_COLORS], gold: u32 },
    ChooseNoble { index: usize },
}

/// Compute exact gem & gold payment for `card`, or `RuleError` if unaffordable.
pub(crate) fn compute_payment(
    player: &PlayerState,
    card: &Card,
) -> Result<([u32; NUM_COLORS], u32), RuleError> {
    let mut paid_gems = [0u32; NUM_COLORS];
    let mut gold_needed = 0u32;
    for c in 0..NUM_COLORS {
        let effective = card.cost[c].saturating_sub(player.bonuses[c]);
        let use_gem = player.gems[c].min(effective);
        paid_gems[c] = use_gem;
        gold_needed += effective - use_gem;
    }
    if gold_needed > player.gold {
        return Err(RuleError::new(format!(
            "Cannot afford card (short by {} gem(s) after gold)",
            gold_needed - player.gold
        )));
    }
    Ok((paid_gems, gold_needed))
}

/// Parse gem color token into `0..5` (or `5` for gold when `allow_gold = true`).
pub fn parse_gem_color(raw: &str, allow_gold: bool) -> Result<usize, RuleError> {
    let idx = match raw.trim().to_lowercase().as_str() {
        "0" | "w" | "white" => Some(0),
        "1" | "u" | "blue" => Some(1),
        "2" | "g" | "green" => Some(2),
        "3" | "r" | "red" => Some(3),
        "4" | "b" | "k" | "black" => Some(4),
        "5" | "y" | "yellow" | "gold" | "joker" if allow_gold => Some(NUM_COLORS),
        _ => None,
    };
    idx.ok_or_else(|| {
        let valid = if allow_gold { "w/u/g/r/b/y" } else { "w/u/g/r/b" };
        RuleError::new(format!("Unknown gem color '{raw}' (expected {valid})"))
    })
}

/// Load the 90 official development cards (40/30/20) and 10 Nobles embedded at compile time.
pub(crate) fn load_embedded_cards() -> ([Vec<Card>; 3], Vec<Noble>) {
    #[derive(Deserialize)]
    struct RawCard {
        cost: [u32; NUM_COLORS],
        bonus: usize,
        points: u32,
    }
    #[derive(Deserialize)]
    struct RawFile {
        nobles: Vec<Noble>,
        tiers: HashMap<String, Vec<RawCard>>,
    }

    let raw: RawFile =
        serde_json::from_str(EMBEDDED_CARDS_JSON).expect("embedded cards.json must be valid");
    let mut decks: [Vec<Card>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for tier in 1u8..=3u8 {
        if let Some(items) = raw.tiers.get(&tier.to_string()) {
            decks[(tier - 1) as usize] = items
                .iter()
                .map(|c| Card {
                    tier,
                    cost: c.cost,
                    bonus: c.bonus,
                    points: c.points,
                })
                .collect();
        }
    }
    (decks, raw.nobles)
}
