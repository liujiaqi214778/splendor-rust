//! Data models and constants for Splendor.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::base::RuleError;

pub const NUM_COLORS: usize = 5;
pub const DEFAULT_WINNING_SCORE: u32 = 15;
pub const MAX_RESERVED: usize = 3;
pub const MAX_TOKENS: u32 = 10;

pub const COLOR_NAMES: [&str; NUM_COLORS] = ["white", "blue", "green", "red", "black"];
pub const COLOR_CODES: [&str; NUM_COLORS] = ["W", "U", "G", "R", "B"];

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Eq)]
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

    pub fn total_tokens(&self) -> u32 {
        self.gems.iter().sum::<u32>() + self.gold
    }
}

#[derive(Debug, Clone)]
pub struct SplendorState {
    pub player_order: Vec<String>,
    pub players: HashMap<String, PlayerState>,
    pub bank_gems: [u32; NUM_COLORS],
    pub bank_gold: u32,
    pub decks: [Vec<Card>; 3], // index 0 = Tier 1, 1 = Tier 2, 2 = Tier 3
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
    pub fn current_player_id(&self) -> Option<&str> {
        if self.is_over || self.player_order.is_empty() {
            None
        } else {
            self.player_order.get(self.current_idx).map(|s| s.as_str())
        }
    }
}

/// Parse gem token into 0..4 (or 5 for gold when `allow_gold = true`).
pub fn parse_gem_color(raw: &str, allow_gold: bool) -> Result<usize, RuleError> {
    let key = raw.trim().to_lowercase();
    let idx = match key.as_str() {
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
