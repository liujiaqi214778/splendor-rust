//! Splendor data models, move enum, and gem payment helpers.
//!
//! `SplendorState` is intentionally 100% `Copy` (zero heap `Vec`/`String`/`Value` fields)
//! so MCTS node expansion clones the entire game state with a single ~1.4 KiB `memcpy`
//! instead of ~20+ heap allocations per node.

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use boardgame_engine::RuleError;
pub use boardgame_utils::InlineVec;

pub use crate::cards::{
    MAX_CARD_COST, MAX_CARD_POINTS, MAX_DECK_TIER, MAX_NOBLE_COST, MAX_NOBLE_POINTS,
    MAX_NOBLES_CATALOG, NOBLES_CATALOG, NUM_TIERS, TIER_CARDS, TIER_DECK_COUNTS,
};

pub const NUM_COLORS: usize = 5;
pub const DEFAULT_WINNING_SCORE: u32 = 15;
pub const MAX_PLAYERS_CAP: usize = 4;
pub const MAX_OPPONENTS: usize = MAX_PLAYERS_CAP - 1;
pub const MAX_RESERVED: usize = 3;
pub const MAX_BOARD_SLOTS: usize = 4;
pub const NUM_BOARD_CARDS: usize = NUM_TIERS * MAX_BOARD_SLOTS;
pub const MAX_NOBLES_BOARD: usize = MAX_PLAYERS_CAP + 1;
pub const MAX_TOKENS: u32 = 10;
pub const INITIAL_BANK_GOLD: u8 = 5;
pub const MIN_BANK_FOR_TAKE_TWO: u8 = 4;
pub const MAX_BANK_GEMS: u8 = initial_bank_gems(MAX_PLAYERS_CAP);

#[inline]
pub const fn initial_bank_gems(num_players: usize) -> u8 {
    match num_players {
        2 => 4,
        3 => 5,
        _ => 7,
    }
}

pub const COLOR_NAMES: [&str; NUM_COLORS] = ["white", "blue", "green", "red", "black"];
pub const COLOR_CODES: [&str; NUM_COLORS] = ["W", "U", "G", "R", "B"];

// ======================================================================
// Domain Models (`Copy`, zero heap allocation)
// ======================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TurnPhase {
    #[default]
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

/// 8-byte compact development card (`tier ∈ 1..=3`, `cost ∈ 0..=7`, `bonus ∈ 0..=4`, `points ∈ 0..=5`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Card {
    pub tier: u8,
    pub cost: [u8; NUM_COLORS],
    pub bonus: u8,
    pub points: u8,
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReservedCard {
    pub card: Card,
    pub blind: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Noble {
    pub id: &'static str,
    pub cost: [u8; NUM_COLORS],
    pub points: u8,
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

/// Compact per-seat gameplay state (`Copy`, zero heap fields).
///
/// Cold online-server metadata (`name`, `purchased` card history) is stored in `SplendorMatch`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlayerState {
    pub gems: [u8; NUM_COLORS],
    pub gold: u8,
    pub bonuses: [u8; NUM_COLORS],
    pub reserved: InlineVec<ReservedCard, MAX_RESERVED>,
    pub score: u8,
    pub purchased_count: u8,
    pub nobles_count: u8,
}

impl PlayerState {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn total_tokens(&self) -> u32 {
        let mut sum = self.gold as u32;
        for &g in &self.gems {
            sum += g as u32;
        }
        sum
    }
}

/// Complete Splendor gameplay state (`Copy`, zero heap allocations on `clone()`).
///
/// Players are stored directly in clockwise turn order (`0..players.len()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplendorState {
    pub players: InlineVec<PlayerState, MAX_PLAYERS_CAP>,
    pub bank_gems: [u8; NUM_COLORS],
    pub bank_gold: u8,
    pub decks: [InlineVec<Card, MAX_DECK_TIER>; NUM_TIERS], // 0 = Tier 1, 1 = Tier 2, 2 = Tier 3
    pub board: [InlineVec<Card, MAX_BOARD_SLOTS>; NUM_TIERS],
    pub nobles: InlineVec<Noble, MAX_NOBLES_BOARD>,
    pub current_idx: usize,
    pub round_num: u32,
    pub winning_score: u32,
    pub phase: TurnPhase,
    pub eligible_nobles: InlineVec<u8, MAX_NOBLES_BOARD>,
    pub final_round: bool,
    pub is_over: bool,
}

impl SplendorState {
    /// Construct a fresh shuffled Splendor game directly from the compile-time catalog slices
    /// (`TIER_CARDS` / `NOBLES_CATALOG` — zero JSON parsing, zero runtime init, zero heap allocations).
    pub(crate) fn new_shuffled(
        num_players: usize,
        winning_score: u32,
        rng: &mut StdRng,
    ) -> Self {
        let mut decks: [InlineVec<Card, MAX_DECK_TIER>; NUM_TIERS] =
            std::array::from_fn(|t| InlineVec::from_slice(TIER_CARDS[t]));
        for deck in &mut decks {
            deck.as_mut_slice().shuffle(rng);
        }
        let mut all_nobles: InlineVec<Noble, MAX_NOBLES_CATALOG> =
            InlineVec::from_slice(NOBLES_CATALOG);
        all_nobles.as_mut_slice().shuffle(rng);

        let mut board: [InlineVec<Card, MAX_BOARD_SLOTS>; NUM_TIERS] = Default::default();
        for tier in 0..NUM_TIERS {
            for _ in 0..MAX_BOARD_SLOTS {
                if let Some(card) = decks[tier].pop() {
                    board[tier].push(card);
                }
            }
        }

        let mut nobles = InlineVec::new();
        for &n in all_nobles.iter().take(num_players + 1) {
            nobles.push(n);
        }

        let mut players = InlineVec::new();
        for _ in 0..num_players {
            players.push(PlayerState::new());
        }

        let gem_per_color = initial_bank_gems(num_players);

        Self {
            players,
            bank_gems: [gem_per_color; NUM_COLORS],
            bank_gold: INITIAL_BANK_GOLD,
            decks,
            board,
            nobles,
            current_idx: 0,
            round_num: 1,
            winning_score,
            phase: TurnPhase::Main,
            eligible_nobles: InlineVec::new(),
            final_round: false,
            is_over: false,
        }
    }

    /// Fast zero-allocation game constructor for RL self-play and evaluation pools.
    pub fn new_for_training(num_players: usize, deal_seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(deal_seed);
        Self::new_shuffled(num_players, DEFAULT_WINNING_SCORE, &mut rng)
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

/// Fast zero-allocation affordability check for the legal mask & observation encoder hot paths.
#[inline]
pub(crate) fn can_afford(player: &PlayerState, card: &Card) -> bool {
    let mut gold_needed = 0u32;
    for c in 0..NUM_COLORS {
        let effective = card.cost[c].saturating_sub(player.bonuses[c]);
        gold_needed += effective.saturating_sub(player.gems[c]) as u32;
    }
    gold_needed <= player.gold as u32
}

/// Compute exact gem & gold payment for `card`, or `RuleError` if unaffordable.
pub(crate) fn compute_payment(
    player: &PlayerState,
    card: &Card,
) -> Result<([u8; NUM_COLORS], u8), RuleError> {
    let mut paid_gems = [0u8; NUM_COLORS];
    let mut gold_needed = 0u32;
    for c in 0..NUM_COLORS {
        let effective = card.cost[c].saturating_sub(player.bonuses[c]);
        let use_gem = player.gems[c].min(effective);
        paid_gems[c] = use_gem;
        gold_needed += (effective - use_gem) as u32;
    }
    if gold_needed > player.gold as u32 {
        return Err(RuleError::new(format!(
            "Cannot afford card (short by {} gem(s) after gold)",
            gold_needed - player.gold as u32
        )));
    }
    Ok((paid_gems, gold_needed as u8))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cards_derived_constants_match_official_rules() {
        assert_eq!(TIER_DECK_COUNTS, [40, 30, 20]);
        assert_eq!(MAX_DECK_TIER, 40);
        assert_eq!(MAX_NOBLES_CATALOG, 10);
        assert_eq!(MAX_CARD_POINTS, 5);
        assert_eq!(MAX_CARD_COST, 7);
        assert_eq!(MAX_NOBLE_POINTS, 3);
        assert_eq!(MAX_NOBLE_COST, 4);
        assert_eq!(TIER_CARDS[0].len(), TIER_DECK_COUNTS[0]);
        assert_eq!(TIER_CARDS[1].len(), TIER_DECK_COUNTS[1]);
        assert_eq!(TIER_CARDS[2].len(), TIER_DECK_COUNTS[2]);
        assert_eq!(NOBLES_CATALOG.len(), MAX_NOBLES_CATALOG);
    }
}
