//! Pure domain models for No-Limit Texas Hold'em (2–10 players).

use serde::{Deserialize, Serialize};

pub const MIN_PLAYERS: usize = 2;
pub const MAX_PLAYERS: usize = 10;
pub const DECK_SIZE: usize = 52;

pub const DEFAULT_STARTING_CHIPS: u32 = 1000;
pub const DEFAULT_SMALL_BLIND: u32 = 5;
pub const DEFAULT_MAX_HANDS: u32 = 0; // 0 = SNG until 1 player remains

pub const RANK_CHARS: [char; 13] = [
    '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
];
pub const RANK_LABELS: [&str; 13] = [
    "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A",
];
pub const SUIT_CHARS: [char; 4] = ['c', 'd', 'h', 's'];
pub const SUIT_SYMBOLS: [char; 4] = ['♣', '♦', '♥', '♠'];

/// Compact card representation `0..52` (`rank = id / 4` in `0..13`, `suit = id % 4` in `0..4`).
#[inline]
pub const fn make_card(rank: u8, suit: u8) -> u8 {
    rank * 4 + suit
}

#[inline]
pub const fn card_rank(card: u8) -> u8 {
    card / 4
}

#[inline]
pub const fn card_suit(card: u8) -> u8 {
    card % 4
}

pub fn format_card_ascii(card: u8) -> String {
    let r = (card_rank(card) as usize).min(12);
    let s = (card_suit(card) as usize).min(3);
    format!("{}{}", RANK_CHARS[r], SUIT_CHARS[s])
}

pub fn format_card_pretty(card: u8) -> String {
    let r = (card_rank(card) as usize).min(12);
    let s = (card_suit(card) as usize).min(3);
    format!("{}{}", RANK_LABELS[r], SUIT_SYMBOLS[s])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Street {
    Preflop = 0,
    Flop = 1,
    Turn = 2,
    River = 3,
}

impl Street {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preflop => "PREFLOP",
            Self::Flop => "FLOP",
            Self::Turn => "TURN",
            Self::River => "RIVER",
        }
    }

    pub fn next(self) -> Option<Self> {
        match self {
            Self::Preflop => Some(Self::Flop),
            Self::Flop => Some(Self::Turn),
            Self::Turn => Some(Self::River),
            Self::River => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldemMove {
    Fold,
    CheckCall,
    /// Total bet amount on the current street (`raise_to`), clamped to all-in if `>= stack + street_bet`.
    RaiseTo(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionRecord {
    pub seat: u8,
    pub street: u8,
    /// 0 = Fold, 1 = Check/Call, 2 = Bet/Raise, 3 = All-in
    pub kind: u8,
    /// Bet size normalized by pot at decision time (clamped to 4.0)
    pub size_ratio_q100: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerSeat {
    pub id: String,
    pub chips: u32,
    pub hole: [u8; 2],
    pub has_hole: bool,
    pub eliminated: bool,
    pub folded: bool,
    pub all_in: bool,
    pub street_bet: u32,
    pub total_committed: u32,
    pub acted_this_street: bool,
    /// Highest full-raise `current_bet` at which this player has already had a turn to raise.
    pub last_acted_full_bet: u32,
    /// Starting stack at the beginning of the current hand (for per-hand EV / R-NaD reward).
    pub hand_start_chips: u32,
}

impl PlayerSeat {
    pub fn new(id: String, chips: u32) -> Self {
        Self {
            id,
            chips,
            hole: [0, 0],
            has_hole: false,
            eliminated: chips == 0,
            folded: false,
            all_in: false,
            street_bet: 0,
            total_committed: 0,
            acted_this_street: false,
            last_acted_full_bet: 0,
            hand_start_chips: chips,
        }
    }

    #[inline]
    pub fn in_hand(&self) -> bool {
        !self.eliminated && !self.folded
    }

    #[inline]
    pub fn can_act(&self) -> bool {
        self.in_hand() && !self.all_in && self.chips > 0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidePot {
    pub amount: u32,
    pub eligible_seats: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LastHandSummary {
    pub hand_num: u32,
    pub board: Vec<u8>,
    pub showdown_cards: Vec<(usize, [u8; 2], String)>,
    pub payouts: Vec<(usize, u32)>,
    pub summary_text: String,
}

#[derive(Debug, Clone)]
pub struct HoldemState {
    pub players: Vec<PlayerSeat>,
    pub starting_chips: u32,
    pub small_blind: u32,
    pub big_blind: u32,
    pub max_hands: u32,
    /// When `true` (used in R-NaD training), match ends cleanly after a single hand.
    pub single_hand_mode: bool,

    pub hand_num: u32,
    pub button_idx: usize,
    pub sb_idx: usize,
    pub bb_idx: usize,

    pub street: Street,
    pub deck: Vec<u8>,
    pub board: Vec<u8>,
    pub pot: u32,
    pub current_bet: u32,
    pub last_full_raise_bet: u32,
    pub min_raise: u32,
    pub current_idx: usize,
    pub num_raises_this_street: u8,
    pub action_history: Vec<ActionRecord>,

    pub is_over: bool,
    pub winners: Vec<String>,
    pub last_hand: Option<LastHandSummary>,
    pub rng_seed: u64,
}

impl HoldemState {
    pub fn current_player_id(&self) -> Option<&str> {
        self.players.get(self.current_idx).map(|p| p.id.as_str())
    }

    pub fn player_idx(&self, player_id: &str) -> Option<usize> {
        self.players.iter().position(|p| p.id == player_id)
    }

    pub fn alive_count(&self) -> usize {
        self.players.iter().filter(|p| !p.eliminated).count()
    }

    pub fn in_hand_count(&self) -> usize {
        self.players.iter().filter(|p| p.in_hand()).count()
    }

    pub fn to_call(&self, seat_idx: usize) -> u32 {
        let p = &self.players[seat_idx];
        self.current_bet.saturating_sub(p.street_bet).min(p.chips)
    }

    /// Whether `seat_idx` is allowed to bet/raise (respecting the incomplete all-in rule).
    pub fn can_raise(&self, seat_idx: usize) -> bool {
        let p = &self.players[seat_idx];
        if !p.can_act() {
            return false;
        }
        let call_needed = self.current_bet.saturating_sub(p.street_bet);
        if p.chips <= call_needed {
            return false;
        }
        // Must have at least one other player who can still respond or contribute
        let other_can_act = self
            .players
            .iter()
            .enumerate()
            .any(|(i, o)| i != seat_idx && o.can_act());
        if !other_can_act {
            return false;
        }
        // Incomplete all-in guard: if this player already acted at the last full-raise bet,
        // a short all-in that raised current_bet by < min_raise does NOT reopen raising for them.
        if p.acted_this_street && p.last_acted_full_bet >= self.last_full_raise_bet {
            return false;
        }
        true
    }

    /// Minimum total street bet (`raise_to`) for a legal full raise, or all-in if stack is smaller.
    pub fn min_raise_to(&self, seat_idx: usize) -> u32 {
        let p = &self.players[seat_idx];
        let max_total = p.street_bet + p.chips;
        let min_full = if self.current_bet == 0 {
            self.big_blind
        } else {
            self.current_bet + self.min_raise
        };
        min_full.min(max_total)
    }

    pub fn max_raise_to(&self, seat_idx: usize) -> u32 {
        let p = &self.players[seat_idx];
        p.street_bet + p.chips
    }
}
