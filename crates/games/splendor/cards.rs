//! Official Splendor card & noble catalog compiled directly into static `.rodata`.
//!
//! Single source of truth: all deck capacities (`MAX_DECK_TIER`, `TIER_DECK_COUNTS`,
//! `MAX_NOBLES_CATALOG`) and feature normalization bounds (`MAX_CARD_POINTS`,
//! `MAX_CARD_COST`, `MAX_NOBLE_POINTS`, `MAX_NOBLE_COST`) are derived at compile time
//! from the tables below — zero JSON parsing and zero manual constant sync.

use crate::models::{Card, NUM_COLORS, Noble};

pub const NUM_TIERS: usize = 3;

// Gem color indices: [W = White, U = Blue, G = Green, R = Red, B = Black]
const W: u8 = 0;
const U: u8 = 1;
const G: u8 = 2;
const R: u8 = 3;
const B: u8 = 4;

const fn card(tier: u8, bonus: u8, points: u8, cost: [u8; NUM_COLORS]) -> Card {
    Card { tier, cost, bonus, points }
}

const fn noble(id: &'static str, points: u8, cost: [u8; NUM_COLORS]) -> Noble {
    Noble { id, cost, points }
}

// ======================================================================
// Official 10 Nobles
// ======================================================================

#[rustfmt::skip]
pub const NOBLES_CATALOG: &[Noble] = &[
    //     id     pts   [ W, U, G, R, B ]
    noble("N1",    3,   [ 3, 3, 3, 0, 0 ]),
    noble("N2",    3,   [ 0, 3, 3, 3, 0 ]),
    noble("N3",    3,   [ 0, 0, 3, 3, 3 ]),
    noble("N4",    3,   [ 3, 0, 0, 3, 3 ]),
    noble("N5",    3,   [ 3, 3, 0, 0, 3 ]),
    noble("N6",    3,   [ 4, 4, 0, 0, 0 ]),
    noble("N7",    3,   [ 0, 4, 4, 0, 0 ]),
    noble("N8",    3,   [ 0, 0, 4, 4, 0 ]),
    noble("N9",    3,   [ 0, 0, 0, 4, 4 ]),
    noble("N10",   3,   [ 4, 0, 0, 0, 4 ]),
];

// ======================================================================
// Official 90 Development Cards (Tier 1: 40 | Tier 2: 30 | Tier 3: 20)
// ======================================================================

#[rustfmt::skip]
pub const TIER1_CARDS: &[Card] = &[
    //  tier  bonus  pts   [ W, U, G, R, B ]
    card( 1,    B,    0,   [ 0, 0, 1, 3, 1 ]),
    card( 1,    R,    0,   [ 1, 0, 0, 1, 3 ]),
    card( 1,    G,    0,   [ 1, 3, 1, 0, 0 ]),
    card( 1,    U,    0,   [ 0, 1, 3, 1, 0 ]),
    card( 1,    W,    0,   [ 3, 1, 0, 0, 1 ]),
    card( 1,    B,    0,   [ 2, 2, 0, 1, 0 ]),
    card( 1,    R,    0,   [ 2, 0, 1, 0, 2 ]),
    card( 1,    G,    0,   [ 0, 1, 0, 2, 2 ]),
    card( 1,    U,    0,   [ 1, 0, 2, 2, 0 ]),
    card( 1,    W,    0,   [ 0, 2, 2, 0, 1 ]),
    card( 1,    W,    0,   [ 0, 1, 2, 1, 1 ]),
    card( 1,    U,    0,   [ 1, 0, 1, 2, 1 ]),
    card( 1,    G,    0,   [ 1, 1, 0, 1, 2 ]),
    card( 1,    R,    0,   [ 2, 1, 1, 0, 1 ]),
    card( 1,    B,    0,   [ 1, 2, 1, 1, 0 ]),
    card( 1,    G,    1,   [ 0, 0, 0, 0, 4 ]),
    card( 1,    U,    1,   [ 0, 0, 0, 4, 0 ]),
    card( 1,    W,    1,   [ 0, 0, 4, 0, 0 ]),
    card( 1,    B,    1,   [ 0, 4, 0, 0, 0 ]),
    card( 1,    R,    1,   [ 4, 0, 0, 0, 0 ]),
    card( 1,    U,    0,   [ 0, 0, 2, 0, 2 ]),
    card( 1,    G,    0,   [ 0, 2, 0, 2, 0 ]),
    card( 1,    W,    0,   [ 0, 2, 0, 0, 2 ]),
    card( 1,    R,    0,   [ 2, 0, 0, 2, 0 ]),
    card( 1,    B,    0,   [ 2, 0, 2, 0, 0 ]),
    card( 1,    R,    0,   [ 1, 1, 1, 0, 1 ]),
    card( 1,    B,    0,   [ 1, 1, 1, 1, 0 ]),
    card( 1,    G,    0,   [ 1, 1, 0, 1, 1 ]),
    card( 1,    U,    0,   [ 1, 0, 1, 1, 1 ]),
    card( 1,    W,    0,   [ 0, 1, 1, 1, 1 ]),
    card( 1,    U,    0,   [ 0, 0, 0, 0, 3 ]),
    card( 1,    G,    0,   [ 0, 0, 0, 3, 0 ]),
    card( 1,    B,    0,   [ 0, 0, 3, 0, 0 ]),
    card( 1,    W,    0,   [ 0, 3, 0, 0, 0 ]),
    card( 1,    R,    0,   [ 3, 0, 0, 0, 0 ]),
    card( 1,    U,    0,   [ 1, 0, 0, 0, 2 ]),
    card( 1,    W,    0,   [ 0, 0, 0, 2, 1 ]),
    card( 1,    B,    0,   [ 0, 0, 2, 1, 0 ]),
    card( 1,    R,    0,   [ 0, 2, 1, 0, 0 ]),
    card( 1,    G,    0,   [ 2, 1, 0, 0, 0 ]),
];

#[rustfmt::skip]
pub const TIER2_CARDS: &[Card] = &[
    //  tier  bonus  pts   [ W, U, G, R, B ]
    card( 2,    W,    2,   [ 0, 1, 0, 4, 2 ]),
    card( 2,    G,    1,   [ 2, 3, 0, 0, 2 ]),
    card( 2,    R,    1,   [ 0, 2, 0, 2, 3 ]),
    card( 2,    B,    2,   [ 0, 1, 4, 2, 0 ]),
    card( 2,    W,    1,   [ 2, 3, 0, 3, 0 ]),
    card( 2,    R,    3,   [ 0, 0, 0, 6, 0 ]),
    card( 2,    B,    1,   [ 3, 0, 3, 0, 2 ]),
    card( 2,    B,    2,   [ 0, 0, 5, 3, 0 ]),
    card( 2,    B,    2,   [ 5, 0, 0, 0, 0 ]),
    card( 2,    B,    3,   [ 0, 0, 0, 0, 6 ]),
    card( 2,    G,    2,   [ 0, 0, 5, 0, 0 ]),
    card( 2,    G,    2,   [ 4, 2, 0, 0, 1 ]),
    card( 2,    U,    1,   [ 0, 2, 3, 0, 3 ]),
    card( 2,    R,    2,   [ 3, 0, 0, 0, 5 ]),
    card( 2,    W,    2,   [ 0, 0, 0, 5, 3 ]),
    card( 2,    G,    1,   [ 3, 0, 2, 3, 0 ]),
    card( 2,    G,    3,   [ 0, 0, 6, 0, 0 ]),
    card( 2,    W,    1,   [ 0, 0, 3, 2, 2 ]),
    card( 2,    U,    1,   [ 0, 2, 2, 3, 0 ]),
    card( 2,    U,    3,   [ 0, 6, 0, 0, 0 ]),
    card( 2,    R,    2,   [ 0, 0, 0, 0, 5 ]),
    card( 2,    G,    2,   [ 0, 5, 3, 0, 0 ]),
    card( 2,    B,    1,   [ 3, 2, 2, 0, 0 ]),
    card( 2,    U,    2,   [ 2, 0, 0, 1, 4 ]),
    card( 2,    U,    2,   [ 5, 3, 0, 0, 0 ]),
    card( 2,    W,    3,   [ 6, 0, 0, 0, 0 ]),
    card( 2,    W,    2,   [ 0, 0, 0, 5, 0 ]),
    card( 2,    R,    1,   [ 2, 0, 0, 2, 3 ]),
    card( 2,    R,    2,   [ 1, 4, 2, 0, 0 ]),
    card( 2,    U,    2,   [ 0, 5, 0, 0, 0 ]),
];

#[rustfmt::skip]
pub const TIER3_CARDS: &[Card] = &[
    //  tier  bonus  pts   [ W, U, G, R, B ]
    card( 3,    U,    4,   [ 7, 0, 0, 0, 0 ]),
    card( 3,    B,    4,   [ 0, 0, 0, 7, 0 ]),
    card( 3,    R,    4,   [ 0, 3, 6, 3, 0 ]),
    card( 3,    W,    4,   [ 3, 0, 0, 0, 7 ]),
    card( 3,    U,    4,   [ 6, 3, 0, 0, 3 ]),
    card( 3,    U,    5,   [ 7, 3, 0, 0, 0 ]),
    card( 3,    B,    4,   [ 0, 0, 3, 6, 3 ]),
    card( 3,    R,    1,   [ 3, 0, 3, 3, 5 ]),
    card( 3,    B,    2,   [ 3, 6, 3, 0, 0 ]),
    card( 3,    W,    3,   [ 0, 3, 3, 5, 3 ]),
    card( 3,    B,    5,   [ 0, 0, 0, 7, 3 ]),
    card( 3,    G,    5,   [ 0, 7, 3, 0, 0 ]),
    card( 3,    G,    4,   [ 0, 7, 0, 0, 0 ]),
    card( 3,    R,    5,   [ 0, 0, 7, 3, 0 ]),
    card( 3,    W,    5,   [ 0, 0, 0, 0, 7 ]),
    card( 3,    R,    4,   [ 0, 0, 7, 0, 0 ]),
    card( 3,    W,    4,   [ 3, 0, 0, 6, 3 ]),
    card( 3,    R,    3,   [ 3, 5, 3, 0, 3 ]),
    card( 3,    G,    3,   [ 5, 3, 0, 3, 3 ]),
    card( 3,    B,    3,   [ 3, 3, 5, 3, 0 ]),
];

pub const TIER_CARDS: [&[Card]; NUM_TIERS] = [TIER1_CARDS, TIER2_CARDS, TIER3_CARDS];

// ======================================================================
// Compile-Time Derived Catalog Bounds (Zero Hardcoding Across Algorithms)
// ======================================================================

pub const TIER_DECK_COUNTS: [usize; NUM_TIERS] = [
    TIER1_CARDS.len(),
    TIER2_CARDS.len(),
    TIER3_CARDS.len(),
];

pub const MAX_DECK_TIER: usize = const_max_usize(&TIER_DECK_COUNTS);
pub const MAX_NOBLES_CATALOG: usize = NOBLES_CATALOG.len();

pub const MAX_CARD_POINTS: u8 = const_max_card_points();
pub const MAX_CARD_COST: u8 = const_max_card_cost();
pub const MAX_NOBLE_POINTS: u8 = const_max_noble_points();
pub const MAX_NOBLE_COST: u8 = const_max_noble_cost();

const fn const_max_usize(vals: &[usize]) -> usize {
    let mut best = 0;
    let mut i = 0;
    while i < vals.len() {
        if vals[i] > best {
            best = vals[i];
        }
        i += 1;
    }
    best
}

const fn const_max_card_points() -> u8 {
    let mut best = 1;
    let mut t = 0;
    while t < NUM_TIERS {
        let cards = TIER_CARDS[t];
        let mut i = 0;
        while i < cards.len() {
            if cards[i].points > best {
                best = cards[i].points;
            }
            i += 1;
        }
        t += 1;
    }
    best
}

const fn const_max_card_cost() -> u8 {
    let mut best = 1;
    let mut t = 0;
    while t < NUM_TIERS {
        let cards = TIER_CARDS[t];
        let mut i = 0;
        while i < cards.len() {
            let mut c = 0;
            while c < NUM_COLORS {
                if cards[i].cost[c] > best {
                    best = cards[i].cost[c];
                }
                c += 1;
            }
            i += 1;
        }
        t += 1;
    }
    best
}

const fn const_max_noble_points() -> u8 {
    let mut best = 1;
    let mut i = 0;
    while i < NOBLES_CATALOG.len() {
        if NOBLES_CATALOG[i].points > best {
            best = NOBLES_CATALOG[i].points;
        }
        i += 1;
    }
    best
}

const fn const_max_noble_cost() -> u8 {
    let mut best = 1;
    let mut i = 0;
    while i < NOBLES_CATALOG.len() {
        let mut c = 0;
        while c < NUM_COLORS {
            if NOBLES_CATALOG[i].cost[c] > best {
                best = NOBLES_CATALOG[i].cost[c];
            }
            c += 1;
        }
        i += 1;
    }
    best
}
