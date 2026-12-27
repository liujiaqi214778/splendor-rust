//! Pure-Rust bitboard 5/6/7-card Texas Hold'em hand evaluator (~20ns per evaluation).
//!
//! Packed monotonic `u32` score layout: `(category << 20) | (k0 << 16) | (k1 << 12) | (k2 << 8) | (k3 << 4) | k4`,
//! where `category` is `0..=8`:
//! 0 = High Card, 1 = One Pair, 2 = Two Pair, 3 = Three of a Kind,
//! 4 = Straight, 5 = Flush, 6 = Full House, 7 = Four of a Kind, 8 = Straight Flush.

use crate::models::{card_rank, card_suit};

pub const CAT_HIGH_CARD: u32 = 0;
pub const CAT_ONE_PAIR: u32 = 1;
pub const CAT_TWO_PAIR: u32 = 2;
pub const CAT_TRIPS: u32 = 3;
pub const CAT_STRAIGHT: u32 = 4;
pub const CAT_FLUSH: u32 = 5;
pub const CAT_FULL_HOUSE: u32 = 6;
pub const CAT_QUADS: u32 = 7;
pub const CAT_STRAIGHT_FLUSH: u32 = 8;

#[inline]
const fn pack(cat: u32, k0: u32, k1: u32, k2: u32, k3: u32, k4: u32) -> u32 {
    (cat << 20) | (k0 << 16) | (k1 << 12) | (k2 << 8) | (k3 << 4) | k4
}

/// Returns highest rank (`3..=12`, where `3` = 5-high wheel A-2-3-4-5) if `mask` contains a 5-card straight.
#[inline]
fn highest_straight(mask: u16) -> Option<u32> {
    // Check 10-J-Q-K-A (high=12) down to 2-3-4-5-6 (high=4)
    let mut hi: u32 = 12;
    loop {
        let pat = 0x1Fu16 << (hi - 4);
        if (mask & pat) == pat {
            return Some(hi);
        }
        if hi == 4 {
            break;
        }
        hi -= 1;
    }
    // Wheel: A-2-3-4-5 -> bits 12, 0, 1, 2, 3
    const WHEEL: u16 = (1 << 12) | 0b1111;
    if (mask & WHEEL) == WHEEL {
        return Some(3);
    }
    None
}

/// Extract up to `n` highest set bit indices from a 13-bit rank mask.
#[inline]
fn top_ranks(mut mask: u16, n: usize) -> [u32; 5] {
    let mut out = [0u32; 5];
    let mut idx = 0usize;
    while idx < n && mask != 0 {
        let hi = 15 - mask.leading_zeros();
        out[idx] = hi;
        mask &= !(1u16 << hi);
        idx += 1;
    }
    out
}

/// Evaluate the strongest 5-card poker hand out of `cards` (supports 5, 6, or 7 cards).
pub fn evaluate_cards(cards: &[u8]) -> u32 {
    let mut suit_masks = [0u16; 4];
    let mut rank_counts = [0u8; 13];
    let mut all_ranks = 0u16;

    for &c in cards {
        let r = card_rank(c) as usize;
        let s = card_suit(c) as usize;
        let bit = 1u16 << r;
        suit_masks[s] |= bit;
        all_ranks |= bit;
        rank_counts[r] += 1;
    }

    // Check flush / straight flush first
    let mut flush_mask = 0u16;
    for &sm in &suit_masks {
        if sm.count_ones() >= 5 {
            flush_mask = sm;
            if let Some(hi) = highest_straight(sm) {
                return pack(CAT_STRAIGHT_FLUSH, hi, 0, 0, 0, 0);
            }
            break;
        }
    }

    // Classify multiplicities from Ace (12) down to Two (0)
    let mut quad: Option<u32> = None;
    let mut trips = [None; 2];
    let mut t_len = 0usize;
    let mut pairs = [None; 3];
    let mut p_len = 0usize;

    for r in (0..13usize).rev() {
        match rank_counts[r] {
            4 => quad = Some(r as u32),
            3 => {
                if t_len < 2 {
                    trips[t_len] = Some(r as u32);
                    t_len += 1;
                }
            }
            2 => {
                if p_len < 3 {
                    pairs[p_len] = Some(r as u32);
                    p_len += 1;
                }
            }
            _ => {}
        }
    }

    // Four of a Kind
    if let Some(q) = quad {
        let k = top_ranks(all_ranks & !(1u16 << q), 1)[0];
        return pack(CAT_QUADS, q, k, 0, 0, 0);
    }

    // Full House
    if let Some(t0) = trips[0] {
        let pair_hi = match (trips[1], pairs[0]) {
            (Some(t1), Some(p0)) => Some(t1.max(p0)),
            (Some(t1), None) => Some(t1),
            (None, Some(p0)) => Some(p0),
            (None, None) => None,
        };
        if let Some(ph) = pair_hi {
            return pack(CAT_FULL_HOUSE, t0, ph, 0, 0, 0);
        }
    }

    // Flush
    if flush_mask != 0 {
        let k = top_ranks(flush_mask, 5);
        return pack(CAT_FLUSH, k[0], k[1], k[2], k[3], k[4]);
    }

    // Straight
    if let Some(hi) = highest_straight(all_ranks) {
        return pack(CAT_STRAIGHT, hi, 0, 0, 0, 0);
    }

    // Three of a Kind
    if let Some(t0) = trips[0] {
        let k = top_ranks(all_ranks & !(1u16 << t0), 2);
        return pack(CAT_TRIPS, t0, k[0], k[1], 0, 0);
    }

    // Two Pair
    if let (Some(p0), Some(p1)) = (pairs[0], pairs[1]) {
        let k = top_ranks(all_ranks & !(1u16 << p0) & !(1u16 << p1), 1)[0];
        return pack(CAT_TWO_PAIR, p0, p1, k, 0, 0);
    }

    // One Pair
    if let Some(p0) = pairs[0] {
        let k = top_ranks(all_ranks & !(1u16 << p0), 3);
        return pack(CAT_ONE_PAIR, p0, k[0], k[1], k[2], 0);
    }

    // High Card
    let k = top_ranks(all_ranks, 5);
    pack(CAT_HIGH_CARD, k[0], k[1], k[2], k[3], k[4])
}

#[inline]
pub fn evaluate_7(hole: [u8; 2], board: &[u8]) -> u32 {
    let mut buf = [0u8; 7];
    buf[0] = hole[0];
    buf[1] = hole[1];
    let n = board.len().min(5);
    buf[2..2 + n].copy_from_slice(&board[..n]);
    evaluate_cards(&buf[..2 + n])
}

pub fn hand_category_name(score: u32) -> &'static str {
    match score >> 20 {
        CAT_STRAIGHT_FLUSH => {
            if ((score >> 16) & 0xF) == 12 {
                "Royal Flush"
            } else {
                "Straight Flush"
            }
        }
        CAT_QUADS => "Four of a Kind",
        CAT_FULL_HOUSE => "Full House",
        CAT_FLUSH => "Flush",
        CAT_STRAIGHT => "Straight",
        CAT_TRIPS => "Three of a Kind",
        CAT_TWO_PAIR => "Two Pair",
        CAT_ONE_PAIR => "One Pair",
        _ => "High Card",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::make_card;

    fn c(s: &str) -> u8 {
        let b = s.as_bytes();
        let rank = match b[0] as char {
            '2' => 0, '3' => 1, '4' => 2, '5' => 3, '6' => 4,
            '7' => 5, '8' => 6, '9' => 7, 'T' => 8, 'J' => 9,
            'Q' => 10, 'K' => 11, 'A' => 12,
            _ => panic!("bad rank {s}"),
        };
        let suit = match b[1] as char {
            'c' => 0, 'd' => 1, 'h' => 2, 's' => 3,
            _ => panic!("bad suit {s}"),
        };
        make_card(rank, suit)
    }

    fn eval(codes: &[&str]) -> u32 {
        let cards: Vec<u8> = codes.iter().map(|s| c(s)).collect();
        evaluate_cards(&cards)
    }

    #[test]
    fn hand_ranking_strict_order() {
        let royal = eval(&["As", "Ks", "Qs", "Js", "Ts", "2c", "3d"]);
        let sf_wheel = eval(&["As", "2s", "3s", "4s", "5s", "Kd", "Qc"]);
        let quads = eval(&["9s", "9h", "9d", "9c", "As", "2c", "3d"]);
        let fh_two_trips = eval(&["Ks", "Kh", "Kd", "Qs", "Qh", "Qd", "2c"]);
        let flush = eval(&["Ah", "Jh", "9h", "6h", "2h", "Kc", "Kd"]);
        let straight = eval(&["Ts", "9d", "8h", "7c", "6s", "2c", "2d"]);
        let wheel = eval(&["As", "2d", "3h", "4c", "5s", "Kd", "Kc"]);
        let trips = eval(&["8s", "8d", "8h", "Ac", "Ks", "2c", "3d"]);
        let two_pair = eval(&["As", "Ad", "Kh", "Kc", "Qs", "Qd", "2c"]);
        let pair = eval(&["As", "Ad", "Kh", "Qc", "Js", "3d", "2c"]);
        let high = eval(&["As", "Kd", "Qh", "Jc", "9s", "3d", "2c"]);

        assert_eq!(hand_category_name(royal), "Royal Flush");
        assert_eq!(hand_category_name(sf_wheel), "Straight Flush");
        assert_eq!(hand_category_name(fh_two_trips), "Full House");

        let ordered = [
            royal, sf_wheel, quads, fh_two_trips, flush, straight, wheel, trips, two_pair, pair, high,
        ];
        for w in ordered.windows(2) {
            assert!(w[0] > w[1], "expected {:x} > {:x}", w[0], w[1]);
        }
    }

    #[test]
    fn kicker_and_tie_precision() {
        let ak = eval(&["As", "Kd", "7h", "7c", "2s", "3d", "9c"]);
        let aq = eval(&["As", "Qd", "7h", "7c", "2s", "3d", "9c"]);
        assert!(ak > aq);

        // Board plays (identical best 5)
        let p1 = eval(&["2c", "3d", "As", "Ks", "Qs", "Js", "Ts"]);
        let p2 = eval(&["4c", "5d", "As", "Ks", "Qs", "Js", "Ts"]);
        assert_eq!(p1, p2);
    }
}
