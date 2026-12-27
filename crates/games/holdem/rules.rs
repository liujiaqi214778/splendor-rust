//! Pure, single-source-of-truth No-Limit Texas Hold'em rules engine (2–10 players).
//!
//! Handles Heads-Up vs 3–10P blinds & turn order, min-raise & incomplete all-in rules,
//! multi-layer main/side pot calculation, odd-chip distribution, and SNG/match progression.

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use boardgame_engine::RuleError;

use crate::eval::{evaluate_7, hand_category_name};
use crate::models::{
    ActionRecord, DECK_SIZE, HoldemMove, HoldemState, LastHandSummary, PlayerSeat, SidePot, Street,
    format_card_pretty,
};

#[derive(Debug, Clone)]
pub struct MoveSummary {
    pub actor_idx: usize,
    pub description: String,
    pub hand_finished: bool,
    pub hand_summary: Option<LastHandSummary>,
    pub match_finished: bool,
}

fn next_seat_matching<F>(players: &[PlayerSeat], from: usize, pred: F) -> Option<usize>
where
    F: Fn(&PlayerSeat) -> bool,
{
    let n = players.len();
    for step in 1..=n {
        let idx = (from + step) % n;
        if pred(&players[idx]) {
            return Some(idx);
        }
    }
    None
}

fn first_seat_from<F>(players: &[PlayerSeat], start: usize, pred: F) -> Option<usize>
where
    F: Fn(&PlayerSeat) -> bool,
{
    let n = players.len();
    for step in 0..n {
        let idx = (start + step) % n;
        if pred(&players[idx]) {
            return Some(idx);
        }
    }
    None
}

pub fn create_initial_state(
    player_ids: &[String],
    starting_chips: u32,
    small_blind: u32,
    max_hands: u32,
    single_hand_mode: bool,
    seed: u64,
) -> HoldemState {
    let sb = small_blind.max(1);
    let bb = sb.saturating_mul(2);
    let players: Vec<PlayerSeat> = player_ids
        .iter()
        .map(|id| PlayerSeat::new(id.clone(), starting_chips))
        .collect();

    let mut state = HoldemState {
        players,
        starting_chips,
        small_blind: sb,
        big_blind: bb,
        max_hands,
        single_hand_mode,
        hand_num: 0,
        button_idx: 0,
        sb_idx: 0,
        bb_idx: 0,
        street: Street::Preflop,
        deck: Vec::with_capacity(DECK_SIZE),
        board: Vec::with_capacity(5),
        pot: 0,
        current_bet: 0,
        last_full_raise_bet: 0,
        min_raise: bb,
        current_idx: 0,
        num_raises_this_street: 0,
        action_history: Vec::with_capacity(48),
        is_over: false,
        winners: Vec::new(),
        last_hand: None,
        rng_seed: seed,
    };

    // Randomize initial button seat from seed
    let mut rng = StdRng::seed_from_u64(seed);
    if !state.players.is_empty() {
        use rand::Rng;
        state.button_idx = rng.random_range(0..state.players.len());
    }
    state.rng_seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    start_next_hand(&mut state);
    state
}

fn post_blind(state: &mut HoldemState, seat_idx: usize, amount: u32) -> u32 {
    let p = &mut state.players[seat_idx];
    let paid = amount.min(p.chips);
    p.chips -= paid;
    p.street_bet += paid;
    p.total_committed += paid;
    if p.chips == 0 {
        p.all_in = true;
    }
    state.pot += paid;
    paid
}

pub fn start_next_hand(state: &mut HoldemState) {
    // Eliminate zero-chip players
    for p in &mut state.players {
        if p.chips == 0 {
            p.eliminated = true;
        }
    }

    let alive = state.alive_count();
    if alive <= 1 || (state.max_hands > 0 && state.hand_num >= state.max_hands) {
        finalize_match(state);
        return;
    }

    // Advance button on hands after the first
    if state.hand_num > 0 {
        if let Some(next_btn) = next_seat_matching(&state.players, state.button_idx, |p| !p.eliminated) {
            state.button_idx = next_btn;
        }
    } else if state.players[state.button_idx].eliminated
        && let Some(first_alive) = first_seat_from(&state.players, state.button_idx, |p| !p.eliminated)
    {
        state.button_idx = first_alive;
    }

    state.hand_num += 1;
    state.street = Street::Preflop;
    state.board.clear();
    state.pot = 0;
    state.current_bet = 0;
    state.last_full_raise_bet = 0;
    state.min_raise = state.big_blind;
    state.num_raises_this_street = 0;
    state.action_history.clear();

    // Fresh shuffled 52-card deck
    let mut rng = StdRng::seed_from_u64(
        state
            .rng_seed
            .wrapping_add((state.hand_num as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
    );
    state.deck = (0..DECK_SIZE as u8).collect();
    state.deck.shuffle(&mut rng);

    for p in &mut state.players {
        p.hand_start_chips = p.chips;
        p.street_bet = 0;
        p.total_committed = 0;
        p.acted_this_street = false;
        p.last_acted_full_bet = 0;
        p.all_in = false;
        if p.eliminated {
            p.folded = true;
            p.has_hole = false;
            p.hole = [0, 0];
        } else {
            p.folded = false;
            p.has_hole = true;
            let c0 = state.deck.pop().unwrap_or(0);
            let c1 = state.deck.pop().unwrap_or(1);
            p.hole = [c0, c1];
        }
    }

    // Blinds: Heads-Up (2 alive) -> BTN is SB; 3..=10 alive -> left of BTN is SB, then BB
    let (sb_idx, bb_idx) = if alive == 2 {
        let sb = state.button_idx;
        let bb = next_seat_matching(&state.players, sb, |p| !p.eliminated).unwrap_or(sb);
        (sb, bb)
    } else {
        let sb = next_seat_matching(&state.players, state.button_idx, |p| !p.eliminated)
            .unwrap_or(state.button_idx);
        let bb = next_seat_matching(&state.players, sb, |p| !p.eliminated).unwrap_or(sb);
        (sb, bb)
    };
    state.sb_idx = sb_idx;
    state.bb_idx = bb_idx;

    let sb_paid = post_blind(state, sb_idx, state.small_blind);
    let bb_paid = post_blind(state, bb_idx, state.big_blind);
    state.current_bet = sb_paid.max(bb_paid);
    state.last_full_raise_bet = state.current_bet;
    state.min_raise = state.big_blind;

    // First preflop actor: HU -> SB (BTN), 3+ -> left of BB (UTG)
    let first_actor = if alive == 2 {
        first_seat_from(&state.players, sb_idx, |p| p.can_act())
    } else {
        next_seat_matching(&state.players, bb_idx, |p| p.can_act())
    };

    match first_actor {
        Some(idx) if has_actionable_betting(state) => {
            state.current_idx = idx;
        }
        _ => {
            // Everyone all-in from blinds: run out board to showdown immediately
            run_out_to_showdown(state);
            if !state.single_hand_mode && !state.is_over {
                start_next_hand(state);
            } else {
                finalize_match(state);
            }
        }
    }
}

/// True if at least two players are in hand and betting can still occur
/// (either >= 2 players can act, or 1 player can act and faces an unpaid bet).
fn has_actionable_betting(state: &HoldemState) -> bool {
    if state.in_hand_count() <= 1 {
        return false;
    }
    let can_act_cnt = state.players.iter().filter(|p| p.can_act()).count();
    if can_act_cnt >= 2 {
        return true;
    }
    if can_act_cnt == 1 {
        return state
            .players
            .iter()
            .any(|p| p.can_act() && p.street_bet < state.current_bet);
    }
    false
}

fn street_betting_complete(state: &HoldemState) -> bool {
    if state.in_hand_count() <= 1 {
        return true;
    }
    let mut can_act_cnt = 0usize;
    let mut needs_decision = false;
    for p in &state.players {
        if p.can_act() {
            can_act_cnt += 1;
            if !p.acted_this_street || p.street_bet < state.current_bet {
                needs_decision = true;
            }
        }
    }
    if can_act_cnt == 0 {
        return true;
    }
    if can_act_cnt == 1 {
        // Only one non-all-in player left: done as soon as they have matched current_bet
        return !state
            .players
            .iter()
            .any(|p| p.can_act() && p.street_bet < state.current_bet);
    }
    !needs_decision
}

pub fn apply_move(state: &mut HoldemState, mv: HoldemMove) -> Result<MoveSummary, RuleError> {
    if state.is_over {
        return Err(RuleError::new("Match is already over"));
    }
    let idx = state.current_idx;
    if !state.players[idx].can_act() {
        return Err(RuleError::new("Current seat cannot act"));
    }

    let pot_before = state.pot.max(1);
    let actor_name = state.players[idx].id.clone();
    let description: String;

    match mv {
        HoldemMove::Fold => {
            state.players[idx].folded = true;
            state.players[idx].acted_this_street = true;
            state.players[idx].last_acted_full_bet = state.last_full_raise_bet;
            state.action_history.push(ActionRecord {
                seat: idx as u8,
                street: state.street as u8,
                kind: 0,
                size_ratio_q100: 0,
            });
            description = format!("{actor_name} folds");
        }
        HoldemMove::CheckCall => {
            let need = state.current_bet.saturating_sub(state.players[idx].street_bet);
            let paid = need.min(state.players[idx].chips);
            state.players[idx].chips -= paid;
            state.players[idx].street_bet += paid;
            state.players[idx].total_committed += paid;
            if state.players[idx].chips == 0 {
                state.players[idx].all_in = true;
            }
            state.players[idx].acted_this_street = true;
            state.players[idx].last_acted_full_bet = state.last_full_raise_bet;
            state.pot += paid;

            let ratio = ((paid as f32 / pot_before as f32).min(4.0) * 100.0) as u16;
            state.action_history.push(ActionRecord {
                seat: idx as u8,
                street: state.street as u8,
                kind: if state.players[idx].all_in && paid > 0 { 3 } else { 1 },
                size_ratio_q100: ratio,
            });
            description = if paid == 0 {
                format!("{actor_name} checks")
            } else if state.players[idx].all_in {
                format!("{actor_name} calls {paid} (ALL-IN)")
            } else {
                format!("{actor_name} calls {paid}")
            };
        }
        HoldemMove::RaiseTo(target_raw) => {
            if !state.can_raise(idx) {
                return Err(RuleError::new("Raising is not allowed in this situation"));
            }
            let max_total = state.max_raise_to(idx);
            let min_total = state.min_raise_to(idx);
            let target = target_raw.min(max_total);
            if target <= state.current_bet {
                return Err(RuleError::new(format!(
                    "Raise target ({target}) must exceed current bet ({})",
                    state.current_bet
                )));
            }
            if target < min_total && target < max_total {
                return Err(RuleError::new(format!(
                    "Minimum raise is to {min_total} (or all-in {max_total})"
                )));
            }

            let added = target - state.players[idx].street_bet;
            let prev_bet = state.current_bet;
            let raise_increment = target - prev_bet;
            let is_full_raise = prev_bet == 0 || raise_increment >= state.min_raise;

            state.players[idx].chips -= added;
            state.players[idx].street_bet = target;
            state.players[idx].total_committed += added;
            if state.players[idx].chips == 0 {
                state.players[idx].all_in = true;
            }
            state.pot += added;
            state.current_bet = target;
            state.num_raises_this_street = state.num_raises_this_street.saturating_add(1);

            if is_full_raise {
                state.min_raise = state.min_raise.max(raise_increment);
                state.last_full_raise_bet = target;
            }
            state.players[idx].acted_this_street = true;
            state.players[idx].last_acted_full_bet = state.last_full_raise_bet;

            let ratio = ((added as f32 / pot_before as f32).min(4.0) * 100.0) as u16;
            state.action_history.push(ActionRecord {
                seat: idx as u8,
                street: state.street as u8,
                kind: if state.players[idx].all_in { 3 } else { 2 },
                size_ratio_q100: ratio,
            });
            description = if state.players[idx].all_in {
                format!("{actor_name} goes ALL-IN to {target}")
            } else if prev_bet == 0 {
                format!("{actor_name} bets {target}")
            } else {
                format!("{actor_name} raises to {target}")
            };
        }
    }

    // Advance hand state
    let mut hand_finished = false;
    let mut hand_summary = None;

    if state.in_hand_count() <= 1 {
        let sum = settle_uncontested(state);
        hand_finished = true;
        hand_summary = Some(sum);
    } else if street_betting_complete(state) {
        if let Some(next_st) = state.street.next() {
            advance_street(state, next_st);
            if !has_actionable_betting(state) {
                let sum = run_out_to_showdown(state);
                hand_finished = true;
                hand_summary = Some(sum);
            }
        } else {
            let sum = settle_showdown(state);
            hand_finished = true;
            hand_summary = Some(sum);
        }
    } else if let Some(next_actor) = next_seat_matching(&state.players, idx, |p| p.can_act()) {
        state.current_idx = next_actor;
    } else {
        let sum = run_out_to_showdown(state);
        hand_finished = true;
        hand_summary = Some(sum);
    }

    if hand_finished {
        if state.single_hand_mode {
            finalize_match(state);
        } else {
            start_next_hand(state);
        }
    }

    Ok(MoveSummary {
        actor_idx: idx,
        description,
        hand_finished,
        hand_summary,
        match_finished: state.is_over,
    })
}

fn advance_street(state: &mut HoldemState, next_st: Street) {
    state.street = next_st;
    match next_st {
        Street::Flop => {
            for _ in 0..3 {
                if let Some(c) = state.deck.pop() {
                    state.board.push(c);
                }
            }
        }
        Street::Turn | Street::River => {
            if let Some(c) = state.deck.pop() {
                state.board.push(c);
            }
        }
        Street::Preflop => {}
    }

    state.current_bet = 0;
    state.last_full_raise_bet = 0;
    state.min_raise = state.big_blind;
    state.num_raises_this_street = 0;
    for p in &mut state.players {
        p.street_bet = 0;
        p.acted_this_street = false;
        p.last_acted_full_bet = 0;
    }

    // Postflop first actor: first active seat clockwise left of BTN
    // (In 2P HU where BTN == SB, left of BTN is BB!)
    if let Some(first) = next_seat_matching(&state.players, state.button_idx, |p| p.can_act()) {
        state.current_idx = first;
    }
}

fn run_out_to_showdown(state: &mut HoldemState) -> LastHandSummary {
    while state.board.len() < 5 {
        if let Some(c) = state.deck.pop() {
            state.board.push(c);
        } else {
            break;
        }
    }
    state.street = Street::River;
    settle_showdown(state)
}

/// Compute exact main pot + side pots from `total_committed` across all players.
pub fn compute_side_pots(players: &[PlayerSeat]) -> Vec<SidePot> {
    let mut levels: Vec<u32> = players
        .iter()
        .map(|p| p.total_committed)
        .filter(|&c| c > 0)
        .collect();
    levels.sort_unstable();
    levels.dedup();

    let mut pots: Vec<SidePot> = Vec::new();
    let mut prev = 0u32;
    for lvl in levels {
        let mut slice_amount = 0u32;
        let mut eligible = Vec::new();
        for (i, p) in players.iter().enumerate() {
            if p.total_committed > prev {
                slice_amount += p.total_committed.min(lvl) - prev;
            }
            if p.in_hand() && p.total_committed >= lvl {
                eligible.push(i);
            }
        }
        if slice_amount == 0 {
            prev = lvl;
            continue;
        }
        if eligible.is_empty() {
            // Only happens if the highest bettor disconnected/folded after committing;
            // roll dead money into the previous eligible pot so chips are always conserved.
            if let Some(last) = pots.last_mut() {
                last.amount += slice_amount;
            } else {
                let fallback: Vec<usize> = players
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| p.in_hand().then_some(i))
                    .collect();
                pots.push(SidePot {
                    amount: slice_amount,
                    eligible_seats: fallback,
                });
            }
        } else if let Some(last) = pots.last_mut()
            && last.eligible_seats == eligible
        {
            last.amount += slice_amount;
        } else {
            pots.push(SidePot {
                amount: slice_amount,
                eligible_seats: eligible,
            });
        }
        prev = lvl;
    }
    pots
}

fn settle_uncontested(state: &mut HoldemState) -> LastHandSummary {
    let winner_idx = state
        .players
        .iter()
        .position(|p| p.in_hand())
        .unwrap_or(0);
    let pot = state.pot;
    state.players[winner_idx].chips += pot;
    let wname = state.players[winner_idx].id.clone();

    let summary = LastHandSummary {
        hand_num: state.hand_num,
        board: state.board.clone(),
        showdown_cards: Vec::new(),
        payouts: vec![(winner_idx, pot)],
        summary_text: format!("Hand #{}: {wname} wins {pot} chips (all others folded)", state.hand_num),
    };
    state.last_hand = Some(summary.clone());
    summary
}

fn settle_showdown(state: &mut HoldemState) -> LastHandSummary {
    let pots = compute_side_pots(&state.players);
    let n = state.players.len();
    let mut scores = vec![0u32; n];
    let mut showdown_cards = Vec::new();

    for (i, p) in state.players.iter().enumerate() {
        if p.in_hand() {
            let sc = evaluate_7(p.hole, &state.board);
            scores[i] = sc;
            showdown_cards.push((i, p.hole, hand_category_name(sc).to_string()));
        }
    }

    let mut total_won = vec![0u32; n];
    for pot in pots {
        if pot.eligible_seats.is_empty() || pot.amount == 0 {
            continue;
        }
        let best_score = pot
            .eligible_seats
            .iter()
            .map(|&s| scores[s])
            .max()
            .unwrap_or(0);
        let mut pot_winners: Vec<usize> = pot
            .eligible_seats
            .iter()
            .copied()
            .filter(|&s| scores[s] == best_score)
            .collect();

        // Sort winners clockwise starting immediately left of button for odd-chip assignment
        pot_winners.sort_by_key(|&s| (s + n - ((state.button_idx + 1) % n)) % n);

        let share = pot.amount / (pot_winners.len() as u32);
        let mut rem = pot.amount % (pot_winners.len() as u32);
        for &w in &pot_winners {
            let bonus = if rem > 0 {
                rem -= 1;
                1
            } else {
                0
            };
            total_won[w] += share + bonus;
        }
    }

    let mut payouts = Vec::new();
    let mut parts = Vec::new();
    for (i, &won) in total_won.iter().enumerate() {
        if won > 0 {
            state.players[i].chips += won;
            payouts.push((i, won));
            parts.push(format!(
                "{} (+{}, {})",
                state.players[i].id,
                won,
                hand_category_name(scores[i])
            ));
        }
    }

    let board_str: String = state
        .board
        .iter()
        .map(|&c| format_card_pretty(c))
        .collect::<Vec<_>>()
        .join(" ");
    let summary = LastHandSummary {
        hand_num: state.hand_num,
        board: state.board.clone(),
        showdown_cards,
        payouts,
        summary_text: format!(
            "Hand #{} Showdown [{}]: {}",
            state.hand_num,
            board_str,
            parts.join(", ")
        ),
    };
    state.last_hand = Some(summary.clone());
    summary
}

pub fn finalize_match(state: &mut HoldemState) {
    state.is_over = true;
    let max_chips = state.players.iter().map(|p| p.chips).max().unwrap_or(0);
    state.winners = state
        .players
        .iter()
        .filter(|p| p.chips == max_chips)
        .map(|p| p.id.clone())
        .collect();
}

pub fn remove_player_from_state(state: &mut HoldemState, player_id: &str) -> bool {
    let Some(idx) = state.player_idx(player_id) else {
        return false;
    };
    if state.is_over {
        return true;
    }
    let was_current = state.current_idx == idx && state.players[idx].can_act();
    state.players[idx].folded = true;
    state.players[idx].eliminated = true;
    state.players[idx].chips = 0;

    if state.in_hand_count() <= 1 {
        settle_uncontested(state);
        if state.single_hand_mode {
            finalize_match(state);
        } else {
            start_next_hand(state);
        }
    } else if was_current {
        if street_betting_complete(state) {
            if let Some(next_st) = state.street.next() {
                advance_street(state, next_st);
                if !has_actionable_betting(state) {
                    run_out_to_showdown(state);
                    if state.single_hand_mode {
                        finalize_match(state);
                    } else {
                        start_next_hand(state);
                    }
                }
            } else {
                settle_showdown(state);
                if state.single_hand_mode {
                    finalize_match(state);
                } else {
                    start_next_hand(state);
                }
            }
        } else if let Some(next_actor) = next_seat_matching(&state.players, idx, |p| p.can_act()) {
            state.current_idx = next_actor;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::make_card;

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("P{i}")).collect()
    }

    #[test]
    fn heads_up_blind_and_turn_order() {
        let mut st = create_initial_state(&names(2), 1000, 5, 0, false, 42);
        // In 2P Heads-Up: BTN == SB acts first preflop
        assert_eq!(st.sb_idx, st.button_idx);
        assert_ne!(st.bb_idx, st.sb_idx);
        assert_eq!(st.current_idx, st.sb_idx);
        assert_eq!(st.pot, 15);

        // SB calls, BB checks -> Flop -> BB acts first postflop
        apply_move(&mut st, HoldemMove::CheckCall).unwrap();
        assert_eq!(st.current_idx, st.bb_idx);
        apply_move(&mut st, HoldemMove::CheckCall).unwrap();
        assert_eq!(st.street, Street::Flop);
        assert_eq!(st.board.len(), 3);
        assert_eq!(st.current_idx, st.bb_idx);
    }

    #[test]
    fn ten_player_chip_conservation_across_full_hands() {
        let mut st = create_initial_state(&names(10), 500, 5, 10, false, 99);
        let initial_total: u32 = st.players.iter().map(|p| p.chips).sum::<u32>() + st.pot;
        assert_eq!(initial_total, 5000);

        let mut steps = 0;
        while !st.is_over && steps < 2000 {
            let cur = st.current_idx;
            let mv = if steps % 7 == 0 && st.can_raise(cur) {
                HoldemMove::RaiseTo(st.min_raise_to(cur))
            } else if steps % 5 == 0 && st.to_call(cur) > 0 {
                HoldemMove::Fold
            } else {
                HoldemMove::CheckCall
            };
            apply_move(&mut st, mv).unwrap();
            let total = st.players.iter().map(|p| p.chips).sum::<u32>()
                + if st.is_over { 0 } else { st.pot };
            assert_eq!(total, 5000, "chips must always be conserved (step {steps})");
            steps += 1;
        }
        assert!(st.is_over);
    }

    #[test]
    fn side_pots_three_way_all_in_exact_split() {
        let mut st = create_initial_state(&names(3), 1000, 5, 0, true, 1);
        // Set up exact board & stacks:
        // P0 committed 100 (best hand: Royal Flush), P1 committed 300 (Flush), P2 committed 300 (High Card)
        st.board = vec![
            make_card(12, 3), // As
            make_card(11, 3), // Ks
            make_card(10, 3), // Qs
            make_card(0, 0),  // 2c
            make_card(1, 1),  // 3d
        ];
        st.players[0].hole = [make_card(9, 3), make_card(8, 3)]; // Js Ts -> Royal Flush
        st.players[1].hole = [make_card(7, 3), make_card(6, 3)]; // 9s 8s -> Flush
        st.players[2].hole = [make_card(5, 0), make_card(4, 1)]; // 7c 6d -> High Card

        st.players[0].chips = 0;
        st.players[0].total_committed = 100;
        st.players[1].chips = 700;
        st.players[1].total_committed = 300;
        st.players[2].chips = 700;
        st.players[2].total_committed = 300;
        st.pot = 700;

        settle_showdown(&mut st);
        // Main pot = 3 * 100 = 300 -> P0; Side pot = 2 * 200 = 400 -> P1
        assert_eq!(st.players[0].chips, 300);
        assert_eq!(st.players[1].chips, 1100);
        assert_eq!(st.players[2].chips, 700);
    }

    #[test]
    fn incomplete_all_in_does_not_reopen_raise() {
        let mut st = create_initial_state(&names(3), 200, 5, 0, true, 7);
        // Force predictable positions: BTN=0, SB=1, BB=2, UTG=0
        st.button_idx = 0;
        st.sb_idx = 1;
        st.bb_idx = 2;
        st.current_idx = 0;
        for p in &mut st.players {
            p.chips = 200;
            p.street_bet = 0;
            p.total_committed = 0;
            p.acted_this_street = false;
            p.last_acted_full_bet = 0;
            p.folded = false;
            p.all_in = false;
        }
        // P1 has short stack of 35 total
        st.players[1].chips = 35;
        st.pot = 0;
        st.current_bet = 10;
        st.last_full_raise_bet = 10;
        st.min_raise = 10;

        // P0 raises to 30 (increment = 20 -> min_raise becomes 20)
        apply_move(&mut st, HoldemMove::RaiseTo(30)).unwrap();
        assert_eq!(st.min_raise, 20);
        // P1 goes all-in to 35 (increment = 5 < 20 -> incomplete raise)
        apply_move(&mut st, HoldemMove::RaiseTo(35)).unwrap();
        assert_eq!(st.current_bet, 35);
        assert_eq!(st.last_full_raise_bet, 30);
        // P2 calls 35 -> action returns to P0
        apply_move(&mut st, HoldemMove::CheckCall).unwrap();
        assert_eq!(st.current_idx, 0);
        // P0 already acted at full-raise bet 30, so P0 CANNOT re-raise (only call 5 or fold)!
        assert!(!st.can_raise(0));
        assert!(apply_move(&mut st, HoldemMove::RaiseTo(80)).is_err());
        apply_move(&mut st, HoldemMove::CheckCall).unwrap();
        assert_eq!(st.street, Street::Flop);
    }
}
