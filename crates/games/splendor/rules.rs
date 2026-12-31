//! Pure, JSON-free Splendor rules and legal move generator (single source of truth).
//!
//! Shared identically by both online matches (`SplendorMatch`) and high-throughput
//! RL self-play / Determinized MCTS rollouts (`splendor::ai`).

use boardgame_engine::RuleError;
use crate::ai::{
    ACTION_BUY_BOARD_START, ACTION_BUY_RESERVED_START, ACTION_CHOOSE_NOBLE_START, ACTION_DIM,
    ACTION_DISCARD_COLOR_START, ACTION_DISCARD_GOLD, ACTION_PASS, ACTION_RESERVE_BLIND_START,
    ACTION_RESERVE_BOARD_START, ACTION_TAKE_1_START, ACTION_TAKE_2_DIFF_START,
    ACTION_TAKE_2_SAME_START, ACTION_TAKE_3_DIFF_START, pair_to_offset, triple_to_offset,
};
use crate::models::{
    COLOR_NAMES, Card, InlineVec, MAX_BOARD_SLOTS, MAX_NOBLES_BOARD, MAX_RESERVED, MAX_TOKENS,
    MIN_BANK_FOR_TAKE_TWO, NUM_COLORS, NUM_TIERS, Noble, ReservedCard, SplendorMove, SplendorState,
    TurnPhase, can_afford, compute_payment,
};

/// Lightweight summary of a validated move, used by `SplendorMatch` to emit `DomainEvent`s
/// without adding any string/heap overhead to the zero-JSON RL/MCTS hot path.
#[derive(Debug, Clone)]
pub(crate) struct MoveOutcome {
    pub action: ActionSummary,
    pub entered_discard: bool,
    pub claimed_noble: Option<Noble>,
    pub entered_choose_noble: bool,
    pub triggered_final_round: bool,
    pub ended_game: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum ActionSummary {
    TakeGems([u32; NUM_COLORS]),
    Reserve {
        card: Card,
        slot: Option<usize>, // None = blind draw from deck
        got_gold: bool,
        at_cap: bool,
    },
    BuyBoard(Card),
    BuyReserved(Card),
    Pass,
    Discard {
        gems: [u32; NUM_COLORS],
        gold: u32,
    },
    ChooseNoble(Noble),
}

impl SplendorState {
    /// Validate and atomically execute `mv` for the current active player.
    pub(crate) fn apply_move(&mut self, mv: &SplendorMove) -> Result<MoveOutcome, RuleError> {
        if self.is_over {
            return Err(RuleError::new("Game is already over"));
        }
        let pidx = self.current_idx;
        if pidx >= self.players.len() {
            return Err(RuleError::new("No active player"));
        }

        // Sub-phase gate
        match (self.phase, mv) {
            (TurnPhase::DiscardGems, SplendorMove::Discard { gems, gold }) => {
                return self.exec_discard(pidx, *gems, *gold);
            }
            (TurnPhase::DiscardGems, _) => {
                let excess = self.players[pidx].total_tokens().saturating_sub(MAX_TOKENS);
                return Err(RuleError::new(format!(
                    "You must discard {excess} gem(s) first (use: discard <colors...>)"
                )));
            }
            (TurnPhase::ChooseNoble, SplendorMove::ChooseNoble { index }) => {
                return self.exec_choose_noble(pidx, *index);
            }
            (TurnPhase::ChooseNoble, _) => {
                let choices: Vec<String> =
                    self.eligible_nobles.iter().map(|i| (i + 1).to_string()).collect();
                return Err(RuleError::new(format!(
                    "You must choose a visiting noble first (use: noble <{}>)",
                    choices.join(", ")
                )));
            }
            (TurnPhase::Main, _) => {}
        }

        let action = match *mv {
            SplendorMove::TakeGems(delta) => self.exec_take_gems(pidx, delta)?,
            SplendorMove::ReserveBoard { tier, slot } => self.exec_reserve(pidx, tier, Some(slot))?,
            SplendorMove::ReserveBlind { tier } => self.exec_reserve(pidx, tier, None)?,
            SplendorMove::BuyBoard { tier, slot } => self.exec_buy_board(pidx, tier, slot)?,
            SplendorMove::BuyReserved { index } => self.exec_buy_reserved(pidx, index)?,
            SplendorMove::Pass => {
                let (triggered_final_round, ended_game) = self.advance_turn();
                return Ok(MoveOutcome {
                    action: ActionSummary::Pass,
                    entered_discard: false,
                    claimed_noble: None,
                    entered_choose_noble: false,
                    triggered_final_round,
                    ended_game,
                });
            }
            SplendorMove::Discard { .. } | SplendorMove::ChooseNoble { .. } => {
                return Err(RuleError::new("Action not valid in MAIN phase"));
            }
        };

        let mut outcome = MoveOutcome {
            action,
            entered_discard: false,
            claimed_noble: None,
            entered_choose_noble: false,
            triggered_final_round: false,
            ended_game: false,
        };

        if self.players[pidx].total_tokens() > MAX_TOKENS {
            self.phase = TurnPhase::DiscardGems;
            outcome.entered_discard = true;
            return Ok(outcome);
        }

        self.finish_turn(pidx, &mut outcome);
        Ok(outcome)
    }

    fn exec_take_gems(
        &mut self,
        pidx: usize,
        delta: [u32; NUM_COLORS],
    ) -> Result<ActionSummary, RuleError> {
        let total: u32 = delta.iter().sum();
        if total == 0 {
            return Err(RuleError::new(
                "Specify gem colors to take (e.g. take r u g, or take r r)",
            ));
        }
        let held = self.players[pidx].total_tokens();
        let cap_space = MAX_TOKENS.saturating_sub(held);
        if cap_space == 0 {
            return Err(RuleError::new(format!(
                "Cannot take gems: you already hold {held}/{MAX_TOKENS} tokens. Buy or reserve a card instead."
            )));
        }
        if total > cap_space {
            return Err(RuleError::new(format!(
                "Cannot exceed {MAX_TOKENS} tokens (you hold {held}/{MAX_TOKENS}, taking {total} would make {}; at most {cap_space} allowed).",
                held + total
            )));
        }

        let max_single = *delta.iter().max().unwrap();
        let distinct = delta.iter().filter(|&&c| c > 0).count();

        if max_single == 2 && distinct == 1 {
            let c = delta.iter().position(|&v| v == 2).unwrap();
            if self.bank_gems[c] < MIN_BANK_FOR_TAKE_TWO {
                return Err(RuleError::new(format!(
                    "Need at least {MIN_BANK_FOR_TAKE_TWO} {} gems in bank to take 2 (currently {})",
                    COLOR_NAMES[c], self.bank_gems[c]
                )));
            }
        } else if max_single == 1 && total <= 3 {
            let avail_piles = self.bank_gems.iter().filter(|&&cnt| cnt > 0).count();
            let required = avail_piles.min(3).min(cap_space as usize);
            if required == 0 {
                return Err(RuleError::new("No regular gems remain in the bank"));
            }
            if distinct != required {
                return Err(RuleError::new(format!(
                    "Must take {required} different gem color(s) (bank piles: {avail_piles}, token space left: {cap_space})"
                )));
            }
            for c in 0..NUM_COLORS {
                if delta[c] > self.bank_gems[c] as u32 {
                    return Err(RuleError::new(format!(
                        "No {} gems left in bank",
                        COLOR_NAMES[c]
                    )));
                }
            }
        } else {
            return Err(RuleError::new(
                "Cannot mix duplicate and distinct colors (take 2 identical or up to 3 different)",
            ));
        }

        for c in 0..NUM_COLORS {
            self.bank_gems[c] -= delta[c] as u8;
            self.players[pidx].gems[c] += delta[c] as u8;
        }
        Ok(ActionSummary::TakeGems(delta))
    }

    fn exec_reserve(
        &mut self,
        pidx: usize,
        tier_idx: usize,
        slot_idx: Option<usize>,
    ) -> Result<ActionSummary, RuleError> {
        if self.players[pidx].reserved.len() >= MAX_RESERVED {
            return Err(RuleError::new(format!(
                "You already have {MAX_RESERVED} reserved cards"
            )));
        }
        if tier_idx >= 3 {
            return Err(RuleError::new("Tier must be 1, 2, or 3"));
        }

        let card = match slot_idx {
            None => self.decks[tier_idx].pop().ok_or_else(|| {
                RuleError::new(format!(
                    "Tier {} deck is empty; cannot blind-reserve",
                    tier_idx + 1
                ))
            })?,
            Some(slot) => {
                let row_len = self.board[tier_idx].len();
                if slot >= row_len {
                    return Err(RuleError::new(format!(
                        "Slot must be between 1 and {row_len} for Tier {}",
                        tier_idx + 1
                    )));
                }
                let card = self.board[tier_idx][slot];
                self.replenish_slot(tier_idx, slot);
                card
            }
        };

        let at_cap = self.players[pidx].total_tokens() >= MAX_TOKENS;
        let got_gold = self.bank_gold > 0 && !at_cap;
        self.players[pidx].reserved.push(ReservedCard {
            card,
            blind: slot_idx.is_none(),
        });
        if got_gold {
            self.bank_gold -= 1;
            self.players[pidx].gold += 1;
        }
        Ok(ActionSummary::Reserve {
            card,
            slot: slot_idx,
            got_gold,
            at_cap,
        })
    }

    fn exec_buy_board(
        &mut self,
        pidx: usize,
        tier_idx: usize,
        slot_idx: usize,
    ) -> Result<ActionSummary, RuleError> {
        if tier_idx >= 3 {
            return Err(RuleError::new("Tier must be 1, 2, or 3"));
        }
        let row_len = self.board[tier_idx].len();
        if slot_idx >= row_len {
            return Err(RuleError::new(format!(
                "Slot must be between 1 and {row_len} for Tier {}",
                tier_idx + 1
            )));
        }
        let card = self.board[tier_idx][slot_idx];
        let (paid_gems, paid_gold) = compute_payment(&self.players[pidx], &card)?;
        self.apply_purchase(pidx, card, paid_gems, paid_gold);
        self.replenish_slot(tier_idx, slot_idx);
        Ok(ActionSummary::BuyBoard(card))
    }

    fn exec_buy_reserved(
        &mut self,
        pidx: usize,
        res_idx: usize,
    ) -> Result<ActionSummary, RuleError> {
        let res_len = self.players[pidx].reserved.len();
        if res_len == 0 {
            return Err(RuleError::new("You have no reserved cards to redeem"));
        }
        if res_idx >= res_len {
            return Err(RuleError::new(format!(
                "Reserved index must be between 1 and {res_len}"
            )));
        }
        let card = self.players[pidx].reserved[res_idx].card;
        let (paid_gems, paid_gold) = compute_payment(&self.players[pidx], &card)?;
        self.players[pidx].reserved.remove(res_idx);
        self.apply_purchase(pidx, card, paid_gems, paid_gold);
        Ok(ActionSummary::BuyReserved(card))
    }

    fn exec_discard(
        &mut self,
        pidx: usize,
        gems: [u32; NUM_COLORS],
        gold: u32,
    ) -> Result<MoveOutcome, RuleError> {
        let count = gems.iter().sum::<u32>() + gold;
        if count == 0 {
            return Err(RuleError::new("Specify gem color(s) to discard"));
        }
        let excess = self.players[pidx].total_tokens().saturating_sub(MAX_TOKENS);
        if count > excess {
            return Err(RuleError::new(format!(
                "You only need to discard {excess} gem(s), got {count}"
            )));
        }
        for c in 0..NUM_COLORS {
            if gems[c] > self.players[pidx].gems[c] as u32 {
                return Err(RuleError::new(format!(
                    "You do not have {} {} gem(s) to discard",
                    gems[c], COLOR_NAMES[c]
                )));
            }
        }
        if gold > self.players[pidx].gold as u32 {
            return Err(RuleError::new(format!(
                "You do not have {gold} gold gem(s) to discard"
            )));
        }

        for c in 0..NUM_COLORS {
            self.players[pidx].gems[c] -= gems[c] as u8;
            self.bank_gems[c] += gems[c] as u8;
        }
        self.players[pidx].gold -= gold as u8;
        self.bank_gold += gold as u8;

        let mut outcome = MoveOutcome {
            action: ActionSummary::Discard { gems, gold },
            entered_discard: false,
            claimed_noble: None,
            entered_choose_noble: false,
            triggered_final_round: false,
            ended_game: false,
        };
        if self.players[pidx].total_tokens() <= MAX_TOKENS {
            self.phase = TurnPhase::Main;
            self.finish_turn(pidx, &mut outcome);
        }
        Ok(outcome)
    }

    fn exec_choose_noble(
        &mut self,
        pidx: usize,
        noble_idx: usize,
    ) -> Result<MoveOutcome, RuleError> {
        if noble_idx >= self.nobles.len() || !self.eligible_nobles.contains(&(noble_idx as u8)) {
            let valid: Vec<String> =
                self.eligible_nobles.iter().map(|&i| (i as usize + 1).to_string()).collect();
            return Err(RuleError::new(format!(
                "Noble #{} is not eligible (choose from: {})",
                noble_idx + 1,
                valid.join(", ")
            )));
        }
        let noble = self.nobles.remove(noble_idx);
        self.players[pidx].score += noble.points;
        self.players[pidx].nobles_count += 1;
        self.phase = TurnPhase::Main;
        self.eligible_nobles.clear();

        let (triggered_final_round, ended_game) = self.advance_turn();
        Ok(MoveOutcome {
            action: ActionSummary::ChooseNoble(noble),
            entered_discard: false,
            claimed_noble: None,
            entered_choose_noble: false,
            triggered_final_round,
            ended_game,
        })
    }

    #[inline]
    fn replenish_slot(&mut self, tier_idx: usize, slot_idx: usize) {
        if let Some(rep) = self.decks[tier_idx].pop() {
            self.board[tier_idx][slot_idx] = rep;
        } else {
            self.board[tier_idx].remove(slot_idx);
        }
    }

    #[inline]
    fn apply_purchase(
        &mut self,
        pidx: usize,
        card: Card,
        paid_gems: [u8; NUM_COLORS],
        paid_gold: u8,
    ) {
        let p = &mut self.players[pidx];
        for c in 0..NUM_COLORS {
            p.gems[c] -= paid_gems[c];
            self.bank_gems[c] += paid_gems[c];
        }
        p.gold -= paid_gold;
        self.bank_gold += paid_gold;
        p.bonuses[card.bonus as usize] += 1;
        p.score += card.points;
        p.purchased_count += 1;
    }

    fn finish_turn(&mut self, pidx: usize, outcome: &mut MoveOutcome) {
        let bonuses = self.players[pidx].bonuses;
        let mut eligible: InlineVec<u8, MAX_NOBLES_BOARD> = InlineVec::new();
        for (idx, n) in self.nobles.iter().enumerate() {
            if (0..NUM_COLORS).all(|c| bonuses[c] >= n.cost[c]) {
                eligible.push(idx as u8);
            }
        }

        if eligible.len() == 1 {
            let noble = self.nobles.remove(eligible[0] as usize);
            self.players[pidx].score += noble.points;
            self.players[pidx].nobles_count += 1;
            outcome.claimed_noble = Some(noble);
        } else if eligible.len() > 1 {
            self.phase = TurnPhase::ChooseNoble;
            self.eligible_nobles = eligible;
            outcome.entered_choose_noble = true;
            return;
        }

        let (final_trig, ended) = self.advance_turn();
        outcome.triggered_final_round = final_trig;
        outcome.ended_game = ended;
    }

    fn advance_turn(&mut self) -> (bool, bool) {
        let was_final = self.final_round;
        if !self.final_round
            && self.players.iter().any(|p| p.score as u32 >= self.winning_score)
        {
            self.final_round = true;
        }
        let triggered_final = self.final_round && !was_final;

        let next_idx = (self.current_idx + 1) % self.players.len();
        if next_idx == 0 {
            if self.final_round {
                self.is_over = true;
                return (triggered_final, true);
            }
            self.round_num += 1;
        }
        self.current_idx = next_idx;
        (triggered_final, false)
    }

    /// Compute the 72-dim legal action mask for `player_idx` under color bijection `perm`.
    pub fn legal_mask_with_perm(
        &self,
        player_idx: usize,
        perm: &[usize; NUM_COLORS],
    ) -> [bool; ACTION_DIM] {
        let mut mask = [false; ACTION_DIM];
        if self.is_over || self.current_idx != player_idx {
            return mask;
        }
        let Some(player) = self.players.get(player_idx) else {
            return mask;
        };

        match self.phase {
            TurnPhase::DiscardGems => {
                for c in 0..NUM_COLORS {
                    if player.gems[c] > 0 {
                        mask[ACTION_DISCARD_COLOR_START + perm[c]] = true;
                    }
                }
                if player.gold > 0 {
                    mask[ACTION_DISCARD_GOLD] = true;
                }
                return mask;
            }
            TurnPhase::ChooseNoble => {
                for &idx_u8 in &self.eligible_nobles {
                    let idx = idx_u8 as usize;
                    if idx < MAX_NOBLES_BOARD && idx < self.nobles.len() {
                        mask[ACTION_CHOOSE_NOBLE_START + idx] = true;
                    }
                }
                return mask;
            }
            TurnPhase::Main => {}
        }

        let mut any = false;

        // 1. Buy board cards (0..12)
        for tier in 0..NUM_TIERS {
            for (slot, card) in self.board[tier].iter().enumerate().take(MAX_BOARD_SLOTS) {
                if can_afford(player, card) {
                    mask[ACTION_BUY_BOARD_START + tier * MAX_BOARD_SLOTS + slot] = true;
                    any = true;
                }
            }
        }

        // 2. Buy reserved cards (12..15)
        for (idx, res) in player.reserved.iter().enumerate().take(MAX_RESERVED) {
            if can_afford(player, &res.card) {
                mask[ACTION_BUY_RESERVED_START + idx] = true;
                any = true;
            }
        }

        // 3. Reserve face-up / blind (15..30)
        if player.reserved.len() < MAX_RESERVED {
            for tier in 0..NUM_TIERS {
                for slot in 0..self.board[tier].len().min(MAX_BOARD_SLOTS) {
                    mask[ACTION_RESERVE_BOARD_START + tier * MAX_BOARD_SLOTS + slot] = true;
                    any = true;
                }
                if !self.decks[tier].is_empty() {
                    mask[ACTION_RESERVE_BLIND_START + tier] = true;
                    any = true;
                }
            }
        }

        // 4. Take 2 identical gems (30..35)
        let cap_space = MAX_TOKENS.saturating_sub(player.total_tokens()) as usize;
        if cap_space >= 2 {
            for c in 0..NUM_COLORS {
                if self.bank_gems[c] >= MIN_BANK_FOR_TAKE_TWO {
                    mask[ACTION_TAKE_2_SAME_START + perm[c]] = true;
                    any = true;
                }
            }
        }

        // 5. Take distinct gems (35..60) — stack-allocated, zero heap allocations
        let mut avail = [0usize; NUM_COLORS];
        let mut avail_len = 0usize;
        for (c, &cnt) in self.bank_gems.iter().enumerate() {
            if cnt > 0 {
                avail[avail_len] = c;
                avail_len += 1;
            }
        }
        let avail = &avail[..avail_len];
        match avail.len().min(3).min(cap_space) {
            3 => {
                for i in 0..avail.len() {
                    for j in (i + 1)..avail.len() {
                        for k in (j + 1)..avail.len() {
                            let off = triple_to_offset(perm[avail[i]], perm[avail[j]], perm[avail[k]]);
                            mask[ACTION_TAKE_3_DIFF_START + off] = true;
                            any = true;
                        }
                    }
                }
            }
            2 => {
                for i in 0..avail.len() {
                    for j in (i + 1)..avail.len() {
                        let off = pair_to_offset(perm[avail[i]], perm[avail[j]]);
                        mask[ACTION_TAKE_2_DIFF_START + off] = true;
                        any = true;
                    }
                }
            }
            1 => {
                for &c in avail {
                    mask[ACTION_TAKE_1_START + perm[c]] = true;
                    any = true;
                }
            }
            _ => {}
        }

        // 6. Pass (60) only if no other main action is legal
        if !any {
            mask[ACTION_PASS] = true;
        }
        mask
    }
}
