//! Official Splendor (2-4 players) rules engine with embedded card data,
//! sub-phases (DISCARD_GEMS, CHOOSE_NOBLE), and viewer-specific view cropping.

pub mod ai;
pub mod models;

use std::collections::{BTreeMap, HashMap, HashSet};

use futures::future::BoxFuture;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::base::{DomainEvent, GameFactory, GameMatch, LegalAction, RuleError};
use crate::compute::ComputePool;
pub use models::{
    COLOR_CODES, COLOR_NAMES, Card, DEFAULT_WINNING_SCORE, MAX_RESERVED, MAX_TOKENS, NUM_COLORS,
    Noble, PlayerState, ReservedCard, SplendorState, TurnPhase, parse_gem_color,
};

const EMBEDDED_CARDS_JSON: &str = include_str!("cards.json");

#[derive(Deserialize)]
struct RawCardDef {
    cost: [u32; NUM_COLORS],
    bonus: usize,
    points: u32,
}

#[derive(Deserialize)]
struct RawNobleDef {
    id: String,
    cost: [u32; NUM_COLORS],
    points: u32,
}

#[derive(Deserialize)]
struct RawCardFile {
    nobles: Vec<RawNobleDef>,
    tiers: HashMap<String, Vec<RawCardDef>>,
}

fn load_embedded_cards() -> ([Vec<Card>; 3], Vec<Noble>) {
    let raw: RawCardFile =
        serde_json::from_str(EMBEDDED_CARDS_JSON).expect("embedded cards.json must be valid JSON");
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
    let nobles = raw
        .nobles
        .into_iter()
        .map(|n| Noble {
            id: n.id,
            cost: n.cost,
            points: n.points,
        })
        .collect();
    (decks, nobles)
}

pub struct SplendorFactory;

impl GameFactory for SplendorFactory {
    fn name(&self) -> &'static str {
        "Splendor"
    }

    fn min_players(&self) -> usize {
        2
    }

    fn max_players(&self) -> usize {
        4
    }

    fn default_turn_timeout(&self) -> u64 {
        0 // Unlimited by default
    }

    fn default_config(&self) -> BTreeMap<String, Value> {
        let mut map = BTreeMap::new();
        map.insert("target_score".to_string(), json!(DEFAULT_WINNING_SCORE));
        map
    }

    fn config_help(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        map.insert(
            "target_score".to_string(),
            format!(
                "Points required to trigger the final round (5-30, default: {DEFAULT_WINNING_SCORE})"
            ),
        );
        map
    }

    fn parse_config_option(
        &self,
        key: &str,
        raw_value: &Value,
    ) -> Result<(String, Value), RuleError> {
        let norm = key.trim().to_lowercase();
        if matches!(norm.as_str(), "target_score" | "score" | "points") {
            let val = parse_json_u32(raw_value, "target_score")?;
            if !(5..=30).contains(&val) {
                return Err(RuleError::new("'target_score' must be between 5 and 30"));
            }
            return Ok(("target_score".to_string(), json!(val)));
        }
        Err(RuleError::new(format!(
            "Unknown setting '{key}' (available: turn_timeout, target_score)"
        )))
    }

    fn create_match(
        &self,
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Box<dyn GameMatch>, RuleError> {
        let m = SplendorMatch::setup(player_ids, seed, config)?;
        Ok(Box::new(m))
    }
}

#[derive(Clone)]
pub struct SplendorMatch {
    pub state: SplendorState,
}

impl SplendorMatch {
    pub fn setup(
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Self, RuleError> {
        let num = player_ids.len();
        if !(2..=4).contains(&num) {
            return Err(RuleError::new(format!(
                "Splendor requires 2-4 players, got {num}"
            )));
        }

        let winning_score = config
            .get("target_score")
            .and_then(|v| parse_json_u32(v, "target_score").ok())
            .unwrap_or(DEFAULT_WINNING_SCORE);

        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };

        let mut order = player_ids.to_vec();
        order.shuffle(&mut rng);

        let (mut decks, mut all_nobles) = load_embedded_cards();
        for deck in &mut decks {
            deck.shuffle(&mut rng);
        }
        all_nobles.shuffle(&mut rng);

        let mut board: [Vec<Card>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for tier_idx in 0..3 {
            for _ in 0..4 {
                if let Some(card) = decks[tier_idx].pop() {
                    board[tier_idx].push(card);
                }
            }
        }

        let nobles = all_nobles.into_iter().take(num + 1).collect();
        let gem_per_color = match num {
            2 => 4,
            3 => 5,
            _ => 7,
        };

        let mut players = HashMap::new();
        for pid in &order {
            players.insert(pid.clone(), PlayerState::new(pid.clone()));
        }

        Ok(Self {
            state: SplendorState {
                player_order: order,
                players,
                bank_gems: [gem_per_color; NUM_COLORS],
                bank_gold: 5,
                decks,
                board,
                nobles,
                current_idx: 0,
                round_num: 1,
                winning_score,
                phase: TurnPhase::Main,
                eligible_nobles: Vec::new(),
                final_round: false,
                is_over: false,
                result: None,
            },
        })
    }

    pub fn apply_action_sync(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        if self.state.is_over {
            return Err(RuleError::new("Game is already over"));
        }
        let current = self
            .state
            .current_player_id()
            .ok_or_else(|| RuleError::new("No active player"))?
            .to_string();
        if player_id != current {
            return Err(RuleError::new(format!(
                "It is {current}'s turn, not {player_id}'s"
            )));
        }

        let action_type = action
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_lowercase();

        match self.state.phase {
            TurnPhase::DiscardGems => {
                if action_type != "discard_gems" {
                    let excess = self.state.players[player_id]
                        .total_tokens()
                        .saturating_sub(MAX_TOKENS);
                    return Err(RuleError::new(format!(
                        "You must discard {excess} gem(s) first (use: discard <colors...>)"
                    )));
                }
                self.do_discard_gems(player_id, action)
            }
            TurnPhase::ChooseNoble => {
                if action_type != "choose_noble" {
                    let choices: Vec<String> = self
                        .state
                        .eligible_nobles
                        .iter()
                        .map(|i| (i + 1).to_string())
                        .collect();
                    return Err(RuleError::new(format!(
                        "You must choose a visiting noble first (use: noble <{}>)",
                        choices.join(", ")
                    )));
                }
                self.do_choose_noble(player_id, action)
            }
            TurnPhase::Main => match action_type.as_str() {
                "take_gems" => self.do_take_gems(player_id, action),
                "reserve" => self.do_reserve(player_id, action),
                "buy_board" => self.do_buy_board(player_id, action),
                "buy_reserved" => self.do_buy_reserved(player_id, action),
                "pass" => self.do_pass(player_id),
                _ => Err(RuleError::new(format!("Unknown action '{action_type}'"))),
            },
        }
    }

    // ------------------------------------------------------------------
    // Action handlers (strictly validate BEFORE mutating state)
    // ------------------------------------------------------------------

    fn do_take_gems(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        let raw_colors = action
            .get("colors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                RuleError::new("Specify gem colors to take (e.g. take r u g, or take r r)")
            })?;
        if raw_colors.is_empty() {
            return Err(RuleError::new(
                "Specify gem colors to take (e.g. take r u g, or take r r)",
            ));
        }

        let mut colors = Vec::with_capacity(raw_colors.len());
        for item in raw_colors {
            let s = value_to_token_str(item)?;
            colors.push(parse_gem_color(&s, false)?);
        }

        let held = self.state.players[player_id].total_tokens();
        let cap_space = MAX_TOKENS.saturating_sub(held) as usize;
        if cap_space == 0 {
            return Err(RuleError::new(format!(
                "Cannot take gems: you already hold {held}/{MAX_TOKENS} tokens. Buy or reserve a card instead."
            )));
        }
        if colors.len() > cap_space {
            return Err(RuleError::new(format!(
                "Cannot exceed {MAX_TOKENS} tokens (you hold {held}/{MAX_TOKENS}, taking {} would make {}; at most {cap_space} allowed).",
                colors.len(),
                held + colors.len() as u32
            )));
        }

        let mut delta = [0u32; NUM_COLORS];
        if colors.len() == 2 && colors[0] == colors[1] {
            let c = colors[0];
            if self.state.bank_gems[c] < 4 {
                return Err(RuleError::new(format!(
                    "Need at least 4 {} gems in bank to take 2 (currently {})",
                    COLOR_NAMES[c], self.state.bank_gems[c]
                )));
            }
            delta[c] = 2;
        } else {
            let unique: HashSet<usize> = colors.iter().copied().collect();
            if unique.len() != colors.len() {
                return Err(RuleError::new(
                    "Cannot mix duplicate and distinct colors (take 2 identical or up to 3 different)",
                ));
            }
            if colors.len() > 3 {
                return Err(RuleError::new("Cannot take more than 3 different gems"));
            }

            let available_piles = self.state.bank_gems.iter().filter(|&&cnt| cnt > 0).count();
            let required_distinct = available_piles.min(3).min(cap_space);
            if required_distinct == 0 {
                return Err(RuleError::new("No regular gems remain in the bank"));
            }
            if colors.len() != required_distinct {
                return Err(RuleError::new(format!(
                    "Must take {required_distinct} different gem color(s) (bank piles: {available_piles}, token space left: {cap_space})"
                )));
            }
            for &c in &colors {
                if self.state.bank_gems[c] < 1 {
                    return Err(RuleError::new(format!(
                        "No {} gems left in bank",
                        COLOR_NAMES[c]
                    )));
                }
                delta[c] += 1;
            }
        }

        // Commit mutation
        let mut taken_labels = Vec::new();
        {
            let player = self.state.players.get_mut(player_id).unwrap();
            for c in 0..NUM_COLORS {
                if delta[c] > 0 {
                    self.state.bank_gems[c] -= delta[c];
                    player.gems[c] += delta[c];
                    for _ in 0..delta[c] {
                        taken_labels.push(COLOR_CODES[c]);
                    }
                }
            }
        }

        let mut events = vec![DomainEvent::new(
            "take_gems",
            format!("{player_id} took gems: {}.", taken_labels.join(" ")),
        )];
        events.extend(self.check_tokens_or_finish(player_id));
        Ok(events)
    }

    fn do_reserve(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        if self.state.players[player_id].reserved.len() >= MAX_RESERVED {
            return Err(RuleError::new(format!(
                "You already have {MAX_RESERVED} reserved cards"
            )));
        }

        let tier_val = action
            .get("tier")
            .ok_or_else(|| RuleError::new("'tier' must be an integer"))?;
        let tier = parse_json_u32(tier_val, "tier")? as usize;
        if !(1..=3).contains(&tier) {
            return Err(RuleError::new("Tier must be 1, 2, or 3"));
        }
        let tier_idx = tier - 1;

        let raw_slot = action.get("slot");
        let is_blind = raw_slot.is_none() || matches!(raw_slot, Some(Value::Null));

        let (reserved_card, desc) = if is_blind {
            if self.state.decks[tier_idx].is_empty() {
                return Err(RuleError::new(format!(
                    "Tier {tier} deck is empty; cannot blind-reserve"
                )));
            }
            let card = self.state.decks[tier_idx].pop().unwrap();
            (
                ReservedCard { card, blind: true },
                format!("a blind Tier-{tier} card from deck"),
            )
        } else {
            let slot = parse_json_u32(raw_slot.unwrap(), "slot")? as usize;
            let row_len = self.state.board[tier_idx].len();
            if !(1..=row_len).contains(&slot) {
                return Err(RuleError::new(format!(
                    "Slot must be between 1 and {row_len} for Tier {tier}"
                )));
            }
            let card = self.state.board[tier_idx][slot - 1].clone();
            if let Some(replacement) = self.state.decks[tier_idx].pop() {
                self.state.board[tier_idx][slot - 1] = replacement;
            } else {
                self.state.board[tier_idx].remove(slot - 1);
            }
            let d = format!(
                "Tier-{tier} slot #{slot} ({}, {}pt)",
                COLOR_CODES[card.bonus], card.points
            );
            (ReservedCard { card, blind: false }, d)
        };

        let mut got_gold = false;
        let at_cap_before_gold = self.state.players[player_id].total_tokens() >= MAX_TOKENS;
        {
            let player = self.state.players.get_mut(player_id).unwrap();
            player.reserved.push(reserved_card);
            if self.state.bank_gold > 0 && !at_cap_before_gold {
                self.state.bank_gold -= 1;
                player.gold += 1;
                got_gold = true;
            }
        }

        let gold_note = if got_gold {
            " and gained 1 Gold (Y)"
        } else if at_cap_before_gold {
            " (at 10/10 token cap — no Gold gained)"
        } else {
            " (no Gold left in bank)"
        };
        let mut events = vec![DomainEvent::new(
            "reserve",
            format!("{player_id} reserved {desc}{gold_note}."),
        )];
        events.extend(self.check_tokens_or_finish(player_id));
        Ok(events)
    }

    fn do_buy_board(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        let tier = parse_json_u32(
            action
                .get("tier")
                .ok_or_else(|| RuleError::new("'tier' must be an integer"))?,
            "tier",
        )? as usize;
        if !(1..=3).contains(&tier) {
            return Err(RuleError::new("Tier must be 1, 2, or 3"));
        }
        let tier_idx = tier - 1;
        let slot = parse_json_u32(
            action
                .get("slot")
                .ok_or_else(|| RuleError::new("'slot' must be an integer"))?,
            "slot",
        )? as usize;
        let row_len = self.state.board[tier_idx].len();
        if !(1..=row_len).contains(&slot) {
            return Err(RuleError::new(format!(
                "Slot must be between 1 and {row_len} for Tier {tier}"
            )));
        }

        let card = self.state.board[tier_idx][slot - 1].clone();
        let (paid_gems, paid_gold) = compute_payment(&self.state.players[player_id], &card)?;

        self.apply_purchase(player_id, &card, paid_gems, paid_gold);
        if let Some(replacement) = self.state.decks[tier_idx].pop() {
            self.state.board[tier_idx][slot - 1] = replacement;
        } else {
            self.state.board[tier_idx].remove(slot - 1);
        }

        let mut events = vec![DomainEvent::new(
            "buy_card",
            format!(
                "{player_id} bought Tier-{tier} card (+{} bonus, +{} pt).",
                COLOR_CODES[card.bonus], card.points
            ),
        )];
        events.extend(self.finish_turn_after_action(player_id));
        Ok(events)
    }

    fn do_buy_reserved(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        let res_len = self.state.players[player_id].reserved.len();
        if res_len == 0 {
            return Err(RuleError::new("You have no reserved cards to redeem"));
        }
        let index = match action.get("index") {
            Some(v) if !v.is_null() => parse_json_u32(v, "index")? as usize,
            _ => 1,
        };
        if !(1..=res_len).contains(&index) {
            return Err(RuleError::new(format!(
                "Reserved index must be between 1 and {res_len}"
            )));
        }

        let card = self.state.players[player_id].reserved[index - 1]
            .card
            .clone();
        let (paid_gems, paid_gold) = compute_payment(&self.state.players[player_id], &card)?;

        self.state
            .players
            .get_mut(player_id)
            .unwrap()
            .reserved
            .remove(index - 1);
        self.apply_purchase(player_id, &card, paid_gems, paid_gold);

        let mut events = vec![DomainEvent::new(
            "redeem_card",
            format!(
                "{player_id} redeemed reserved Tier-{} card (+{} bonus, +{} pt).",
                card.tier, COLOR_CODES[card.bonus], card.points
            ),
        )];
        events.extend(self.finish_turn_after_action(player_id));
        Ok(events)
    }

    fn do_pass(&mut self, player_id: &str) -> Result<Vec<DomainEvent>, RuleError> {
        let mut events = vec![DomainEvent::new(
            "pass",
            format!("{player_id} passed their turn."),
        )];
        events.extend(self.advance_turn());
        Ok(events)
    }

    fn do_discard_gems(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        let raw_colors = action
            .get("colors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| RuleError::new("Specify gem color(s) to discard"))?;
        if raw_colors.is_empty() {
            return Err(RuleError::new("Specify gem color(s) to discard"));
        }

        let mut parsed = Vec::with_capacity(raw_colors.len());
        for item in raw_colors {
            let s = value_to_token_str(item)?;
            parsed.push(parse_gem_color(&s, true)?);
        }

        let excess = self.state.players[player_id]
            .total_tokens()
            .saturating_sub(MAX_TOKENS) as usize;
        if parsed.len() > excess {
            return Err(RuleError::new(format!(
                "You only need to discard {excess} gem(s), got {}",
                parsed.len()
            )));
        }

        let mut need_gems = [0u32; NUM_COLORS];
        let mut need_gold = 0u32;
        for c in parsed {
            if c == NUM_COLORS {
                need_gold += 1;
            } else {
                need_gems[c] += 1;
            }
        }

        {
            let p = &self.state.players[player_id];
            for c in 0..NUM_COLORS {
                if need_gems[c] > p.gems[c] {
                    return Err(RuleError::new(format!(
                        "You do not have {} {} gem(s) to discard",
                        need_gems[c], COLOR_NAMES[c]
                    )));
                }
            }
            if need_gold > p.gold {
                return Err(RuleError::new(format!(
                    "You do not have {need_gold} gold gem(s) to discard"
                )));
            }
        }

        let mut labels = Vec::new();
        let remaining_tokens = {
            let p = self.state.players.get_mut(player_id).unwrap();
            for c in 0..NUM_COLORS {
                if need_gems[c] > 0 {
                    p.gems[c] -= need_gems[c];
                    self.state.bank_gems[c] += need_gems[c];
                    for _ in 0..need_gems[c] {
                        labels.push(COLOR_CODES[c]);
                    }
                }
            }
            if need_gold > 0 {
                p.gold -= need_gold;
                self.state.bank_gold += need_gold;
                for _ in 0..need_gold {
                    labels.push("Y");
                }
            }
            p.total_tokens()
        };

        let mut events = vec![DomainEvent::new(
            "discard_gems",
            format!("{player_id} discarded: {}.", labels.join(" ")),
        )];
        if remaining_tokens <= MAX_TOKENS {
            self.state.phase = TurnPhase::Main;
            events.extend(self.finish_turn_after_action(player_id));
        }
        Ok(events)
    }

    fn do_choose_noble(
        &mut self,
        player_id: &str,
        action: &Value,
    ) -> Result<Vec<DomainEvent>, RuleError> {
        let choice_1based = parse_json_u32(
            action
                .get("index")
                .ok_or_else(|| RuleError::new("'index' must be an integer"))?,
            "index",
        )? as usize;
        if choice_1based == 0 || !self.state.eligible_nobles.contains(&(choice_1based - 1)) {
            let valid: Vec<String> = self
                .state
                .eligible_nobles
                .iter()
                .map(|i| (i + 1).to_string())
                .collect();
            return Err(RuleError::new(format!(
                "Noble #{choice_1based} is not eligible (choose from: {})",
                valid.join(", ")
            )));
        }

        let noble = self.state.nobles.remove(choice_1based - 1);
        let msg = format!(
            "{player_id} was visited by Noble {} (+{} pt)!",
            noble.id, noble.points
        );
        {
            let p = self.state.players.get_mut(player_id).unwrap();
            p.score += noble.points;
            p.nobles.push(noble);
        }
        self.state.phase = TurnPhase::Main;
        self.state.eligible_nobles.clear();

        let mut events = vec![DomainEvent::new("noble_visit", msg)];
        events.extend(self.advance_turn());
        Ok(events)
    }

    // ------------------------------------------------------------------
    // Internal transition helpers
    // ------------------------------------------------------------------

    fn apply_purchase(
        &mut self,
        player_id: &str,
        card: &Card,
        paid_gems: [u32; NUM_COLORS],
        paid_gold: u32,
    ) {
        let p = self.state.players.get_mut(player_id).unwrap();
        for c in 0..NUM_COLORS {
            p.gems[c] -= paid_gems[c];
            self.state.bank_gems[c] += paid_gems[c];
        }
        p.gold -= paid_gold;
        self.state.bank_gold += paid_gold;
        p.bonuses[card.bonus] += 1;
        p.score += card.points;
        p.purchased.push(card.clone());
        p.purchased_count += 1;
    }

    fn check_tokens_or_finish(&mut self, player_id: &str) -> Vec<DomainEvent> {
        let total = self.state.players[player_id].total_tokens();
        if total > MAX_TOKENS {
            let excess = total - MAX_TOKENS;
            self.state.phase = TurnPhase::DiscardGems;
            return vec![DomainEvent::new(
                "discard_required",
                format!("{player_id} has {total} tokens and must discard {excess}."),
            )];
        }
        self.finish_turn_after_action(player_id)
    }

    fn finish_turn_after_action(&mut self, player_id: &str) -> Vec<DomainEvent> {
        let mut events = Vec::new();
        let bonuses = self.state.players[player_id].bonuses;
        let eligible: Vec<usize> = self
            .state
            .nobles
            .iter()
            .enumerate()
            .filter(|(_, n)| (0..NUM_COLORS).all(|c| bonuses[c] >= n.cost[c]))
            .map(|(idx, _)| idx)
            .collect();

        if eligible.len() == 1 {
            let noble = self.state.nobles.remove(eligible[0]);
            let msg = format!(
                "{player_id} was visited by Noble {} (+{} pt)!",
                noble.id, noble.points
            );
            let p = self.state.players.get_mut(player_id).unwrap();
            p.score += noble.points;
            p.nobles.push(noble);
            events.push(DomainEvent::new("noble_visit", msg));
        } else if eligible.len() > 1 {
            self.state.phase = TurnPhase::ChooseNoble;
            let choices: Vec<String> = eligible.iter().map(|i| (i + 1).to_string()).collect();
            self.state.eligible_nobles = eligible;
            events.push(DomainEvent::new(
                "choose_noble_required",
                format!(
                    "{player_id} qualifies for multiple nobles (#{}) and must choose one.",
                    choices.join(", ")
                ),
            ));
            return events;
        }

        events.extend(self.advance_turn());
        events
    }

    fn advance_turn(&mut self) -> Vec<DomainEvent> {
        let mut events = Vec::new();
        let was_final = self.state.final_round;
        for pid in &self.state.player_order {
            if self.state.players[pid].score >= self.state.winning_score {
                self.state.final_round = true;
            }
        }
        if self.state.final_round && !was_final {
            events.push(DomainEvent::new(
                "final_round",
                format!(
                    "A player reached {}+ points! Finishing round {} so all players get equal turns.",
                    self.state.winning_score, self.state.round_num
                ),
            ));
        }

        let next_idx = (self.state.current_idx + 1) % self.state.player_order.len();
        if next_idx == 0 {
            if self.state.final_round {
                events.extend(self.finalize_game());
                return events;
            }
            self.state.round_num += 1;
        }
        self.state.current_idx = next_idx;
        events
    }

    fn finalize_game(&mut self) -> Vec<DomainEvent> {
        self.state.is_over = true;
        let rankings = self.build_rankings();
        let best_score = rankings[0]["score"].as_u64().unwrap_or(0);
        let best_cards = rankings[0]["purchased_count"].as_u64().unwrap_or(0);
        let winners: Vec<String> = rankings
            .iter()
            .filter(|r| {
                r["score"].as_u64() == Some(best_score)
                    && r["purchased_count"].as_u64() == Some(best_cards)
            })
            .filter_map(|r| r["name"].as_str().map(String::from))
            .collect();
        let summary = format!(
            "Game Over! Winner: {} ({best_score} pts, {best_cards} cards).",
            winners.join(", ")
        );
        let result = json!({
            "winners": winners,
            "reason": "completed",
            "rankings": rankings,
            "summary": summary,
        });
        self.state.result = Some(result.clone());
        vec![DomainEvent::with_payload("game_over", summary, result)]
    }

    fn build_rankings(&self) -> Vec<Value> {
        let mut entries: Vec<&PlayerState> = self.state.players.values().collect();
        entries.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.purchased_count.cmp(&b.purchased_count))
                .then_with(|| a.name.cmp(&b.name))
        });
        entries
            .into_iter()
            .map(|p| {
                json!({
                    "name": p.name,
                    "score": p.score,
                    "purchased_count": p.purchased_count,
                    "nobles_count": p.nobles.len(),
                })
            })
            .collect()
    }
}

impl GameMatch for SplendorMatch {
    fn game_name(&self) -> &'static str {
        "Splendor"
    }

    fn player_order(&self) -> Vec<String> {
        self.state.player_order.clone()
    }

    fn current_actors(&self) -> Vec<String> {
        self.state
            .current_player_id()
            .map(|s| vec![s.to_string()])
            .unwrap_or_default()
    }

    fn legal_actions(&self, player_id: &str) -> Vec<LegalAction> {
        if self.state.is_over || self.state.current_player_id() != Some(player_id) {
            return Vec::new();
        }
        let Some(player) = self.state.players.get(player_id) else {
            return Vec::new();
        };
        let mut out = Vec::new();

        match self.state.phase {
            TurnPhase::DiscardGems => {
                // Allow discarding 1 token at a time (simple, unambiguous, <= 6 choices)
                for c in 0..NUM_COLORS {
                    if player.gems[c] > 0 {
                        let code = COLOR_CODES[c];
                        out.push(LegalAction {
                            action: json!({"type": "discard_gems", "colors": [code.to_lowercase()]}),
                            label: format!("discard 1 {code} gem (currently hold {})", player.gems[c]),
                        });
                    }
                }
                if player.gold > 0 {
                    out.push(LegalAction {
                        action: json!({"type": "discard_gems", "colors": ["y"]}),
                        label: format!("discard 1 Y gold (currently hold {})", player.gold),
                    });
                }
                return out;
            }
            TurnPhase::ChooseNoble => {
                for &idx in &self.state.eligible_nobles {
                    if let Some(n) = self.state.nobles.get(idx) {
                        out.push(LegalAction {
                            action: json!({"type": "choose_noble", "index": idx + 1}),
                            label: format!("claim Noble #{} ({}, +{}pt)", idx + 1, n.id, n.points),
                        });
                    }
                }
                return out;
            }
            TurnPhase::Main => {}
        }

        // 1. Buy affordable reserved cards
        for (idx, res) in player.reserved.iter().enumerate() {
            if let Ok((paid_gems, paid_gold)) = compute_payment(player, &res.card) {
                let pay_desc = format_payment_brief(&paid_gems, paid_gold);
                out.push(LegalAction {
                    action: json!({"type": "buy_reserved", "index": idx + 1}),
                    label: format!(
                        "redeem R{} (Tier-{} {} +{}pt, pay {pay_desc})",
                        idx + 1,
                        res.card.tier,
                        COLOR_CODES[res.card.bonus],
                        res.card.points
                    ),
                });
            }
        }

        // 2. Buy affordable board cards (Tier 3 -> 1)
        for tier in (1usize..=3usize).rev() {
            let tier_idx = tier - 1;
            for (slot_idx, card) in self.state.board[tier_idx].iter().enumerate() {
                if let Ok((paid_gems, paid_gold)) = compute_payment(player, card) {
                    let pay_desc = format_payment_brief(&paid_gems, paid_gold);
                    out.push(LegalAction {
                        action: json!({"type": "buy_board", "tier": tier, "slot": slot_idx + 1}),
                        label: format!(
                            "buy Tier-{tier} #{} ({} +{}pt, pay {pay_desc})",
                            slot_idx + 1,
                            COLOR_CODES[card.bonus],
                            card.points
                        ),
                    });
                }
            }
        }

        // 3. Take distinct gems respecting both bank availability and the hard 10-token cap
        let cap_space = MAX_TOKENS.saturating_sub(player.total_tokens()) as usize;
        let avail: Vec<usize> = (0..NUM_COLORS)
            .filter(|&c| self.state.bank_gems[c] > 0)
            .collect();
        let req_distinct = avail.len().min(3).min(cap_space);
        match req_distinct {
            3 => {
                for i in 0..avail.len() {
                    for j in (i + 1)..avail.len() {
                        for k in (j + 1)..avail.len() {
                            let (a, b, c) = (avail[i], avail[j], avail[k]);
                            out.push(LegalAction {
                                action: json!({
                                    "type": "take_gems",
                                    "colors": [
                                        COLOR_CODES[a].to_lowercase(),
                                        COLOR_CODES[b].to_lowercase(),
                                        COLOR_CODES[c].to_lowercase(),
                                    ]
                                }),
                                label: format!(
                                    "take {} {} {}",
                                    COLOR_CODES[a], COLOR_CODES[b], COLOR_CODES[c]
                                ),
                            });
                        }
                    }
                }
            }
            2 => {
                for i in 0..avail.len() {
                    for j in (i + 1)..avail.len() {
                        let (a, b) = (avail[i], avail[j]);
                        out.push(LegalAction {
                            action: json!({
                                "type": "take_gems",
                                "colors": [
                                    COLOR_CODES[a].to_lowercase(),
                                    COLOR_CODES[b].to_lowercase(),
                                ]
                            }),
                            label: format!("take {} {}", COLOR_CODES[a], COLOR_CODES[b]),
                        });
                    }
                }
            }
            1 => {
                for &c in &avail {
                    out.push(LegalAction {
                        action: json!({
                            "type": "take_gems",
                            "colors": [COLOR_CODES[c].to_lowercase()]
                        }),
                        label: format!("take {}", COLOR_CODES[c]),
                    });
                }
            }
            _ => {}
        }

        // 4. Take 2 identical gems (bank >= 4 and token space >= 2)
        if cap_space >= 2 {
            for c in 0..NUM_COLORS {
                if self.state.bank_gems[c] >= 4 {
                    let low = COLOR_CODES[c].to_lowercase();
                    out.push(LegalAction {
                        action: json!({"type": "take_gems", "colors": [low, low]}),
                        label: format!("take {} {} (2 identical)", COLOR_CODES[c], COLOR_CODES[c]),
                    });
                }
            }
        }

        // 5. Reserve face-up board cards or blind-draw from deck (if reserved < 3)
        if player.reserved.len() < MAX_RESERVED {
            let gold_suffix = if self.state.bank_gold > 0 && cap_space > 0 {
                ", +1 Gold"
            } else {
                ""
            };
            for tier in (1usize..=3usize).rev() {
                let tier_idx = tier - 1;
                for (slot_idx, card) in self.state.board[tier_idx].iter().enumerate() {
                    out.push(LegalAction {
                        action: json!({"type": "reserve", "tier": tier, "slot": slot_idx + 1}),
                        label: format!(
                            "reserve Tier-{tier} #{} ({} +{}pt{gold_suffix})",
                            slot_idx + 1,
                            COLOR_CODES[card.bonus],
                            card.points
                        ),
                    });
                }
                if !self.state.decks[tier_idx].is_empty() {
                    out.push(LegalAction {
                        action: json!({"type": "reserve", "tier": tier, "slot": null}),
                        label: format!("reserve blind Tier-{tier} deck card{gold_suffix}"),
                    });
                }
            }
        }

        // 6. Pass (always valid fallback if no other moves)
        if out.is_empty() {
            out.push(LegalAction {
                action: json!({"type": "pass"}),
                label: "pass turn".to_string(),
            });
        }

        out
    }

    fn bot_rules_prompt(&self) -> String {
        "You are a strong Splendor AI player. Goal: reach the winning prestige points first (usually 15). \
         Strategy: build permanent gem bonuses early, buy high-value cards efficiently, align with Nobles, \
         and respect the 10-token cap. Respond ONLY with the requested JSON schema: \
         `choice` (integer index from Legal Actions), `thought` (short reasoning), \
         `plan` (1 concise sentence summarizing your next-turn goal), and optional `chat` (very short, only occasionally)."
            .to_string()
    }

    fn bot_prompt_summary(&self, player_id: &str) -> String {
        let s = &self.state;
        let final_tag = if s.final_round { " [FINAL ROUND]" } else { "" };
        let phase_str = match s.phase {
            TurnPhase::Main => "MAIN",
            TurnPhase::DiscardGems => "DISCARD_GEMS",
            TurnPhase::ChooseNoble => "CHOOSE_NOBLE",
        };
        let mut out = Vec::new();
        out.push(format!(
            "=== STATE: Round {}{final_tag} | Goal: {}pt | Phase: {phase_str} ===",
            s.round_num, s.winning_score
        ));

        // Nobles
        let nobles: Vec<String> = s
            .nobles
            .iter()
            .enumerate()
            .map(|(i, n)| format!("#{}({}pt: {})", i + 1, n.points, format_vec_brief(&n.cost)))
            .collect();
        out.push(format!("Nobles: {}", nobles.join(", ")));

        // Bank
        let bank_gems: Vec<String> = (0..NUM_COLORS)
            .map(|c| format!("{}:{}", COLOR_CODES[c], s.bank_gems[c]))
            .collect();
        out.push(format!("Bank: {} Y:{}", bank_gems.join(" "), s.bank_gold));

        // Board cards (Tier 3 -> 1)
        for tier in (1usize..=3usize).rev() {
            let cards: Vec<String> = s.board[tier - 1]
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    format!(
                        "#{}({} {}pt cost:{})",
                        i + 1,
                        COLOR_CODES[c.bonus],
                        c.points,
                        format_vec_brief(&c.cost)
                    )
                })
                .collect();
            out.push(format!("Tier-{tier}: {}", cards.join(" | ")));
        }

        // Players
        out.push("Players:".to_string());
        for pid in &s.player_order {
            if let Some(p) = s.players.get(pid) {
                let you = if pid == player_id { " (YOU)" } else { "" };
                out.push(format!(
                    "  - {pid}{you}: {}pt ({}c) tokens={}/10 gems=[{} Y:{}] bonuses=[{}]",
                    p.score,
                    p.purchased_count,
                    p.total_tokens(),
                    format_vec_brief(&p.gems),
                    p.gold,
                    format_vec_brief(&p.bonuses)
                ));
            }
        }

        out.join("\n")
    }

    fn heuristic_pick(&self, player_id: &str, legal_actions: &[LegalAction]) -> usize {
        if legal_actions.len() <= 1 {
            return 0;
        }
        let Some(me) = self.state.players.get(player_id) else {
            return 0;
        };

        match self.state.phase {
            TurnPhase::ChooseNoble => 0,
            TurnPhase::DiscardGems => {
                // Drop regular gem color held the most; keep gold last
                let mut best_idx = 0usize;
                let mut best_score = i64::MIN;
                for (idx, la) in legal_actions.iter().enumerate() {
                    let col = la.action["colors"]
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_str())
                        .unwrap_or("y");
                    let score = if col == "y" {
                        -1000
                    } else if let Ok(c_idx) = parse_gem_color(col, false) {
                        me.gems[c_idx] as i64
                    } else {
                        0
                    };
                    if score > best_score {
                        best_score = score;
                        best_idx = idx;
                    }
                }
                best_idx
            }
            TurnPhase::Main => {
                // Noble demand weights per color
                let mut noble_weights = [0i64; NUM_COLORS];
                for n in &self.state.nobles {
                    for c in 0..NUM_COLORS {
                        if n.cost[c] > me.bonuses[c] {
                            noble_weights[c] += 1;
                        }
                    }
                }

                // Nearest attractive board card shortfall to guide gem collection
                let mut target_shortfall = [0i64; NUM_COLORS];
                let mut best_card_metric = f64::MAX;
                for tier_cards in &self.state.board {
                    for card in tier_cards {
                        let mut sf = [0i64; NUM_COLORS];
                        let mut dist = 0i64;
                        for c in 0..NUM_COLORS {
                            let need = card.cost[c].saturating_sub(me.bonuses[c]);
                            let short = need.saturating_sub(me.gems[c]) as i64;
                            sf[c] = short;
                            dist += short;
                        }
                        if dist > 0 {
                            let nw = noble_weights[card.bonus] as f64;
                            let metric = (dist as f64) - (card.points as f64) * 0.65 - nw * 0.3;
                            if metric < best_card_metric {
                                best_card_metric = metric;
                                target_shortfall = sf;
                            }
                        }
                    }
                }

                let my_tokens = me.total_tokens() as i64;
                let mut best_idx = 0usize;
                let mut best_val = i64::MIN;

                for (idx, la) in legal_actions.iter().enumerate() {
                    let atype = la.action["type"].as_str().unwrap_or("");
                    let val = match atype {
                        "buy_reserved" => {
                            let r_i = la.action["index"].as_u64().unwrap_or(1) as usize - 1;
                            let (pts, bonus) = me
                                .reserved
                                .get(r_i)
                                .map(|r| (r.card.points as i64, r.card.bonus))
                                .unwrap_or((0, 0));
                            1000 + pts * 120 + noble_weights[bonus] * 35 + 15
                        }
                        "buy_board" => {
                            let tier = la.action["tier"].as_u64().unwrap_or(1) as usize;
                            let slot = la.action["slot"].as_u64().unwrap_or(1) as usize - 1;
                            let (pts, bonus) = self
                                .state
                                .board
                                .get(tier.saturating_sub(1))
                                .and_then(|row| row.get(slot))
                                .map(|c| (c.points as i64, c.bonus))
                                .unwrap_or((0, 0));
                            1000 + pts * 120 + noble_weights[bonus] * 35 + (tier as i64) * 12
                        }
                        "take_gems" => {
                            let cols = la.action["colors"].as_array().cloned().unwrap_or_default();
                            let mut s = 300i64 + (cols.len() as i64) * 20;
                            for cv in &cols {
                                if let Some(c_idx) = cv.as_str().and_then(|s| parse_gem_color(s, false).ok()) {
                                    if target_shortfall[c_idx] > 0 {
                                        s += 80;
                                    }
                                    s += noble_weights[c_idx] * 8;
                                }
                            }
                            if my_tokens + (cols.len() as i64) > MAX_TOKENS as i64 {
                                s -= 90;
                            }
                            s
                        }
                        "reserve" => {
                            let is_blind = la.action["slot"].is_null();
                            let mut s = if is_blind { 60 } else { 110 };
                            if self.state.bank_gold > 0 && my_tokens < MAX_TOKENS as i64 {
                                s += 40;
                            }
                            s
                        }
                        _ => 0,
                    };
                    if val > best_val {
                        best_val = val;
                        best_idx = idx;
                    }
                }
                best_idx
            }
        }
    }

    fn apply_action<'a>(
        &'a mut self,
        player_id: &'a str,
        action: Value,
        _compute: &'a ComputePool,
    ) -> BoxFuture<'a, Result<Vec<DomainEvent>, RuleError>> {
        // Splendor rules are microsecond-level, so no thread-pool offload needed.
        Box::pin(async move { self.apply_action_sync(player_id, &action) })
    }

    fn handle_timeout(&mut self, player_id: &str) -> Vec<DomainEvent> {
        if self.state.is_over || self.state.current_player_id() != Some(player_id) {
            return Vec::new();
        }
        let mut events = Vec::new();
        match self.state.phase {
            TurnPhase::DiscardGems => {
                let mut discarded = Vec::new();
                {
                    let p = self.state.players.get_mut(player_id).unwrap();
                    while p.total_tokens() > MAX_TOKENS {
                        let mut picked = false;
                        for c in 0..NUM_COLORS {
                            if p.gems[c] > 0 {
                                p.gems[c] -= 1;
                                self.state.bank_gems[c] += 1;
                                discarded.push(COLOR_CODES[c]);
                                picked = true;
                                break;
                            }
                        }
                        if !picked && p.gold > 0 {
                            p.gold -= 1;
                            self.state.bank_gold += 1;
                            discarded.push("Y");
                        }
                    }
                }
                events.push(DomainEvent::new(
                    "timeout_discard",
                    format!(
                        "{player_id} timed out; auto-discarded {}.",
                        discarded.join(" ")
                    ),
                ));
                self.state.phase = TurnPhase::Main;
                events.extend(self.finish_turn_after_action(player_id));
            }
            TurnPhase::ChooseNoble => {
                let idx = self.state.eligible_nobles[0];
                let noble = self.state.nobles.remove(idx);
                let msg = format!(
                    "{player_id} timed out; auto-claimed noble {} (+{} pts).",
                    noble.id, noble.points
                );
                {
                    let p = self.state.players.get_mut(player_id).unwrap();
                    p.score += noble.points;
                    p.nobles.push(noble);
                }
                self.state.phase = TurnPhase::Main;
                self.state.eligible_nobles.clear();
                events.push(DomainEvent::new("timeout_noble", msg));
                events.extend(self.advance_turn());
            }
            TurnPhase::Main => {
                events.push(DomainEvent::new(
                    "timeout_pass",
                    format!("{player_id} timed out and passed the turn."),
                ));
                events.extend(self.advance_turn());
            }
        }
        events
    }

    fn remove_player(&mut self, player_id: &str) -> Vec<DomainEvent> {
        if self.state.is_over || !self.state.players.contains_key(player_id) {
            return Vec::new();
        }
        let mut events = Vec::new();
        if let Some(p) = self.state.players.remove(player_id) {
            for c in 0..NUM_COLORS {
                self.state.bank_gems[c] += p.gems[c];
            }
            self.state.bank_gold += p.gold;
        }

        let idx = self
            .state
            .player_order
            .iter()
            .position(|x| x == player_id)
            .unwrap();
        let was_current = idx == self.state.current_idx;
        let was_last = idx == self.state.player_order.len() - 1;
        self.state.player_order.remove(idx);

        events.push(DomainEvent::new(
            "player_left",
            format!("{player_id} left the game (returned tokens to bank)."),
        ));

        if self.state.player_order.len() < 2 {
            self.state.is_over = true;
            self.state.phase = TurnPhase::Main;
            self.state.eligible_nobles.clear();
            let winners = self.state.player_order.clone();
            let summary = if let Some(w) = winners.first() {
                format!("Game ended early (not enough players). Winner: {w}.")
            } else {
                "Game ended with no remaining players.".to_string()
            };
            let result = json!({
                "winners": winners,
                "reason": "forfeit",
                "rankings": self.build_rankings(),
                "summary": summary,
            });
            self.state.result = Some(result.clone());
            events.push(DomainEvent::with_payload("game_over", summary, result));
            return events;
        }

        if was_current {
            self.state.phase = TurnPhase::Main;
            self.state.eligible_nobles.clear();
            if was_last {
                self.state.current_idx = 0;
                if self.state.final_round {
                    events.extend(self.finalize_game());
                } else {
                    self.state.round_num += 1;
                }
            }
        } else if idx < self.state.current_idx {
            self.state.current_idx -= 1;
        }

        events
    }

    fn get_view(&self, viewer_id: Option<&str>) -> Value {
        let players_view: Vec<Value> = self
            .state
            .player_order
            .iter()
            .map(|pid| {
                let p = &self.state.players[pid];
                let reserved_view: Vec<Value> = p
                    .reserved
                    .iter()
                    .map(|r| {
                        let can_see = !r.blind
                            || viewer_id == Some(pid.as_str())
                            || self.state.is_over;
                        if can_see {
                            json!({
                                "tier": r.card.tier,
                                "cost": r.card.cost,
                                "bonus": r.card.bonus,
                                "points": r.card.points,
                                "hidden": false,
                                "blind": r.blind,
                            })
                        } else {
                            json!({
                                "hidden": true,
                                "blind": true,
                                "tier": r.card.tier,
                            })
                        }
                    })
                    .collect();
                let purchased_view: Vec<Value> =
                    p.purchased.iter().map(Card::to_json).collect();
                json!({
                    "name": p.name,
                    "score": p.score,
                    "gems": p.gems,
                    "gold": p.gold,
                    "total_tokens": p.total_tokens(),
                    "bonuses": p.bonuses,
                    "purchased_count": p.purchased_count,
                    "purchased": purchased_view,
                    "nobles_count": p.nobles.len(),
                    "reserved": reserved_view,
                })
            })
            .collect();

        let excess = if self.state.phase == TurnPhase::DiscardGems {
            self.state
                .current_player_id()
                .and_then(|pid| self.state.players.get(pid))
                .map(|p| p.total_tokens().saturating_sub(MAX_TOKENS))
                .unwrap_or(0)
        } else {
            0
        };

        let eligible_1based: Vec<usize> = self
            .state
            .eligible_nobles
            .iter()
            .map(|i| i + 1)
            .collect();

        json!({
            "game": "Splendor",
            "round": self.state.round_num,
            "winning_score": self.state.winning_score,
            "final_round": self.state.final_round,
            "phase": self.state.phase.as_str(),
            "current_player": self.state.current_player_id(),
            "excess_gems": excess,
            "eligible_nobles": eligible_1based,
            "bank": {
                "gems": self.state.bank_gems,
                "gold": self.state.bank_gold,
            },
            "nobles": self.state.nobles.iter().map(Noble::to_json).collect::<Vec<_>>(),
            "board": {
                "1": self.state.board[0].iter().map(Card::to_json).collect::<Vec<_>>(),
                "2": self.state.board[1].iter().map(Card::to_json).collect::<Vec<_>>(),
                "3": self.state.board[2].iter().map(Card::to_json).collect::<Vec<_>>(),
            },
            "deck_counts": {
                "1": self.state.decks[0].len(),
                "2": self.state.decks[1].len(),
                "3": self.state.decks[2].len(),
            },
            "players": players_view,
            "is_over": self.state.is_over,
            "result": self.state.result,
        })
    }

    fn is_over(&self) -> bool {
        self.state.is_over
    }

    fn get_result(&self) -> Option<Value> {
        self.state.result.clone()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_box(&self) -> Option<Box<dyn GameMatch>> {
        Some(Box::new(self.clone()))
    }
}

fn format_payment_brief(paid_gems: &[u32; NUM_COLORS], paid_gold: u32) -> String {
    let mut parts = Vec::new();
    for c in 0..NUM_COLORS {
        if paid_gems[c] > 0 {
            parts.push(format!("{}{}", paid_gems[c], COLOR_CODES[c]));
        }
    }
    if paid_gold > 0 {
        parts.push(format!("{paid_gold}Y"));
    }
    if parts.is_empty() {
        "FREE".to_string()
    } else {
        parts.join(" ")
    }
}

fn format_vec_brief(vec: &[u32; NUM_COLORS]) -> String {
    let parts: Vec<String> = (0..NUM_COLORS)
        .filter_map(|c| {
            if vec[c] > 0 {
                Some(format!("{}{}", vec[c], COLOR_CODES[c]))
            } else {
                None
            }
        })
        .collect();
    if parts.is_empty() {
        "0".to_string()
    } else {
        parts.join(" ")
    }
}

pub(crate) fn compute_payment(player: &PlayerState, card: &Card) -> Result<([u32; NUM_COLORS], u32), RuleError> {
    let mut paid_gems = [0u32; NUM_COLORS];
    let mut gold_needed = 0u32;
    for c in 0..NUM_COLORS {
        let effective = card.cost[c].saturating_sub(player.bonuses[c]);
        let use_gem = player.gems[c].min(effective);
        paid_gems[c] = use_gem;
        gold_needed += effective - use_gem;
    }
    if gold_needed > player.gold {
        let missing = gold_needed - player.gold;
        return Err(RuleError::new(format!(
            "Cannot afford card (short by {missing} gem(s) after gold)"
        )));
    }
    Ok((paid_gems, gold_needed))
}

fn parse_json_u32(val: &Value, field: &str) -> Result<u32, RuleError> {
    if let Some(n) = val.as_u64() {
        return u32::try_from(n).map_err(|_| RuleError::new(format!("'{field}' out of range")));
    }
    if let Some(s) = val.as_str() {
        return s
            .trim()
            .parse::<u32>()
            .map_err(|_| RuleError::new(format!("'{field}' must be an integer")));
    }
    Err(RuleError::new(format!("'{field}' must be an integer")))
}

fn value_to_token_str(val: &Value) -> Result<String, RuleError> {
    if let Some(s) = val.as_str() {
        Ok(s.to_string())
    } else if let Some(n) = val.as_u64() {
        Ok(n.to_string())
    } else {
        Err(RuleError::new("Color token must be a string or integer"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn players(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_setup_counts_by_player_count() {
        let cfg = BTreeMap::new();
        let m2 = SplendorMatch::setup(&players(&["a", "b"]), Some(1), &cfg).unwrap();
        assert_eq!(m2.state.bank_gems, [4, 4, 4, 4, 4]);
        assert_eq!(m2.state.bank_gold, 5);
        assert_eq!(m2.state.nobles.len(), 3);

        let m3 = SplendorMatch::setup(&players(&["a", "b", "c"]), Some(1), &cfg).unwrap();
        assert_eq!(m3.state.bank_gems, [5, 5, 5, 5, 5]);
        assert_eq!(m3.state.nobles.len(), 4);

        let m4 = SplendorMatch::setup(&players(&["a", "b", "c", "d"]), Some(1), &cfg).unwrap();
        assert_eq!(m4.state.bank_gems, [7, 7, 7, 7, 7]);
        assert_eq!(m4.state.nobles.len(), 5);
    }

    #[test]
    fn test_take_gems_enforces_hard_10_token_cap_without_discard() {
        let mut m =
            SplendorMatch::setup(&players(&["alice", "bob"]), Some(42), &BTreeMap::new()).unwrap();
        let actor = m.state.current_player_id().unwrap().to_string();
        m.state.players.get_mut(&actor).unwrap().gems = [3, 3, 2, 1, 0]; // 9/10 tokens

        // Taking 3 gems or 2 gems exceeds 10 -> rejected cleanly so player can retry!
        let err3 = m
            .apply_action_sync(&actor, &json!({"type": "take_gems", "colors": ["w", "u", "g"]}))
            .unwrap_err();
        assert!(err3.0.contains("Cannot exceed 10 tokens"));
        assert_eq!(m.state.phase, TurnPhase::Main);
        assert_eq!(m.state.players[&actor].total_tokens(), 9);
        assert_eq!(m.state.current_player_id(), Some(actor.as_str()));

        assert!(
            m.apply_action_sync(&actor, &json!({"type": "take_gems", "colors": ["w", "w"]}))
                .is_err()
        );

        // Taking 1 gem cleanly tops up to 10/10 and finishes the turn without DiscardGems
        m.apply_action_sync(&actor, &json!({"type": "take_gems", "colors": ["w"]}))
            .unwrap();
        assert_eq!(m.state.phase, TurnPhase::Main);
        assert_eq!(m.state.players[&actor].total_tokens(), 10);
        assert_ne!(m.state.current_player_id(), Some(actor.as_str()));

        // At 10/10 tokens, taking any gem is rejected, while reserving still works without exceeding 10
        let next = m.state.current_player_id().unwrap().to_string();
        m.state.players.get_mut(&next).unwrap().gems = [2, 2, 2, 2, 2]; // 10/10
        assert!(
            m.apply_action_sync(&next, &json!({"type": "take_gems", "colors": ["w"]}))
                .is_err()
        );
        let gold_before = m.state.bank_gold;
        m.apply_action_sync(&next, &json!({"type": "reserve", "tier": 1, "slot": 1}))
            .unwrap();
        assert_eq!(m.state.phase, TurnPhase::Main);
        assert_eq!(m.state.players[&next].total_tokens(), 10);
        assert_eq!(m.state.bank_gold, gold_before); // No gold granted at 10/10 cap
    }

    #[test]
    fn test_buy_card_applies_permanent_bonuses_and_gold() {
        let mut m =
            SplendorMatch::setup(&players(&["alice", "bob"]), Some(10), &BTreeMap::new()).unwrap();
        let actor = m.state.current_player_id().unwrap().to_string();
        m.state.board[0][0] = Card {
            tier: 1,
            cost: [3, 2, 0, 0, 0],
            bonus: 3,
            points: 1,
        };
        {
            let p = m.state.players.get_mut(&actor).unwrap();
            p.bonuses = [2, 0, 0, 0, 0];
            p.gems = [1, 1, 0, 0, 0];
            p.gold = 1;
        }
        let bank_before = m.state.bank_gems;
        let gold_before = m.state.bank_gold;

        m.apply_action_sync(&actor, &json!({"type": "buy_board", "tier": 1, "slot": 1}))
            .unwrap();
        let p = &m.state.players[&actor];
        assert_eq!(p.gems, [0, 0, 0, 0, 0]);
        assert_eq!(p.gold, 0);
        assert_eq!(p.bonuses[3], 1);
        assert_eq!(p.score, 1);
        assert_eq!(m.state.bank_gems[0], bank_before[0] + 1);
        assert_eq!(m.state.bank_gems[1], bank_before[1] + 1);
        assert_eq!(m.state.bank_gold, gold_before + 1);
    }

    #[test]
    fn test_blind_reserve_masks_for_opponents() {
        let mut m =
            SplendorMatch::setup(&players(&["alice", "bob"]), Some(99), &BTreeMap::new()).unwrap();
        let first = m.state.current_player_id().unwrap().to_string();
        let other = if first == "alice" { "bob" } else { "alice" };

        m.apply_action_sync(&first, &json!({"type": "reserve", "tier": 2, "slot": null}))
            .unwrap();

        let owner_view = m.get_view(Some(&first));
        let other_view = m.get_view(Some(other));

        let find_res = |v: &Value| {
            v["players"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["name"] == first)
                .unwrap()["reserved"][0]
                .clone()
        };
        let o_res = find_res(&owner_view);
        let x_res = find_res(&other_view);
        assert_eq!(o_res["hidden"], json!(false));
        assert!(o_res.get("cost").is_some());
        assert_eq!(x_res["hidden"], json!(true));
        assert!(x_res.get("cost").is_none());
    }

    #[test]
    fn test_multiple_nobles_and_tiebreaker() {
        let mut cfg = BTreeMap::new();
        cfg.insert("target_score".to_string(), json!(15));
        let mut m = SplendorMatch::setup(&players(&["alice", "bob"]), Some(5), &cfg).unwrap();
        let p1_id = m.state.player_order[0].clone();
        let p2_id = m.state.player_order[1].clone();

        m.state.nobles = vec![
            Noble {
                id: "N_A".to_string(),
                cost: [3, 3, 0, 0, 0],
                points: 3,
            },
            Noble {
                id: "N_B".to_string(),
                cost: [3, 0, 3, 0, 0],
                points: 3,
            },
        ];
        {
            let p1 = m.state.players.get_mut(&p1_id).unwrap();
            p1.bonuses = [2, 3, 3, 0, 0];
            p1.score = 11;
            p1.purchased_count = 5;
        }
        m.state.board[0][0] = Card {
            tier: 1,
            cost: [0, 0, 0, 0, 0],
            bonus: 0,
            points: 1,
        };

        m.apply_action_sync(&p1_id, &json!({"type": "buy_board", "tier": 1, "slot": 1}))
            .unwrap();
        assert_eq!(m.state.phase, TurnPhase::ChooseNoble);

        m.apply_action_sync(&p1_id, &json!({"type": "choose_noble", "index": 2}))
            .unwrap();
        assert!(m.state.final_round);
        assert!(!m.state.is_over);
        assert_eq!(m.state.current_player_id(), Some(p2_id.as_str()));

        {
            let p2 = m.state.players.get_mut(&p2_id).unwrap();
            p2.score = 15;
            p2.purchased_count = 4; // Fewer cards than p1's 6 -> p2 wins tiebreaker!
        }
        m.apply_action_sync(&p2_id, &json!({"type": "pass"})).unwrap();
        assert!(m.state.is_over);
        let res = m.get_result().unwrap();
        assert_eq!(res["winners"], json!([p2_id]));
    }

    #[test]
    fn test_legal_actions_are_all_executable() {
        let m = SplendorMatch::setup(&players(&["alice", "bob"]), Some(123), &BTreeMap::new())
            .unwrap();
        let actor = m.state.current_player_id().unwrap().to_string();
        let actions = m.legal_actions(&actor);
        assert!(actions.len() >= 15);
        for la in actions {
            let mut copy = SplendorMatch {
                state: m.state.clone(),
            };
            copy.apply_action_sync(&actor, &la.action)
                .unwrap_or_else(|e| panic!("Legal action '{}' failed: {e}", la.label));
        }
    }
}
