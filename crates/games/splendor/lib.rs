//! Splendor `GameFactory` & `GameMatch` adapter (JSON action parsing, events, view cropping).
//!
//! Module layout:
//! - `cards.rs`: compile-time static card/noble catalog & derived bounds (zero JSON parsing)
//! - `models.rs`: domain structs & gem payment helpers
//! - `rules.rs`: pure state transitions & legal action mask
//! - `encoding.rs`: 72-action table, 5! color symmetry, 541-dim obs, `SplendorSpec` & `NeuralState`
//! - `bots.rs`: built-in 0-ply, 1-ply, and Heuristic-MCTS baselines
//! - `training.rs`: `SearchState` & `TrainingGame` hooks for generic Gumbel AlphaZero
//! - `ai.rs`: convenience re-exports & unit tests

pub mod ai;
pub mod bots;
pub mod cards;
pub mod encoding;
pub mod models;
mod rules;
pub mod training;

use std::collections::BTreeMap;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde_json::{Value, json};

use boardgame_engine::{DomainEvent, GameFactory, GameMatch, LegalAction, NeuralState, RuleError};
use ai::{
    ACTION_BUY_RESERVED_START, ACTION_CHOOSE_NOBLE_START, ACTION_DIM, ACTION_DISCARD_COLOR_START,
    ACTION_RESERVE_BLIND_START, ACTION_RESERVE_BOARD_START, ACTION_TAKE_1_START,
    ACTION_TAKE_2_DIFF_START, ACTION_TAKE_2_SAME_START, ACTION_TAKE_3_DIFF_START, IDENTITY_PERM,
    PAIRS, TRIPLES, action_id_to_json, heuristic_action_id, json_to_action_id,
};
pub use models::{
    COLOR_CODES, COLOR_NAMES, Card, DEFAULT_WINNING_SCORE, InlineVec, MAX_RESERVED, MAX_TOKENS,
    NUM_COLORS, Noble, PlayerState, ReservedCard, SplendorMove, SplendorState, TurnPhase,
    parse_gem_color,
};
use models::compute_payment;
pub use encoding::{SPLENDOR_SPEC, SplendorSpec};
use rules::{ActionSummary, MoveOutcome};

// ======================================================================
// GameFactory & GameMatch Implementation
// ======================================================================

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

    fn default_config(&self) -> BTreeMap<String, Value> {
        BTreeMap::from([("target_score".to_string(), json!(DEFAULT_WINNING_SCORE))])
    }

    fn config_help(&self) -> BTreeMap<String, String> {
        BTreeMap::from([(
            "target_score".to_string(),
            format!("Points required to trigger the final round (5-30, default: {DEFAULT_WINNING_SCORE})"),
        )])
    }

    fn parse_config_option(
        &self,
        key: &str,
        raw_value: &Value,
    ) -> Result<(String, Value), RuleError> {
        if matches!(key.trim().to_lowercase().as_str(), "target_score" | "score" | "points") {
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
        Ok(Box::new(SplendorMatch::setup(player_ids, seed, config)?))
    }
}

#[derive(Clone)]
pub struct SplendorMatch {
    pub state: SplendorState,
    pub player_names: Vec<String>,
    pub purchased: Vec<Vec<Card>>,
    pub result: Option<Value>,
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

        let state = SplendorState::new_shuffled(num, winning_score, &mut rng);

        Ok(Self {
            state,
            player_names: order,
            purchased: vec![Vec::new(); num],
            result: None,
        })
    }

    #[inline]
    pub fn current_player_id(&self) -> Option<&str> {
        if self.state.is_over {
            None
        } else {
            self.player_names.get(self.state.current_idx).map(String::as_str)
        }
    }

    #[inline]
    pub fn player_idx(&self, name: &str) -> Option<usize> {
        self.player_names.iter().position(|n| n == name)
    }

    #[inline]
    pub fn player(&self, name: &str) -> Option<&PlayerState> {
        self.player_idx(name).and_then(|i| self.state.players.get(i))
    }

    #[inline]
    pub fn player_mut(&mut self, name: &str) -> Option<&mut PlayerState> {
        let idx = self.player_idx(name)?;
        self.state.players.get_mut(idx)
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
            .current_player_id()
            .ok_or_else(|| RuleError::new("No active player"))?;
        if player_id != current {
            return Err(RuleError::new(format!(
                "It is {current}'s turn, not {player_id}'s"
            )));
        }

        let actor_idx = self.state.current_idx;
        let mv = parse_json_move(action, self.state.phase)?;
        let outcome = self.state.apply_move(&mv)?;
        Ok(self.format_outcome(actor_idx, player_id, outcome))
    }

    fn format_outcome(
        &mut self,
        actor_idx: usize,
        player_id: &str,
        outcome: MoveOutcome,
    ) -> Vec<DomainEvent> {
        let mut events = Vec::new();
        match outcome.action {
            ActionSummary::TakeGems(delta) => {
                events.push(DomainEvent::new(
                    "take_gems",
                    format!("{player_id} took gems: {}.", format_tokens_list(&delta, 0)),
                ));
            }
            ActionSummary::Reserve {
                card,
                slot,
                got_gold,
                at_cap,
            } => {
                let desc = match slot {
                    Some(s) => format!(
                        "Tier-{} slot #{} ({}, {}pt)",
                        card.tier,
                        s + 1,
                        COLOR_CODES[card.bonus as usize],
                        card.points
                    ),
                    None => format!("a blind Tier-{} card from deck", card.tier),
                };
                let note = if got_gold {
                    " and gained 1 Gold (Y)"
                } else if at_cap {
                    " (at 10/10 token cap — no Gold gained)"
                } else {
                    " (no Gold left in bank)"
                };
                events.push(DomainEvent::new(
                    "reserve",
                    format!("{player_id} reserved {desc}{note}."),
                ));
            }
            ActionSummary::BuyBoard(card) => {
                if let Some(hist) = self.purchased.get_mut(actor_idx) {
                    hist.push(card);
                }
                events.push(DomainEvent::new(
                    "buy_card",
                    format!(
                        "{player_id} bought Tier-{} card (+{} bonus, +{} pt).",
                        card.tier, COLOR_CODES[card.bonus as usize], card.points
                    ),
                ));
            }
            ActionSummary::BuyReserved(card) => {
                if let Some(hist) = self.purchased.get_mut(actor_idx) {
                    hist.push(card);
                }
                events.push(DomainEvent::new(
                    "redeem_card",
                    format!(
                        "{player_id} redeemed reserved Tier-{} card (+{} bonus, +{} pt).",
                        card.tier, COLOR_CODES[card.bonus as usize], card.points
                    ),
                ));
            }
            ActionSummary::Pass => {
                events.push(DomainEvent::new("pass", format!("{player_id} passed their turn.")));
            }
            ActionSummary::Discard { gems, gold } => {
                events.push(DomainEvent::new(
                    "discard_gems",
                    format!("{player_id} discarded: {}.", format_tokens_list(&gems, gold)),
                ));
            }
            ActionSummary::ChooseNoble(noble) => {
                events.push(DomainEvent::new(
                    "noble_visit",
                    format!("{player_id} was visited by Noble {} (+{} pt)!", noble.id, noble.points),
                ));
            }
        }

        if outcome.entered_discard {
            let total = self.player(player_id).map(|p| p.total_tokens()).unwrap_or(0);
            events.push(DomainEvent::new(
                "discard_required",
                format!(
                    "{player_id} has {total} tokens and must discard {}.",
                    total.saturating_sub(MAX_TOKENS)
                ),
            ));
        }
        if let Some(noble) = outcome.claimed_noble {
            events.push(DomainEvent::new(
                "noble_visit",
                format!("{player_id} was visited by Noble {} (+{} pt)!", noble.id, noble.points),
            ));
        }
        if outcome.entered_choose_noble {
            let choices: Vec<String> = self
                .state
                .eligible_nobles
                .iter()
                .map(|&i| (i as usize + 1).to_string())
                .collect();
            events.push(DomainEvent::new(
                "choose_noble_required",
                format!(
                    "{player_id} qualifies for multiple nobles (#{}) and must choose one.",
                    choices.join(", ")
                ),
            ));
        }
        if outcome.triggered_final_round {
            events.push(DomainEvent::new(
                "final_round",
                format!(
                    "A player reached {}+ points! Finishing round {} so all players get equal turns.",
                    self.state.winning_score, self.state.round_num
                ),
            ));
        }
        if outcome.ended_game {
            events.extend(self.finalize_game());
        }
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
        self.result = Some(result.clone());
        vec![DomainEvent::with_payload("game_over", summary, result)]
    }

    fn build_rankings(&self) -> Vec<Value> {
        let mut entries: Vec<(&str, &PlayerState)> = self
            .player_names
            .iter()
            .map(String::as_str)
            .zip(self.state.players.iter())
            .collect();
        entries.sort_by(|(na, a), (nb, b)| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.purchased_count.cmp(&b.purchased_count))
                .then_with(|| na.cmp(nb))
        });
        entries
            .into_iter()
            .map(|(name, p)| {
                json!({
                    "name": name,
                    "score": p.score,
                    "purchased_count": p.purchased_count,
                    "nobles_count": p.nobles_count,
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
        self.player_names.clone()
    }

    fn current_actors(&self) -> Vec<String> {
        self.current_player_id()
            .map(|s| vec![s.to_string()])
            .unwrap_or_default()
    }

    fn legal_actions(&self, player_id: &str) -> Vec<LegalAction> {
        let Some(pidx) = self.player_idx(player_id) else {
            return Vec::new();
        };
        let mask = self.state.legal_mask_with_perm(pidx, &IDENTITY_PERM);
        let player = &self.state.players[pidx];
        (0..ACTION_DIM)
            .filter(|&a| mask[a])
            .map(|a| LegalAction {
                action: action_id_to_json(a),
                label: describe_action(&self.state, player, a),
            })
            .collect()
    }

    fn apply_action(&mut self, player_id: &str, action: &Value) -> Result<Vec<DomainEvent>, RuleError> {
        self.apply_action_sync(player_id, action)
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
        let mut out = vec![format!(
            "=== STATE: Round {}{final_tag} | Goal: {}pt | Phase: {} ===",
            s.round_num,
            s.winning_score,
            s.phase.as_str()
        )];

        let nobles: Vec<String> = s
            .nobles
            .iter()
            .enumerate()
            .map(|(i, n)| format!("#{}({}pt: {})", i + 1, n.points, format_vec_brief(&n.cost)))
            .collect();
        out.push(format!("Nobles: {}", nobles.join(", ")));

        let bank: Vec<String> = (0..NUM_COLORS)
            .map(|c| format!("{}:{}", COLOR_CODES[c], s.bank_gems[c]))
            .collect();
        out.push(format!("Bank: {} Y:{}", bank.join(" "), s.bank_gold));

        for tier in (1usize..=3usize).rev() {
            let cards: Vec<String> = s.board[tier - 1]
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    format!(
                        "#{}({} {}pt cost:{})",
                        i + 1,
                        COLOR_CODES[c.bonus as usize],
                        c.points,
                        format_vec_brief(&c.cost)
                    )
                })
                .collect();
            out.push(format!("Tier-{tier}: {}", cards.join(" | ")));
        }

        out.push("Players:".to_string());
        for (name, p) in self.player_names.iter().zip(s.players.iter()) {
            let you = if name == player_id { " (YOU)" } else { "" };
            out.push(format!(
                "  - {}{you}: {}pt ({}c) tokens={}/10 gems=[{} Y:{}] bonuses=[{}]",
                name,
                p.score,
                p.purchased_count,
                p.total_tokens(),
                format_vec_brief(&p.gems),
                p.gold,
                format_vec_brief(&p.bonuses)
            ));
        }
        out.join("\n")
    }

    fn heuristic_pick(&self, _player_id: &str, legal_actions: &[LegalAction]) -> usize {
        if legal_actions.len() <= 1 {
            return 0;
        }
        let target_id = heuristic_action_id(&self.state);
        legal_actions
            .iter()
            .position(|la| json_to_action_id(&la.action) == Some(target_id))
            .unwrap_or(0)
    }

    fn handle_timeout(&mut self, player_id: &str) -> Vec<DomainEvent> {
        if self.state.is_over || self.current_player_id() != Some(player_id) {
            return Vec::new();
        }
        let pidx = self.state.current_idx;
        let mv = match self.state.phase {
            TurnPhase::DiscardGems => {
                let p = &self.state.players[pidx];
                let mut need = p.total_tokens().saturating_sub(MAX_TOKENS);
                let mut gems = [0u32; NUM_COLORS];
                for c in 0..NUM_COLORS {
                    let take = (p.gems[c] as u32).min(need);
                    gems[c] = take;
                    need -= take;
                }
                let gold = (p.gold as u32).min(need);
                SplendorMove::Discard { gems, gold }
            }
            TurnPhase::ChooseNoble => SplendorMove::ChooseNoble {
                index: self.state.eligible_nobles[0] as usize,
            },
            TurnPhase::Main => SplendorMove::Pass,
        };

        let Ok(outcome) = self.state.apply_move(&mv) else {
            return Vec::new();
        };
        let mut events = self.format_outcome(pidx, player_id, outcome);
        if let Some(first) = events.first_mut() {
            match mv {
                SplendorMove::Discard { gems, gold } => {
                    first.event_type = "timeout_discard".to_string();
                    first.message = format!(
                        "{player_id} timed out; auto-discarded {}.",
                        format_tokens_list(&gems, gold)
                    );
                }
                SplendorMove::ChooseNoble { .. } => {
                    first.event_type = "timeout_noble".to_string();
                    first.message = format!("{player_id} timed out; auto-claimed noble.");
                }
                _ => {
                    first.event_type = "timeout_pass".to_string();
                    first.message = format!("{player_id} timed out and passed the turn.");
                }
            }
        }
        events
    }

    fn remove_player(&mut self, player_id: &str) -> Vec<DomainEvent> {
        if self.state.is_over {
            return Vec::new();
        }
        let Some(idx) = self.player_idx(player_id) else {
            return Vec::new();
        };

        let removed = self.state.players.remove(idx);
        self.player_names.remove(idx);
        self.purchased.remove(idx);
        for c in 0..NUM_COLORS {
            self.state.bank_gems[c] += removed.gems[c];
        }
        self.state.bank_gold += removed.gold;

        let mut events = vec![DomainEvent::new(
            "player_left",
            format!("{player_id} left the game (returned tokens to bank)."),
        )];

        if self.state.players.len() < 2 {
            self.state.is_over = true;
            self.state.phase = TurnPhase::Main;
            self.state.eligible_nobles.clear();
            let winners = self.player_names.clone();
            let summary = match winners.first() {
                Some(w) => format!("Game ended early (not enough players). Winner: {w}."),
                None => "Game ended with no remaining players.".to_string(),
            };
            let result = json!({
                "winners": winners,
                "reason": "forfeit",
                "rankings": self.build_rankings(),
                "summary": summary,
            });
            self.result = Some(result.clone());
            events.push(DomainEvent::with_payload("game_over", summary, result));
            return events;
        }

        if idx == self.state.current_idx {
            self.state.phase = TurnPhase::Main;
            self.state.eligible_nobles.clear();
            if idx == self.state.players.len() {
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
            .players
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let name = self.player_names[idx].as_str();
                let reserved: Vec<Value> = p
                    .reserved
                    .iter()
                    .map(|r| {
                        let visible = !r.blind || viewer_id == Some(name) || self.state.is_over;
                        if visible {
                            json!({
                                "tier": r.card.tier,
                                "cost": r.card.cost,
                                "bonus": r.card.bonus,
                                "points": r.card.points,
                                "hidden": false,
                                "blind": r.blind,
                            })
                        } else {
                            json!({ "hidden": true, "blind": true, "tier": r.card.tier })
                        }
                    })
                    .collect();
                let purchased_json: Vec<Value> = self
                    .purchased
                    .get(idx)
                    .map(|cards| cards.iter().map(Card::to_json).collect())
                    .unwrap_or_default();
                json!({
                    "name": name,
                    "score": p.score,
                    "gems": p.gems,
                    "gold": p.gold,
                    "total_tokens": p.total_tokens(),
                    "bonuses": p.bonuses,
                    "purchased_count": p.purchased_count,
                    "purchased": purchased_json,
                    "nobles_count": p.nobles_count,
                    "reserved": reserved,
                })
            })
            .collect();

        let excess = if self.state.phase == TurnPhase::DiscardGems {
            self.state
                .players
                .get(self.state.current_idx)
                .map(|p| p.total_tokens().saturating_sub(MAX_TOKENS))
                .unwrap_or(0)
        } else {
            0
        };

        json!({
            "game": "Splendor",
            "round": self.state.round_num,
            "winning_score": self.state.winning_score,
            "final_round": self.state.final_round,
            "phase": self.state.phase.as_str(),
            "current_player": self.current_player_id(),
            "excess_gems": excess,
            "eligible_nobles": self.state.eligible_nobles.iter().map(|&i| i as usize + 1).collect::<Vec<_>>(),
            "bank": { "gems": self.state.bank_gems, "gold": self.state.bank_gold },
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
            "result": self.result,
        })
    }

    fn is_over(&self) -> bool {
        self.state.is_over
    }

    fn get_result(&self) -> Option<Value> {
        self.result.clone()
    }

    fn neural_state(&self) -> Option<Box<dyn NeuralState>> {
        Some(Box::new(self.state))
    }
}

// ======================================================================
// JSON Parsing & Human-Readable Formatting Helpers
// ======================================================================

fn parse_json_move(action: &Value, phase: TurnPhase) -> Result<SplendorMove, RuleError> {
    let atype = action
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_lowercase();

    match atype.as_str() {
        "take_gems" => {
            let arr = action
                .get("colors")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    RuleError::new("Specify gem colors to take (e.g. take r u g, or take r r)")
                })?;
            let mut delta = [0u32; NUM_COLORS];
            for item in arr {
                let c = parse_gem_color(&value_to_token_str(item)?, false)?;
                delta[c] += 1;
            }
            Ok(SplendorMove::TakeGems(delta))
        }
        "reserve" => {
            let tier = parse_1based_field(action, "tier")?;
            match action.get("slot") {
                None | Some(Value::Null) => Ok(SplendorMove::ReserveBlind { tier }),
                Some(v) => Ok(SplendorMove::ReserveBoard {
                    tier,
                    slot: parse_1based_value(v, "slot")?,
                }),
            }
        }
        "buy_board" => Ok(SplendorMove::BuyBoard {
            tier: parse_1based_field(action, "tier")?,
            slot: parse_1based_field(action, "slot")?,
        }),
        "buy_reserved" => {
            let index = match action.get("index") {
                Some(v) if !v.is_null() => parse_1based_value(v, "index")?,
                _ => 0,
            };
            Ok(SplendorMove::BuyReserved { index })
        }
        "pass" => Ok(SplendorMove::Pass),
        "discard_gems" => {
            let arr = action
                .get("colors")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
                .ok_or_else(|| RuleError::new("Specify gem color(s) to discard"))?;
            let mut gems = [0u32; NUM_COLORS];
            let mut gold = 0u32;
            for item in arr {
                let c = parse_gem_color(&value_to_token_str(item)?, true)?;
                if c == NUM_COLORS {
                    gold += 1;
                } else {
                    gems[c] += 1;
                }
            }
            Ok(SplendorMove::Discard { gems, gold })
        }
        "choose_noble" => Ok(SplendorMove::ChooseNoble {
            index: parse_1based_field(action, "index")?,
        }),
        _ => match phase {
            TurnPhase::DiscardGems => Err(RuleError::new("Expected 'discard_gems' action")),
            TurnPhase::ChooseNoble => Err(RuleError::new("Expected 'choose_noble' action")),
            TurnPhase::Main => Err(RuleError::new(format!("Unknown action '{atype}'"))),
        },
    }
}

fn describe_action(state: &SplendorState, player: &PlayerState, a: usize) -> String {
    let cap_space = MAX_TOKENS.saturating_sub(player.total_tokens());
    let gold_suffix = if state.bank_gold > 0 && cap_space > 0 { ", +1 Gold" } else { "" };

    match a {
        0..=11 => {
            let (tier, slot) = (a / 4, a % 4);
            let card = state.board[tier][slot];
            let pay = compute_payment(player, &card)
                .map(|(g, y)| format_payment_brief(&g, y))
                .unwrap_or_default();
            format!(
                "buy Tier-{} #{} ({} +{}pt, pay {pay})",
                tier + 1,
                slot + 1,
                COLOR_CODES[card.bonus as usize],
                card.points
            )
        }
        12..=14 => {
            let idx = a - ACTION_BUY_RESERVED_START;
            let card = player.reserved[idx].card;
            let pay = compute_payment(player, &card)
                .map(|(g, y)| format_payment_brief(&g, y))
                .unwrap_or_default();
            format!(
                "redeem R{} (Tier-{} {} +{}pt, pay {pay})",
                idx + 1,
                card.tier,
                COLOR_CODES[card.bonus as usize],
                card.points
            )
        }
        15..=26 => {
            let rel = a - ACTION_RESERVE_BOARD_START;
            let (tier, slot) = (rel / 4, rel % 4);
            let card = state.board[tier][slot];
            format!(
                "reserve Tier-{} #{} ({} +{}pt{gold_suffix})",
                tier + 1,
                slot + 1,
                COLOR_CODES[card.bonus as usize],
                card.points
            )
        }
        27..=29 => format!(
            "reserve blind Tier-{} deck card{gold_suffix}",
            a - ACTION_RESERVE_BLIND_START + 1
        ),
        30..=34 => {
            let code = COLOR_CODES[a - ACTION_TAKE_2_SAME_START];
            format!("take {code} {code} (2 identical)")
        }
        35..=44 => {
            let (x, y, z) = TRIPLES[a - ACTION_TAKE_3_DIFF_START];
            format!("take {} {} {}", COLOR_CODES[x], COLOR_CODES[y], COLOR_CODES[z])
        }
        45..=54 => {
            let (x, y) = PAIRS[a - ACTION_TAKE_2_DIFF_START];
            format!("take {} {}", COLOR_CODES[x], COLOR_CODES[y])
        }
        55..=59 => format!("take {}", COLOR_CODES[a - ACTION_TAKE_1_START]),
        60 => "pass turn".to_string(),
        61..=65 => {
            let c = a - ACTION_DISCARD_COLOR_START;
            format!("discard 1 {} gem (currently hold {})", COLOR_CODES[c], player.gems[c])
        }
        66 => format!("discard 1 Y gold (currently hold {})", player.gold),
        67..=71 => {
            let idx = a - ACTION_CHOOSE_NOBLE_START;
            let n = &state.nobles[idx];
            format!("claim Noble #{} ({}, +{}pt)", idx + 1, n.id, n.points)
        }
        _ => "pass turn".to_string(),
    }
}

fn format_tokens_list(gems: &[u32; NUM_COLORS], gold: u32) -> String {
    let mut labels = Vec::new();
    for c in 0..NUM_COLORS {
        labels.extend(std::iter::repeat_n(COLOR_CODES[c], gems[c] as usize));
    }
    labels.extend(std::iter::repeat_n("Y", gold as usize));
    labels.join(" ")
}

fn format_payment_brief(paid_gems: &[u8; NUM_COLORS], paid_gold: u8) -> String {
    let mut parts: Vec<String> = (0..NUM_COLORS)
        .filter(|&c| paid_gems[c] > 0)
        .map(|c| format!("{}{}", paid_gems[c], COLOR_CODES[c]))
        .collect();
    if paid_gold > 0 {
        parts.push(format!("{paid_gold}Y"));
    }
    if parts.is_empty() { "FREE".to_string() } else { parts.join(" ") }
}

fn format_vec_brief(vec: &[u8; NUM_COLORS]) -> String {
    let parts: Vec<String> = (0..NUM_COLORS)
        .filter(|&c| vec[c] > 0)
        .map(|c| format!("{}{}", vec[c], COLOR_CODES[c]))
        .collect();
    if parts.is_empty() { "0".to_string() } else { parts.join(" ") }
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

fn parse_1based_value(val: &Value, field: &str) -> Result<usize, RuleError> {
    let n = parse_json_u32(val, field)? as usize;
    n.checked_sub(1)
        .ok_or_else(|| RuleError::new(format!("'{field}' must be >= 1")))
}

fn parse_1based_field(action: &Value, field: &str) -> Result<usize, RuleError> {
    let v = action
        .get(field)
        .ok_or_else(|| RuleError::new(format!("'{field}' must be an integer")))?;
    parse_1based_value(v, field)
}

fn value_to_token_str(val: &Value) -> Result<String, RuleError> {
    if let Some(s) = val.as_str() {
        Ok(s.to_string())
    } else if let Some(n) = val.as_u64() {
        Ok(n.to_string())
    } else {
        Err(RuleError::new("Gem colors must be strings or integers"))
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
        let actor = m.current_player_id().unwrap().to_string();
        m.player_mut(&actor).unwrap().gems = [3, 3, 2, 1, 0]; // 9/10 tokens

        let err3 = m
            .apply_action_sync(&actor, &json!({"type": "take_gems", "colors": ["w", "u", "g"]}))
            .unwrap_err();
        assert!(err3.0.contains("Cannot exceed 10 tokens"));
        assert_eq!(m.state.phase, TurnPhase::Main);
        assert_eq!(m.player(&actor).unwrap().total_tokens(), 9);
        assert_eq!(m.current_player_id(), Some(actor.as_str()));

        assert!(
            m.apply_action_sync(&actor, &json!({"type": "take_gems", "colors": ["w", "w"]}))
                .is_err()
        );

        m.apply_action_sync(&actor, &json!({"type": "take_gems", "colors": ["w"]}))
            .unwrap();
        assert_eq!(m.state.phase, TurnPhase::Main);
        assert_eq!(m.player(&actor).unwrap().total_tokens(), 10);
        assert_ne!(m.current_player_id(), Some(actor.as_str()));

        let next = m.current_player_id().unwrap().to_string();
        m.player_mut(&next).unwrap().gems = [2, 2, 2, 2, 2]; // 10/10
        assert!(
            m.apply_action_sync(&next, &json!({"type": "take_gems", "colors": ["w"]}))
                .is_err()
        );
        let gold_before = m.state.bank_gold;
        m.apply_action_sync(&next, &json!({"type": "reserve", "tier": 1, "slot": 1}))
            .unwrap();
        assert_eq!(m.state.phase, TurnPhase::Main);
        assert_eq!(m.player(&next).unwrap().total_tokens(), 10);
        assert_eq!(m.state.bank_gold, gold_before);
    }

    #[test]
    fn test_buy_card_applies_permanent_bonuses_and_gold() {
        let mut m =
            SplendorMatch::setup(&players(&["alice", "bob"]), Some(10), &BTreeMap::new()).unwrap();
        let actor = m.current_player_id().unwrap().to_string();
        m.state.board[0][0] = Card {
            tier: 1,
            cost: [3, 2, 0, 0, 0],
            bonus: 3,
            points: 1,
        };
        {
            let p = m.player_mut(&actor).unwrap();
            p.bonuses = [2, 0, 0, 0, 0];
            p.gems = [1, 1, 0, 0, 0];
            p.gold = 1;
        }
        let bank_before = m.state.bank_gems;
        let gold_before = m.state.bank_gold;

        m.apply_action_sync(&actor, &json!({"type": "buy_board", "tier": 1, "slot": 1}))
            .unwrap();
        let p = m.player(&actor).unwrap();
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
        let first = m.current_player_id().unwrap().to_string();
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
        let cfg = BTreeMap::from([("target_score".to_string(), json!(15))]);
        let mut m = SplendorMatch::setup(&players(&["alice", "bob"]), Some(5), &cfg).unwrap();
        let p1_id = m.player_names[0].clone();
        let p2_id = m.player_names[1].clone();

        m.state.nobles = InlineVec::from_slice(&[
            Noble { id: "N_A", cost: [3, 3, 0, 0, 0], points: 3 },
            Noble { id: "N_B", cost: [3, 0, 3, 0, 0], points: 3 },
        ]);
        {
            let p1 = m.player_mut(&p1_id).unwrap();
            p1.bonuses = [2, 3, 3, 0, 0];
            p1.score = 11;
            p1.purchased_count = 5;
        }
        m.state.board[0][0] = Card { tier: 1, cost: [0; 5], bonus: 0, points: 1 };

        m.apply_action_sync(&p1_id, &json!({"type": "buy_board", "tier": 1, "slot": 1})).unwrap();
        assert_eq!(m.state.phase, TurnPhase::ChooseNoble);

        m.apply_action_sync(&p1_id, &json!({"type": "choose_noble", "index": 2})).unwrap();
        assert!(m.state.final_round);
        assert!(!m.state.is_over);
        assert_eq!(m.current_player_id(), Some(p2_id.as_str()));

        {
            let p2 = m.player_mut(&p2_id).unwrap();
            p2.score = 15;
            p2.purchased_count = 4;
        }
        m.apply_action_sync(&p2_id, &json!({"type": "pass"})).unwrap();
        assert!(m.state.is_over);
        assert_eq!(m.get_result().unwrap()["winners"], json!([p2_id]));
    }

    #[test]
    fn test_legal_actions_are_all_executable() {
        let m = SplendorMatch::setup(&players(&["alice", "bob"]), Some(123), &BTreeMap::new())
            .unwrap();
        let actor = m.current_player_id().unwrap().to_string();
        let actions = m.legal_actions(&actor);
        assert!(actions.len() >= 15);
        for la in actions {
            let mut copy = m.clone();
            copy.apply_action_sync(&actor, &la.action)
                .unwrap_or_else(|e| panic!("Legal action '{}' failed: {e}", la.label));
        }
    }
}
