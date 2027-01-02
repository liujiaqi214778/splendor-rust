//! No-Limit Texas Hold'em `GameFactory` & `GameMatch` adapter (2–10 players).
//!
//! Module layout (mirrors `crates/games/splendor`):
//! - `models.rs`: cards, streets, seat state, side pots & action history
//! - `eval.rs`: pure-Rust bitboard 5/6/7-card hand evaluator (~20ns)
//! - `rules.rs`: 2–10P blinds, min-raise, incomplete all-in, side pots & match progression
//! - `encoding.rs`: 279-dim viewer-isolated obs, 8 discrete actions & `NeuralState`
//! - `bots.rs`: Random, CallStation, and Chen+MonteCarlo-Equity Heuristic baselines
//! - `training.rs`: `RnadGame` hook for generic DeepMind R-NaD self-play training

pub mod bots;
pub mod encoding;
pub mod eval;
pub mod models;
pub mod rules;
pub mod training;

use std::collections::BTreeMap;

use rand::SeedableRng;
use rand::rngs::StdRng;
use serde_json::{Value, json};

use boardgame_engine::{DomainEvent, GameFactory, GameMatch, LegalAction, NeuralState, RuleError};

use crate::bots::heuristic_action_id;
use crate::encoding::{
    ACT_ALL_IN, ACT_BET_33, ACT_BET_66, ACT_BET_100, ACT_BET_150, ACT_BET_250, ACT_CHECK_CALL,
    ACT_FOLD, action_id_to_move, legal_action_mask, move_to_json,
};
use crate::eval::{evaluate_7, hand_category_name};
pub use crate::models::{
    DEFAULT_MAX_HANDS, DEFAULT_SMALL_BLIND, DEFAULT_STARTING_CHIPS, HoldemMove, HoldemState,
    MAX_PLAYERS, MIN_PLAYERS, PlayerSeat, Street, card_rank, format_card_ascii, format_card_pretty,
};
use crate::rules::{apply_move, compute_side_pots, create_initial_state, remove_player_from_state};

pub struct HoldemFactory;

impl GameFactory for HoldemFactory {
    fn name(&self) -> &'static str {
        "TexasHoldem"
    }

    fn min_players(&self) -> usize {
        MIN_PLAYERS
    }

    fn max_players(&self) -> usize {
        MAX_PLAYERS
    }

    fn heuristic_bot_description(&self) -> String {
        "Built-in Hold'em heuristic bot (preflop + equity/pot-odds)".to_string()
    }

    fn default_config(&self) -> BTreeMap<String, Value> {
        BTreeMap::from([
            ("starting_chips".to_string(), json!(DEFAULT_STARTING_CHIPS)),
            ("small_blind".to_string(), json!(DEFAULT_SMALL_BLIND)),
            ("max_hands".to_string(), json!(DEFAULT_MAX_HANDS)),
        ])
    }

    fn config_help(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            (
                "starting_chips".to_string(),
                format!("Starting chip stack per seat (100-100000, default: {DEFAULT_STARTING_CHIPS})"),
            ),
            (
                "small_blind".to_string(),
                format!("Small blind amount; big blind = 2x SB (1-5000, default: {DEFAULT_SMALL_BLIND})"),
            ),
            (
                "max_hands".to_string(),
                "Max hands before chip-count settlement (0 = SNG until 1 player remains)".to_string(),
            ),
        ])
    }

    fn parse_config_option(
        &self,
        key: &str,
        raw_value: &Value,
    ) -> Result<(String, Value), RuleError> {
        match key.trim().to_lowercase().as_str() {
            "starting_chips" | "chips" | "stack" => {
                let v = parse_u32(raw_value, "starting_chips")?;
                if !(100..=100_000).contains(&v) {
                    return Err(RuleError::new("'starting_chips' must be between 100 and 100000"));
                }
                Ok(("starting_chips".to_string(), json!(v)))
            }
            "small_blind" | "sb" | "blind" => {
                let v = parse_u32(raw_value, "small_blind")?;
                if !(1..=5_000).contains(&v) {
                    return Err(RuleError::new("'small_blind' must be between 1 and 5000"));
                }
                Ok(("small_blind".to_string(), json!(v)))
            }
            "max_hands" | "hands" => {
                let v = parse_u32(raw_value, "max_hands")?;
                if v > 10_000 {
                    return Err(RuleError::new("'max_hands' must be <= 10000"));
                }
                Ok(("max_hands".to_string(), json!(v)))
            }
            _ => Err(RuleError::new(format!(
                "Unknown setting '{key}' (available: turn_timeout, starting_chips, small_blind, max_hands)"
            ))),
        }
    }

    fn create_match(
        &self,
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Box<dyn GameMatch>, RuleError> {
        Ok(Box::new(HoldemMatch::setup(player_ids, seed, config)?))
    }
}

#[derive(Clone)]
pub struct HoldemMatch {
    pub state: HoldemState,
}

impl HoldemMatch {
    pub fn setup(
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Self, RuleError> {
        let n = player_ids.len();
        if !(MIN_PLAYERS..=MAX_PLAYERS).contains(&n) {
            return Err(RuleError::new(format!(
                "TexasHoldem requires {MIN_PLAYERS}-{MAX_PLAYERS} players, got {n}"
            )));
        }
        let starting_chips = config
            .get("starting_chips")
            .and_then(|v| parse_u32(v, "starting_chips").ok())
            .unwrap_or(DEFAULT_STARTING_CHIPS);
        let small_blind = config
            .get("small_blind")
            .and_then(|v| parse_u32(v, "small_blind").ok())
            .unwrap_or(DEFAULT_SMALL_BLIND)
            .min(starting_chips / 4)
            .max(1);
        let max_hands = config
            .get("max_hands")
            .and_then(|v| parse_u32(v, "max_hands").ok())
            .unwrap_or(DEFAULT_MAX_HANDS);
        let actual_seed = seed.unwrap_or_else(|| {
            use rand::Rng;
            StdRng::from_os_rng().random()
        });
        let state = create_initial_state(
            player_ids,
            starting_chips,
            small_blind,
            max_hands,
            false,
            actual_seed,
        );
        Ok(Self { state })
    }

    fn parse_action_json(&self, seat_idx: usize, action: &Value) -> Result<HoldemMove, RuleError> {
        let typ = action["type"]
            .as_str()
            .ok_or_else(|| RuleError::new("Action must contain string field 'type'"))?
            .to_lowercase();
        match typ.as_str() {
            "fold" => {
                if self.state.to_call(seat_idx) == 0 {
                    // Treat accidental fold when free check is available as check
                    Ok(HoldemMove::CheckCall)
                } else {
                    Ok(HoldemMove::Fold)
                }
            }
            "check" | "call" | "check_call" => Ok(HoldemMove::CheckCall),
            "all_in" | "allin" => {
                if self.state.can_raise(seat_idx) {
                    Ok(HoldemMove::RaiseTo(self.state.max_raise_to(seat_idx)))
                } else {
                    Ok(HoldemMove::CheckCall)
                }
            }
            "bet" | "raise" | "raise_to" => {
                let raw = action
                    .get("amount")
                    .ok_or_else(|| RuleError::new("Missing 'amount' for bet/raise"))?;
                let amt = parse_u32(raw, "amount")?;
                Ok(HoldemMove::RaiseTo(amt))
            }
            other => Err(RuleError::new(format!("Unknown TexasHoldem action '{other}'"))),
        }
    }
}

impl GameMatch for HoldemMatch {
    fn game_name(&self) -> &'static str {
        "TexasHoldem"
    }

    fn player_order(&self) -> Vec<String> {
        self.state.players.iter().map(|p| p.id.clone()).collect()
    }

    fn current_actors(&self) -> Vec<String> {
        if self.state.is_over {
            return Vec::new();
        }
        self.state
            .current_player_id()
            .map(|s| vec![s.to_string()])
            .unwrap_or_default()
    }

    fn legal_actions(&self, player_id: &str) -> Vec<LegalAction> {
        if self.state.is_over || self.state.current_player_id() != Some(player_id) {
            return Vec::new();
        }
        let idx = self.state.current_idx;
        let mask = legal_action_mask(&self.state, idx);
        let to_call = self.state.to_call(idx);
        let mut out = Vec::new();
        for (aid, &ok) in mask.iter().enumerate() {
            if !ok {
                continue;
            }
            let mv = action_id_to_move(&self.state, idx, aid);
            let label = match (aid, mv) {
                (ACT_FOLD, _) => "Fold".to_string(),
                (ACT_CHECK_CALL, _) if to_call == 0 => "Check".to_string(),
                (ACT_CHECK_CALL, _) => format!("Call {to_call}"),
                (ACT_ALL_IN, HoldemMove::RaiseTo(t)) => format!("All-in ({t})"),
                (ACT_BET_33..=ACT_BET_250, HoldemMove::RaiseTo(t)) => {
                    let tag = match aid {
                        ACT_BET_33 => "33% pot",
                        ACT_BET_66 => "66% pot",
                        ACT_BET_100 => "100% pot",
                        ACT_BET_150 => "150% pot",
                        _ => "250% pot",
                    };
                    format!("Raise to {t} ({tag})")
                }
                _ => "Check/Call".to_string(),
            };
            out.push(LegalAction {
                action: move_to_json(mv),
                label,
            });
        }
        out
    }

    fn apply_action(&mut self, player_id: &str, action: &Value) -> Result<Vec<DomainEvent>, RuleError> {
        if self.state.is_over {
            return Err(RuleError::new("Match has already ended"));
        }
        if self.state.current_player_id() != Some(player_id) {
            return Err(RuleError::new("Not your turn"));
        }
        let idx = self.state.current_idx;
        let mv = self.parse_action_json(idx, action)?;
        let res = apply_move(&mut self.state, mv)?;

        let mut events = vec![DomainEvent::new("holdem.action", res.description)];
        if let Some(hs) = res.hand_summary {
            events.push(DomainEvent::new("holdem.hand_settled", hs.summary_text));
        }
        if res.match_finished {
            events.push(DomainEvent::new(
                "holdem.match_ended",
                format!("Match finished! Winner(s): {}", self.state.winners.join(", ")),
            ));
        }
        Ok(events)
    }

    fn handle_timeout(&mut self, player_id: &str) -> Vec<DomainEvent> {
        if self.state.is_over || self.state.current_player_id() != Some(player_id) {
            return Vec::new();
        }
        let idx = self.state.current_idx;
        let mv = if self.state.to_call(idx) == 0 {
            HoldemMove::CheckCall
        } else {
            HoldemMove::Fold
        };
        let mut events = vec![DomainEvent::new(
            "holdem.timeout",
            format!("{player_id} timed out (auto {})", if matches!(mv, HoldemMove::Fold) { "fold" } else { "check" }),
        )];
        if let Ok(res) = apply_move(&mut self.state, mv)
            && let Some(hs) = res.hand_summary
        {
            events.push(DomainEvent::new("holdem.hand_settled", hs.summary_text));
        }
        events
    }

    fn remove_player(&mut self, player_id: &str) -> Vec<DomainEvent> {
        if remove_player_from_state(&mut self.state, player_id) {
            vec![DomainEvent::new(
                "holdem.player_left",
                format!("{player_id} left the table and forfeited their stack."),
            )]
        } else {
            Vec::new()
        }
    }

    fn get_view(&self, viewer_id: Option<&str>) -> Value {
        let st = &self.state;
        let cur = st.current_idx;
        let pots = compute_side_pots(&st.players);
        let viewer_idx = viewer_id.and_then(|v| st.player_idx(v));

        let players_json: Vec<Value> = st
            .players
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let show_hole = p.has_hole && (viewer_idx == Some(i) || st.is_over);
                let hole_json = if show_hole {
                    json!([
                        { "id": p.hole[0], "code": format_card_ascii(p.hole[0]), "label": format_card_pretty(p.hole[0]) },
                        { "id": p.hole[1], "code": format_card_ascii(p.hole[1]), "label": format_card_pretty(p.hole[1]) }
                    ])
                } else if p.has_hole && p.in_hand() {
                    json!([
                        { "hidden": true },
                        { "hidden": true }
                    ])
                } else {
                    json!([])
                };
                let hand_rank_json = if show_hole {
                    let rank_str = if st.board.len() >= 3 {
                        hand_category_name(evaluate_7(p.hole, &st.board))
                    } else if card_rank(p.hole[0]) == card_rank(p.hole[1]) {
                        "Pocket Pair"
                    } else {
                        "High Card"
                    };
                    json!(rank_str)
                } else {
                    Value::Null
                };
                let last_action = if p.eliminated {
                    "Out".to_string()
                } else if p.folded {
                    "Folded".to_string()
                } else if p.all_in {
                    "All-in".to_string()
                } else if let Some((rec_idx, rec)) = st
                    .action_history
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, r)| r.seat == i as u8 && r.street == st.street as u8)
                {
                    match rec.kind {
                        0 => "Folded".to_string(),
                        1 => {
                            if p.street_bet == 0 || rec.size_ratio_q100 == 0 {
                                "Check".to_string()
                            } else {
                                format!("Call {}", p.street_bet)
                            }
                        }
                        2 => {
                            let had_prior_bet = st.street == Street::Preflop
                                || st.action_history[..rec_idx].iter().any(|r| {
                                    r.street == st.street as u8 && (r.kind == 2 || r.kind == 3)
                                });
                            if had_prior_bet {
                                format!("Raise {}", p.street_bet)
                            } else {
                                format!("Bet {}", p.street_bet)
                            }
                        }
                        3 => "All-in".to_string(),
                        _ => String::new(),
                    }
                } else if st.street == Street::Preflop && i == st.sb_idx && p.street_bet > 0 {
                    format!("SB {}", p.street_bet)
                } else if st.street == Street::Preflop && i == st.bb_idx && p.street_bet > 0 {
                    format!("BB {}", p.street_bet)
                } else {
                    String::new()
                };
                json!({
                    "seat": i + 1,
                    "name": p.id,
                    "chips": p.chips,
                    "street_bet": p.street_bet,
                    "total_committed": p.total_committed,
                    "folded": p.folded,
                    "all_in": p.all_in,
                    "eliminated": p.eliminated,
                    "is_button": i == st.button_idx,
                    "is_sb": i == st.sb_idx,
                    "is_bb": i == st.bb_idx,
                    "last_action": last_action,
                    "hand_rank": hand_rank_json,
                    "hole": hole_json,
                })
            })
            .collect();

        let board_json: Vec<Value> = st
            .board
            .iter()
            .map(|&c| {
                json!({
                    "id": c,
                    "code": format_card_ascii(c),
                    "label": format_card_pretty(c),
                })
            })
            .collect();

        let last_hand_json = st.last_hand.as_ref().map(|lh| {
            json!({
                "hand_num": lh.hand_num,
                "summary": lh.summary_text,
                "board": lh.board.iter().map(|&c| format_card_pretty(c)).collect::<Vec<_>>(),
                "showdown": lh.showdown_cards.iter().map(|(s, h, cat)| {
                    json!({
                        "name": st.players[*s].id,
                        "cards": [format_card_pretty(h[0]), format_card_pretty(h[1])],
                        "hand": cat,
                    })
                }).collect::<Vec<_>>(),
            })
        });

        let to_call = if !st.is_over && st.players[cur].can_act() {
            st.to_call(cur)
        } else {
            0
        };
        let can_raise = !st.is_over && st.can_raise(cur);
        let min_raise_to = if can_raise { st.min_raise_to(cur) } else { 0 };
        let max_raise_to = if can_raise { st.max_raise_to(cur) } else { 0 };

        json!({
            "game": "TexasHoldem",
            "hand_num": st.hand_num,
            "max_hands": st.max_hands,
            "street": st.street.as_str(),
            "phase": st.street.as_str(),
            "small_blind": st.small_blind,
            "big_blind": st.big_blind,
            "pot": st.pot,
            "side_pots": pots.iter().map(|sp| json!({
                "amount": sp.amount,
                "eligible": sp.eligible_seats.iter().map(|&s| st.players[s].id.clone()).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "current_bet": st.current_bet,
            "min_raise": st.min_raise,
            "to_call": to_call,
            "can_raise": can_raise,
            "min_raise_to": min_raise_to,
            "max_raise_to": max_raise_to,
            "current_player": st.current_player_id().unwrap_or("-"),
            "board": board_json,
            "players": players_json,
            "last_hand": last_hand_json,
            "is_over": st.is_over,
            "winners": st.winners,
        })
    }

    fn is_over(&self) -> bool {
        self.state.is_over
    }

    fn get_result(&self) -> Option<Value> {
        if !self.state.is_over {
            return None;
        }
        let mut standings: Vec<Value> = self
            .state
            .players
            .iter()
            .map(|p| json!({ "name": p.id, "chips": p.chips }))
            .collect();
        standings.sort_by(|a, b| b["chips"].as_u64().cmp(&a["chips"].as_u64()));
        Some(json!({
            "winners": self.state.winners,
            "standings": standings,
            "hands_played": self.state.hand_num,
            "summary": format!(
                "Texas Hold'em finished after {} hand(s)! Winner(s): {}",
                self.state.hand_num,
                self.state.winners.join(", ")
            ),
        }))
    }

    fn bot_rules_prompt(&self) -> String {
        "You are a skilled No-Limit Texas Hold'em poker player. Balance value betting, pot odds, position, and occasional bluffs. Pick the best numbered Legal Action and respond ONLY with the required JSON schema.".to_string()
    }

    fn heuristic_pick(&self, player_id: &str, legal_actions: &[LegalAction]) -> usize {
        if legal_actions.is_empty() || self.state.current_player_id() != Some(player_id) {
            return 0;
        }
        let mut rng = StdRng::from_os_rng();
        let aid = heuristic_action_id(&self.state, &mut rng);
        let chosen_json = move_to_json(action_id_to_move(&self.state, self.state.current_idx, aid));
        legal_actions
            .iter()
            .position(|la| la.action == chosen_json)
            .unwrap_or(0)
    }

    fn neural_state(&self) -> Option<Box<dyn NeuralState>> {
        Some(Box::new(self.state.clone()))
    }
}

fn parse_u32(val: &Value, field: &str) -> Result<u32, RuleError> {
    if let Some(n) = val.as_u64() {
        u32::try_from(n).map_err(|_| RuleError::new(format!("'{field}' out of range")))
    } else if let Some(s) = val.as_str() {
        s.trim()
            .parse::<u32>()
            .map_err(|_| RuleError::new(format!("'{field}' must be a positive integer")))
    } else {
        Err(RuleError::new(format!("'{field}' must be an integer")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use boardgame_engine::{RnadEvalEngine, RnadRolloutEngine};
    use crate::training::HoldemRnadGame;

    #[test]
    fn match_view_isolates_hole_cards_for_each_player_and_spectators() {
        let players = vec!["Alice".into(), "Bob".into(), "Carol".into()];
        let m = HoldemMatch::setup(&players, Some(123), &BTreeMap::new()).unwrap();

        let v_alice = m.get_view(Some("Alice"));
        assert!(v_alice["players"][0]["hole"][0]["code"].is_string());
        assert!(v_alice["players"][0]["hand_rank"].is_string());
        assert_eq!(v_alice["players"][1]["hole"][0]["hidden"], true);
        assert!(v_alice["players"][1]["hand_rank"].is_null());
        assert_eq!(v_alice["players"][2]["hole"][0]["hidden"], true);
        assert!(v_alice["players"][2]["hand_rank"].is_null());

        let v_spec = m.get_view(None);
        for i in 0..3 {
            assert_eq!(v_spec["players"][i]["hole"][0]["hidden"], true);
            assert!(v_spec["players"][i]["hand_rank"].is_null());
        }
    }

    #[test]
    fn rnad_rollout_and_eval_engines_run_cleanly_for_2p_and_10p() {
        for np in [2usize, 6, 10] {
            let mut pool = RnadRolloutEngine::<HoldemRnadGame>::new(16, np, 42).unwrap();
            let mut total_eps = 0usize;
            for _ in 0..40 {
                let (obs, mask) = pool.current_obs_and_mask();
                assert_eq!(obs.len(), 16 * encoding::OBS_DIM);
                let mut actions = Vec::with_capacity(16);
                let mut probs = Vec::with_capacity(16);
                for i in 0..16 {
                    let row = &mask[i * encoding::ACTION_DIM..(i + 1) * encoding::ACTION_DIM];
                    let act = row.iter().position(|&ok| ok).unwrap_or(1) as i64;
                    actions.push(act);
                    probs.push(0.5);
                }
                let batch = pool.step(&actions, &probs).unwrap();
                total_eps += batch.completed_episodes;
            }
            assert!(total_eps > 0, "must complete hands for {np}P");
        }

        let mut ev = RnadEvalEngine::<HoldemRnadGame>::new(8, 2, "heuristic", 77).unwrap();
        while !ev.is_done() {
            let (_obs, mask, _is_hero) = ev.pending_batch();
            let m = ev.pending_count();
            let acts: Vec<i64> = (0..m)
                .map(|i| {
                    let row = &mask[i * encoding::ACTION_DIM..(i + 1) * encoding::ACTION_DIM];
                    row.iter().position(|&ok| ok).unwrap_or(1) as i64
                })
                .collect();
            ev.apply_actions(&acts).unwrap();
        }
        assert_eq!(ev.summary().total_hands, 16);
    }

    #[test]
    fn rnad_step_packed_into_and_f16_match_reference() {
        let num_envs = 12;
        let num_players = 6;
        let mut ref_pool = RnadRolloutEngine::<HoldemRnadGame>::new(num_envs, num_players, 99).unwrap();
        let mut f32_pool = RnadRolloutEngine::<HoldemRnadGame>::new(num_envs, num_players, 99).unwrap();
        let mut f16_pool = RnadRolloutEngine::<HoldemRnadGame>::new(num_envs, num_players, 99).unwrap();

        let mut obs_f32 = vec![0.0f32; num_envs * encoding::OBS_DIM];
        let mut mask_f32 = vec![false; num_envs * encoding::ACTION_DIM];
        f32_pool
            .write_current_obs_and_mask_into(&mut obs_f32, &mut mask_f32)
            .unwrap();

        let mut obs_f16 = vec![0u16; num_envs * encoding::OBS_DIM];
        let mut mask_f16 = vec![false; num_envs * encoding::ACTION_DIM];
        f16_pool
            .write_current_obs_and_mask_into_f16(&mut obs_f16, &mut mask_f16)
            .unwrap();

        let (ref_obs, ref_mask) = ref_pool.current_obs_and_mask();
        assert_eq!(obs_f32, ref_obs);
        assert_eq!(mask_f32, ref_mask);
        assert_eq!(mask_f16, ref_mask);
        for (&bits, &v) in obs_f16.iter().zip(&ref_obs) {
            let dec = half::f16::from_bits(bits).to_f32();
            assert!((dec - v).abs() <= 1e-2, "f16 init mismatch: dec={dec}, ref={v}");
        }

        for step_i in 0..30 {
            let (_obs_ref, mask_ref) = ref_pool.current_obs_and_mask();
            let mut actions = Vec::with_capacity(num_envs);
            let mut probs = Vec::with_capacity(num_envs);
            let mut packed = Vec::with_capacity(num_envs * 2);
            for i in 0..num_envs {
                let row = &mask_ref[i * encoding::ACTION_DIM..(i + 1) * encoding::ACTION_DIM];
                let legal: Vec<usize> = row.iter().enumerate().filter_map(|(a, &ok)| ok.then_some(a)).collect();
                let act = legal[(step_i + i) % legal.len()] as i64;
                let prob = 0.25 + ((i % 4) as f32) * 0.15;
                actions.push(act);
                probs.push(prob);
                packed.push(act as f32);
                packed.push(prob);
            }

            let b_ref = ref_pool.step(&actions, &probs).unwrap();
            let b_f32 = f32_pool.step_packed_into(&packed, &mut obs_f32, &mut mask_f32).unwrap();
            let b_f16 = f16_pool
                .step_packed_into_f16(&packed, &mut obs_f16, &mut mask_f16)
                .unwrap();

            let (next_ref_obs, next_ref_mask) = ref_pool.current_obs_and_mask();
            assert_eq!(obs_f32, next_ref_obs);
            assert_eq!(mask_f32, next_ref_mask);
            assert_eq!(mask_f16, next_ref_mask);
            for (&bits, &v) in obs_f16.iter().zip(&next_ref_obs) {
                let dec = half::f16::from_bits(bits).to_f32();
                assert!((dec - v).abs() <= 1e-2, "f16 step mismatch: dec={dec}, ref={v}");
            }

            for b in [&b_f32, &b_f16] {
                assert_eq!(b.num_steps, b_ref.num_steps);
                assert_eq!(b.completed_episodes, b_ref.completed_episodes);
                assert_eq!(b.obs, b_ref.obs);
                assert_eq!(b.mask, b_ref.mask);
                assert_eq!(b.actions, b_ref.actions);
                assert_eq!(b.behav_probs, b_ref.behav_probs);
                assert_eq!(b.seats, b_ref.seats);
                assert_eq!(b.episode_ids, b_ref.episode_ids);
                assert_eq!(b.rewards, b_ref.rewards);
            }
        }
    }
}
