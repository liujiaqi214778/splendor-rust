//! Facade re-exporting Splendor AI encoding (`encoding.rs`) and built-in bots (`bots.rs`).

pub use boardgame_engine::{LeafValue, relative_seat_values};
pub use crate::bots::*;
pub use crate::encoding::*;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rand::prelude::IndexedRandom;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use boardgame_engine::{GameMatch, GumbelConfig, MAX_SEATS, run_determinized_gumbel_mcts};
    use crate::SplendorMatch;
    use crate::models::{Card, MAX_TOKENS, NUM_COLORS, SplendorState, TurnPhase};

    fn make_match(seed: u64, n: usize) -> SplendorMatch {
        let players: Vec<String> = (0..n).map(|i| format!("p{i}")).collect();
        SplendorMatch::setup(&players, Some(seed), &BTreeMap::new()).unwrap()
    }

    fn physically_permute_state(state: &SplendorState, perm: &[usize; NUM_COLORS]) -> SplendorState {
        let inv = invert_perm(perm);
        let perm_arr = |arr: &[u8; NUM_COLORS]| -> [u8; NUM_COLORS] {
            std::array::from_fn(|nc| arr[inv[nc]])
        };
        let perm_card = |c: &Card| Card {
            tier: c.tier,
            cost: perm_arr(&c.cost),
            bonus: perm[c.bonus as usize] as u8,
            points: c.points,
        };

        let mut s = *state;
        s.bank_gems = perm_arr(&state.bank_gems);
        for t in 0..3 {
            s.decks[t] = state.decks[t].iter().map(perm_card).collect();
            s.board[t] = state.board[t].iter().map(perm_card).collect();
        }
        for n in &mut s.nobles {
            n.cost = perm_arr(&n.cost);
        }
        for p in &mut s.players {
            p.gems = perm_arr(&p.gems);
            p.bonuses = perm_arr(&p.bonuses);
            for r in &mut p.reserved {
                r.card = perm_card(&r.card);
            }
        }
        s
    }

    #[test]
    fn test_color_permutation_equivariance_exact() {
        let mut rng = StdRng::seed_from_u64(12345);
        let mut m = make_match(77, 3);
        for _ in 0..25 {
            if m.state.is_over {
                break;
            }
            let a = heuristic_action_id(&m.state);
            apply_action_id(&mut m.state, a).unwrap();
        }
        let actor_idx = m.state.current_idx;

        for _ in 0..10 {
            let perm = random_color_perm(&mut rng);
            let enc_virtual = encode_observation_by_idx(&m.state, actor_idx, &perm);
            let phys = physically_permute_state(&m.state, &perm);
            assert_eq!(enc_virtual, encode_observation(&phys, actor_idx));

            let mask_virtual = legal_action_mask_with_perm(&m.state, actor_idx, &perm);
            let mask_phys = legal_action_mask(&phys, actor_idx);
            assert_eq!(mask_virtual, mask_phys);

            let orig_mask = legal_action_mask(&m.state, actor_idx);
            for a in 0..ACTION_DIM {
                assert_eq!(orig_mask[a], mask_phys[permute_action_id(a, &perm)]);
            }
        }
    }

    #[test]
    fn test_fast_kernel_100_percent_parity_with_json_engine() {
        let mut rng = StdRng::seed_from_u64(999);
        for num_players in [2, 3, 4] {
            let mut m_json = make_match(100 + num_players as u64, num_players);
            let mut m_fast = m_json.clone();

            for _ in 0..250 {
                if m_json.state.is_over {
                    assert!(m_fast.state.is_over);
                    break;
                }
                let actor = m_json.current_player_id().unwrap().to_string();
                let actor_idx = m_fast.state.current_idx;
                let json_legals = m_json.legal_actions(&actor);
                let fast_mask = legal_action_mask(&m_fast.state, actor_idx);
                let mut from_json_mask = [false; ACTION_DIM];
                for la in &json_legals {
                    from_json_mask[json_to_action_id(&la.action).unwrap()] = true;
                }
                assert_eq!(fast_mask, from_json_mask);

                let legal_ids: Vec<usize> = (0..ACTION_DIM).filter(|&a| fast_mask[a]).collect();
                let chosen = if rng.random_bool(0.55) {
                    heuristic_action_id(&m_fast.state)
                } else {
                    *legal_ids.choose(&mut rng).unwrap()
                };
                m_json.apply_action_sync(&actor, &action_id_to_json(chosen)).unwrap();
                apply_action_id(&mut m_fast.state, chosen).unwrap();

                assert_eq!(m_json.state.bank_gems, m_fast.state.bank_gems);
                assert_eq!(m_json.state.bank_gold, m_fast.state.bank_gold);
                assert_eq!(m_json.state.board, m_fast.state.board);
                assert_eq!(m_json.state.nobles, m_fast.state.nobles);
                assert_eq!(m_json.state.phase, m_fast.state.phase);
                assert_eq!(m_json.state.round_num, m_fast.state.round_num);
                assert_eq!(m_json.state.current_idx, m_fast.state.current_idx);
                assert_eq!(m_json.state.is_over, m_fast.state.is_over);
                for (pj, pf) in m_json.state.players.iter().zip(&m_fast.state.players) {
                    assert_eq!((pj.score, pj.gems, pj.gold, pj.bonuses), (pf.score, pf.gems, pf.gold, pf.bonuses));
                    assert_eq!(pj.reserved, pf.reserved);
                }
            }
        }
    }

    #[test]
    fn test_hidden_information_isolation_and_determinization() {
        let mut m = make_match(42, 2);

        apply_action_id(&mut m.state, ACTION_RESERVE_BLIND_START + 1).unwrap();
        assert_eq!(m.state.players[0].reserved.len(), 1);
        assert!(m.state.players[0].reserved[0].blind);

        let obs_before = encode_observation(&m.state, 1);
        let mut tampered = m.state;
        tampered.players[0].reserved[0].card.points = 5;
        tampered.players[0].reserved[0].card.cost = [7, 0, 0, 0, 0];
        assert_eq!(obs_before, encode_observation(&tampered, 1));

        let mut rng = StdRng::seed_from_u64(7);
        let det = determinize_by_idx(&m.state, 1, &mut rng);
        assert_eq!(obs_before, encode_observation(&det, 1));
    }

    #[test]
    fn test_determinized_mcts_respects_hard_token_cap() {
        let mut m = make_match(2026, 2);
        let actor_idx = m.state.current_idx;
        m.state.players[actor_idx].gems = [2, 2, 2, 2, 1];

        let mut rng = StdRng::seed_from_u64(11);
        let cfg = GumbelConfig { num_sims: 24, max_considered: 6, add_gumbel: false, ..GumbelConfig::default() };
        let mask = legal_action_mask(&m.state, actor_idx);
        assert!((ACTION_TAKE_2_SAME_START..ACTION_TAKE_1_START).all(|a| !mask[a]));
        assert!((ACTION_TAKE_1_START..ACTION_PASS).any(|a| mask[a]));

        let chosen = run_determinized_gumbel_mcts(&m.state, cfg, 2, &mut rng, |_obs, bsz| {
            (vec![0.0f32; bsz * ACTION_DIM], vec![0.0f32; bsz * MAX_SEATS])
        });
        assert!(mask[chosen]);
        apply_action_id(&mut m.state, chosen).unwrap();
        assert!(m.state.players[actor_idx].total_tokens() <= MAX_TOKENS);
        assert_eq!(m.state.phase, TurnPhase::Main);
    }

    #[test]
    fn test_multiplayer_zero_mean_payoffs_and_per_seat_mcts() {
        let mut m = make_match(99, 4);
        m.state.players[0].score = 16;
        m.state.players[1].score = 14;
        m.state.players[2].score = 11;
        m.state.players[3].score = 7;

        let pure = terminal_values(&m.state);
        assert!((pure[0] - 1.0).abs() < 1e-5);
        assert!((pure[1] + 1.0 / 3.0).abs() < 1e-5);
        assert!(pure.iter().sum::<f32>().abs() < 1e-5);

        let rel1 = relative_seat_values::<MAX_PLAYERS>(&pure, 1);
        assert!((rel1[3] - 1.0).abs() < 1e-5);
        assert!((rel1[0] + 1.0 / 3.0).abs() < 1e-5);

        let fresh = make_match(123, 4);
        let mask = legal_action_mask(&fresh.state, fresh.state.current_idx);
        let mut rng = StdRng::seed_from_u64(5);
        let cfg = GumbelConfig { num_sims: 20, max_considered: 6, add_gumbel: false, ..GumbelConfig::default() };
        let chosen = run_determinized_gumbel_mcts(&fresh.state, cfg, 2, &mut rng, |_obs, bsz| {
            let mut vals = Vec::with_capacity(bsz * MAX_SEATS);
            for _ in 0..bsz {
                vals.extend_from_slice(&[0.4, -0.1, -0.15, -0.15]);
            }
            (vec![0.0f32; bsz * ACTION_DIM], vals)
        });
        assert!(mask[chosen]);
    }
}
