//! Unit and optional ONNX benchmark tests for `bot`.

use std::time::Duration;

use super::{BotAgent, OllamaBot};

#[test]
fn test_ollama_bot_reset_match_state_clears_last_plan() {
    let bot = OllamaBot::new(
        reqwest::Client::new(),
        "http://127.0.0.1:1".to_string(),
        "qwen3:8b".to_string(),
        Duration::from_secs(1),
    );
    *bot.last_plan.lock().unwrap() = Some("Focus on blue/white engine".to_string());
    assert!(bot.last_plan.lock().unwrap().is_some());

    bot.reset_match_state();
    assert!(bot.last_plan.lock().unwrap().is_none());
}

#[cfg(feature = "builtin-games")]
pub(super) struct OnnxBenchConfig {
    pub model_path: std::path::PathBuf,
    pub model_stem: String,
    pub opp: String,
    pub opp_model_path: Option<std::path::PathBuf>,
    pub num_players: usize,
    pub num_games: usize,
    pub mcts_sims: usize,
}

#[cfg(feature = "builtin-games")]
impl OnnxBenchConfig {
    fn resolve_path(raw: &str, env_name: &str) -> std::path::PathBuf {
        let direct = std::path::PathBuf::from(raw);
        if direct.is_file() {
            return direct;
        }
        let from_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(raw);
        assert!(from_root.is_file(), "{env_name}='{raw}' not found");
        from_root
    }

    /// Parses the shared ONNX benchmark config from environment variables.
    /// Requires all 5 vars: `TEST_ONNX_MODEL`, `BENCH_OPP`, `BENCH_PLAYERS`, `BENCH_GAMES`,
    /// `TEST_MCTS_SIMS`. Returns `None` if any is absent so normal `cargo test` skips cleanly.
    pub(super) fn from_env() -> Option<Self> {
        let model_raw = std::env::var("TEST_ONNX_MODEL").ok()?;
        let opp = std::env::var("BENCH_OPP").ok()?;
        let num_players: usize = std::env::var("BENCH_PLAYERS").ok()?.parse().ok()?;
        let num_games: usize = std::env::var("BENCH_GAMES").ok()?.parse().ok()?;
        let mcts_sims: usize = std::env::var("TEST_MCTS_SIMS").ok()?.parse().ok()?;

        let model_path = Self::resolve_path(&model_raw, "TEST_ONNX_MODEL");
        let model_stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("splendor_onnx")
            .to_string();
        let opp_model_path = opp
            .ends_with(".onnx")
            .then(|| Self::resolve_path(&opp, "BENCH_OPP"));

        Some(Self {
            model_path,
            model_stem,
            opp,
            opp_model_path,
            num_players: num_players.clamp(2, 4),
            num_games,
            mcts_sims,
        })
    }
}

#[cfg(feature = "builtin-games")]
mod onnx_tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    use boardgame_engine::LeafValue;
    use boardgame_splendor::SplendorMatch;
    use boardgame_splendor::ai::{
        ACTION_DIM, apply_action_id, encode_observation, heuristic_action_id,
        heuristic_mcts_action_id, legal_action_mask, strong_heuristic_action_id, terminal_values,
    };
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use serde_json::json;

    use super::super::OnnxMctsBot;
    use super::OnnxBenchConfig;

    #[test]
    fn test_onnx_mcts_bot_loads_and_plays_legal_moves() {
        let bench_cfg = OnnxBenchConfig::from_env();
        let model_path = if let Some(cfg) = &bench_cfg {
            cfg.model_path.clone()
        } else if let Ok(raw) = std::env::var("TEST_ONNX_MODEL") {
            OnnxBenchConfig::resolve_path(&raw, "TEST_ONNX_MODEL")
        } else {
            let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/splendor");
            let mut found = None;
            if let Ok(entries) = std::fs::read_dir(&models_dir) {
                let mut onnx_files: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
                    })
                    .collect();
                onnx_files.sort();
                found = onnx_files
                    .iter()
                    .find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|s| s.starts_with("splendor_az_p2"))
                    })
                    .cloned()
                    .or_else(|| onnx_files.into_iter().next());
            }
            match found {
                Some(p) => p,
                None => return,
            }
        };

        let mcts_sims: usize = bench_cfg.as_ref().map(|c| c.mcts_sims).unwrap_or_else(|| {
            std::env::var("TEST_MCTS_SIMS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(16)
        });
        let model_stem = bench_cfg.as_ref().map(|c| c.model_stem.as_str()).unwrap_or_else(|| {
            model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("splendor_ppo")
        });
        let bot = OnnxMctsBot::load(model_stem, &model_path, mcts_sims)
            .expect("tract-onnx must load exported Splendor ONNX model cleanly");

        let players = vec!["Neural".to_string(), "Heuristic".to_string()];
        let mut m = SplendorMatch::setup(&players, Some(2026), &BTreeMap::new()).unwrap();

        let obs = encode_observation(&m.state, m.state.current_idx);
        let t0 = Instant::now();
        let (logits, leaf_val) = OnnxMctsBot::eval_single(&bot.plan, &obs, ACTION_DIM).unwrap();
        let single_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(logits.iter().all(|v| v.is_finite()));
        match leaf_val {
            LeafValue::Scalar(v) => assert!(v.is_finite() && (-1.0..=1.0).contains(&v)),
            LeafValue::PerSeat(vs) => assert!(vs.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v))),
        }

        let mut steps = 0usize;
        let t_move = Instant::now();
        let mut neural_moves = 0usize;
        while !m.state.is_over && steps < 340 {
            let cur = m.current_player_id().unwrap().to_string();
            let mask = legal_action_mask(&m.state, m.state.current_idx);
            let act = if cur == "Neural" {
                neural_moves += 1;
                bot.pick_action_id(&m.state)
            } else {
                heuristic_action_id(&m.state)
            };
            assert!(mask[act], "Chosen action {act} must be legal");
            apply_action_id(&mut m.state, act).unwrap();
            steps += 1;
        }
        let avg_move_ms = t_move.elapsed().as_secs_f64() * 1000.0 / (neural_moves.max(1) as f64);
        println!(
            "[ONNX Test] model={model_stem} (det={}) | single_fwd={single_ms:.3}ms | avg_gumbel({mcts_sims})_move={avg_move_ms:.2}ms | finished in {} rounds (over={})",
            bot.num_determinizations, m.state.round_num, m.state.is_over
        );
        assert!(m.state.is_over);

        if let Some(cfg) = &bench_cfg {
            use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
            let opp = &cfg.opp;
            let bench_players = cfg.num_players;
            let num_games = cfg.num_games;
            let opp_onnx_bot: Option<OnnxMctsBot> = cfg.opp_model_path.as_ref().map(|resolved| {
                let stem = resolved.file_stem().and_then(|s| s.to_str()).unwrap_or("opp_onnx");
                OnnxMctsBot::load(stem, resolved, cfg.mcts_sims).expect("load BENCH_OPP ONNX")
            });

            let (wins, draws, tot_rounds, win_rounds, next_game) = (
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicUsize::new(0),
            );
            let bt0 = Instant::now();
            let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let threads = cpus.min(10).min(num_games.max(1));
            let active_workers = AtomicUsize::new(threads);

            struct ActiveWorkerGuard<'a>(&'a AtomicUsize);
            impl Drop for ActiveWorkerGuard<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }

            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let _guard = ActiveWorkerGuard(&active_workers);
                        loop {
                            let g = next_game.fetch_add(1, Ordering::Relaxed);
                            if g >= num_games {
                                break;
                            }
                            // Duplicate Deal: same deal seed across all seat rotations
                            let deal_seed = 70000 + (g / bench_players) as u64;
                            let g_players: Vec<String> = (0..bench_players)
                                .map(|seat| {
                                    if seat == (g % bench_players) {
                                        "Neural".into()
                                    } else {
                                        format!("Opp{seat}")
                                    }
                                })
                                .collect();
                            let mut gm = SplendorMatch::setup(&g_players, Some(deal_seed), &BTreeMap::new()).unwrap();
                            let mut rng = StdRng::seed_from_u64(90000 + g as u64);
                            let mut gsteps = 0usize;
                            while !gm.state.is_over && gsteps < 360 {
                                let cur = gm.current_player_id().unwrap();
                                // Disable nested Rayon fan-out while outer game threads saturate
                                // CPU cores (also unlocks static batch_size=K plans); re-enable
                                // automatically for tail straggler games once spare cores free up.
                                let active = active_workers.load(Ordering::Acquire);
                                let allow_par = |k: usize| {
                                    (active <= 1 && cpus > 1)
                                        || active.saturating_mul(k.max(1)) <= cpus
                                };
                                let act = if cur == "Neural" {
                                    bot.pick_action_id_mode(
                                        &gm.state,
                                        allow_par(bot.num_determinizations),
                                    )
                                } else if let Some(opp_bot) = &opp_onnx_bot {
                                    opp_bot.pick_action_id_mode(
                                        &gm.state,
                                        allow_par(opp_bot.num_determinizations),
                                    )
                                } else if opp == "heuristic_mcts" {
                                    heuristic_mcts_action_id(&gm.state, 128, &mut rng)
                                } else if opp == "strong" {
                                    strong_heuristic_action_id(&gm.state)
                                } else {
                                    heuristic_action_id(&gm.state)
                                };
                                apply_action_id(&mut gm.state, act).unwrap();
                                gsteps += 1;
                            }
                            let tv = terminal_values(&gm.state);
                            let n_idx = gm.player_idx("Neural").unwrap();
                            if tv[n_idx] > 0.99 {
                                wins.fetch_add(1, Ordering::Relaxed);
                                win_rounds.fetch_add(gm.state.round_num as u64, Ordering::Relaxed);
                            } else if tv[n_idx] >= 0.0 {
                                draws.fetch_add(1, Ordering::Relaxed);
                            }
                            tot_rounds.fetch_add(gm.state.round_num as u64, Ordering::Relaxed);
                        }
                    });
                }
            });
            let secs = bt0.elapsed().as_secs_f64();
            let (w, d, r, wr) = (
                wins.load(Ordering::Relaxed),
                draws.load(Ordering::Relaxed),
                tot_rounds.load(Ordering::Relaxed),
                win_rounds.load(Ordering::Relaxed),
            );
            let avg_win_r = if w > 0 { wr as f64 / w as f64 } else { 0.0 };
            println!(
                "[Rust ONNX Bench] {bench_players}P ({model_stem} MCTS:{mcts_sims} vs {}x {opp}, {num_games} dup-deal games in {secs:.1}s): win={:.1}% ({w}) | tie_1st={:.1}% ({d}) | avg_rnd={:.1} (win_rnd={avg_win_r:.1}) | equal={:.1}%",
                bench_players - 1,
                w as f64 * 100.0 / num_games as f64,
                d as f64 * 100.0 / num_games as f64,
                r as f64 / num_games as f64,
                100.0 / bench_players as f64
            );
        }
    }

    #[test]
    fn test_holdem_policy_sample_onnx_bot() {
        let Ok(raw) = std::env::var("TEST_HOLDEM_ONNX_MODEL") else {
            return;
        };
        let path = PathBuf::from(&raw);
        assert!(path.is_file(), "TEST_HOLDEM_ONNX_MODEL='{raw}' not found");
        let bot = OnnxMctsBot::load("holdem_test", &path, 64)
            .expect("tract-onnx must load Hold'em R-NaD ONNX cleanly");
        assert!(bot.policy_sample, "Hold'em meta.json must trigger policy_sample mode");

        use boardgame_holdem::{
            HoldemMatch,
            encoding::{apply_action_id, legal_action_mask},
        };
        let players: Vec<String> = (1..=6).map(|i| format!("Seat{i}")).collect();
        let cfg = BTreeMap::from([("max_hands".to_string(), json!(2))]);
        let mut m = HoldemMatch::setup(&players, Some(2026), &cfg).unwrap();

        let t0 = Instant::now();
        let mut decisions = 0usize;
        while !m.state.is_over && decisions < 300 {
            let mask = legal_action_mask(&m.state, m.state.current_idx);
            let act = bot.pick_action_id(&m.state);
            assert!(mask[act], "Sampled Hold'em action {act} must be legal");
            apply_action_id(&mut m.state, act).unwrap();
            decisions += 1;
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (decisions.max(1) as f64);
        println!(
            "[Hold'em ONNX Test] 6P policy_sample: {decisions} decisions, avg={avg_ms:.3}ms/move (over={})",
            m.state.is_over
        );
        assert!(m.state.is_over);
    }

    #[test]
    fn test_static_batch_plan_parity_and_bench() {
        let model_path = if let Ok(raw) = std::env::var("TEST_ONNX_MODEL") {
            PathBuf::from(raw)
        } else {
            let cache_dir = crate::model_zoo::default_models_cache_dir().join("splendor");
            let candidate = cache_dir.join("splendor_az_p2_3m.onnx");
            if !candidate.is_file() {
                return;
            }
            candidate
        };
        if !model_path.is_file() {
            return;
        }
        let mcts_sims: usize = std::env::var("TEST_MCTS_SIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let stem = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("splendor");
        let bot = OnnxMctsBot::load(stem, &model_path, mcts_sims)
            .expect("load ONNX model for static batch plan test");
        let k = bot.num_determinizations;
        if k <= 1 {
            assert!(bot.batch_plan.is_none());
            return;
        }

        let players = vec!["A".to_string(), "B".to_string()];
        let mut obs_flat = Vec::with_capacity(k * bot.obs_dim);
        for seed in 0..k {
            let m = SplendorMatch::setup(&players, Some(1000 + seed as u64), &BTreeMap::new()).unwrap();
            obs_flat.extend_from_slice(&encode_observation(&m.state, m.state.current_idx));
        }

        let (l_seq, v_seq) =
            OnnxMctsBot::eval_batch_mode(&bot.plan, None, &obs_flat, k, bot.obs_dim, bot.action_dim, 2, false)
                .unwrap();
        let (l_par, v_par) =
            OnnxMctsBot::eval_batch_mode(&bot.plan, None, &obs_flat, k, bot.obs_dim, bot.action_dim, 2, true)
                .unwrap();
        assert_eq!(l_seq, l_par);
        assert_eq!(v_seq, v_par);

        let Some((cached_k, bp)) = bot.batch_plan.as_ref() else {
            println!(
                "[BatchPlan Bench] model={stem} sims={mcts_sims} K={k} (legacy static batch=1 ONNX; graceful fallback to batch=1 plan verified)"
            );
            return;
        };
        assert_eq!(*cached_k, k);

        let (l_bp, v_bp) = OnnxMctsBot::eval_batch_mode(
            &bot.plan,
            Some((k, bp.as_ref())),
            &obs_flat,
            k,
            bot.obs_dim,
            bot.action_dim,
            2,
            false,
        )
        .unwrap();

        let max_l_diff = l_seq
            .iter()
            .zip(&l_bp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v_diff = v_seq
            .iter()
            .zip(&v_bp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_l_diff < 1e-3, "batch_plan logits diverged: max_diff={max_l_diff}");
        assert!(max_v_diff < 1e-3, "batch_plan values diverged: max_diff={max_v_diff}");

        let iters: usize = std::env::var("BENCH_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        for _ in 0..2 {
            let _ = OnnxMctsBot::eval_batch_mode(&bot.plan, Some((k, bp.as_ref())), &obs_flat, k, bot.obs_dim, bot.action_dim, 2, false);
        }
        let t_seq = Instant::now();
        for _ in 0..iters {
            let _ = OnnxMctsBot::eval_batch_mode(&bot.plan, None, &obs_flat, k, bot.obs_dim, bot.action_dim, 2, false).unwrap();
        }
        let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t_par = Instant::now();
        for _ in 0..iters {
            let _ = OnnxMctsBot::eval_batch_mode(&bot.plan, None, &obs_flat, k, bot.obs_dim, bot.action_dim, 2, true).unwrap();
        }
        let par_ms = t_par.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t_bp = Instant::now();
        for _ in 0..iters {
            let _ = OnnxMctsBot::eval_batch_mode(&bot.plan, Some((k, bp.as_ref())), &obs_flat, k, bot.obs_dim, bot.action_dim, 2, false).unwrap();
        }
        let bp_ms = t_bp.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        println!(
            "[BatchPlan Bench] model={stem} sims={mcts_sims} K={k} (max_diff={max_l_diff:.2e}/{max_v_diff:.2e}) | seq(b=1): {seq_ms:.3}ms | par(b=1): {par_ms:.3}ms | static(b={k}): {bp_ms:.3}ms | vs_seq={:.2}x vs_par={:.2}x",
            seq_ms / bp_ms,
            par_ms / bp_ms,
        );
    }
}
