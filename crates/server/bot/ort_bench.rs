//! Optional CoreML-accelerated batched ONNX benchmark (`--features ort-coreml`).
//!
//! Shares [`OnnxBenchConfig`](super::tests::OnnxBenchConfig) with CPU `onnx_tests`:
//! requires `TEST_ONNX_MODEL`, `BENCH_OPP`, `BENCH_PLAYERS`, `BENCH_GAMES`, `TEST_MCTS_SIMS`,
//! plus optional `ORT_COREML_CACHE=<dir>` (omitted => no on-disk CoreML cache written).
//! Skips automatically on hosts without Apple CoreML EP.

use std::path::{Path, PathBuf};
use std::time::Instant;

use boardgame_engine::{BatchedEvalEngine, MAX_SEATS};
use boardgame_splendor::ai::{ACTION_DIM, OBS_DIM};
use boardgame_splendor::training::SplendorTrainingGame;
use ort::environment::Environment;
use ort::ep::coreml::{ComputeUnits, ModelFormat, SpecializationStrategy};
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;

use crate::model_zoo::compute_sha256_hex;

use super::tests::OnnxBenchConfig;

fn pick_pad_batch(num_games: usize, opp_is_onnx: bool) -> usize {
    let expected = if opp_is_onnx {
        num_games.div_ceil(2)
    } else {
        num_games
    };
    for bucket in [16, 32, 64, 128] {
        if expected <= bucket {
            return bucket;
        }
    }
    128
}

fn load_coreml_session(
    env: &Environment,
    model_path: &Path,
    pad_batch: usize,
    cache_root: Option<&Path>,
) -> Session {
    let mut coreml = ep::CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::All)
        .with_static_input_shapes(true)
        .with_specialization_strategy(SpecializationStrategy::FastPrediction)
        .with_low_precision_accumulation_on_gpu(true);

    if let Some(root) = cache_root {
        let sha = compute_sha256_hex(model_path).expect("hash ONNX model for cache key");
        let dir = root.join(format!("{}_b{pad_batch}", &sha[..16]));
        std::fs::create_dir_all(&dir).expect("create ORT_COREML_CACHE dir");
        coreml = coreml.with_model_cache_dir(dir.display().to_string());
    }

    Session::builder(env)
        .expect("ort Session::builder")
        .with_optimization_level(GraphOptimizationLevel::All)
        .expect("ort optimization level")
        .with_dimension_override("batch", pad_batch as i64)
        .expect("ort dimension override batch")
        .with_execution_providers([coreml.build().error_on_failure()])
        .expect("CoreML EP registration")
        .commit_from_file(model_path)
        .expect("ort commit_from_file")
}

fn eval_batch(
    session: &mut Session,
    buf: &mut [f32],
    obs_flat: &[f32],
    rows: usize,
    pad_batch: usize,
    num_players: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut logits_out = Vec::with_capacity(rows * ACTION_DIM);
    let mut vals_out = vec![0.0f32; rows * MAX_SEATS];
    let k_players = num_players.clamp(2, MAX_SEATS);

    let mut offset = 0;
    while offset < rows {
        let chunk = (rows - offset).min(pad_batch);
        let len = chunk * OBS_DIM;
        buf[..len].copy_from_slice(&obs_flat[offset * OBS_DIM..offset * OBS_DIM + len]);
        buf[len..].fill(0.0);

        let input = TensorRef::from_array_view(([pad_batch, OBS_DIM], &*buf)).unwrap();
        let outputs = session.run(ort::inputs![input]).expect("ort session.run");
        let (_, logits_raw) = outputs[0].try_extract_tensor::<f32>().unwrap();
        let (_, values_raw) = outputs[1].try_extract_tensor::<f32>().unwrap();

        logits_out.extend_from_slice(&logits_raw[..chunk * ACTION_DIM]);

        let val_dim = (values_raw.len() / pad_batch).max(1);
        for i in 0..chunk {
            let src = &values_raw[i * val_dim..(i + 1) * val_dim];
            let dst = &mut vals_out[(offset + i) * MAX_SEATS..(offset + i + 1) * MAX_SEATS];
            if val_dim == 1 {
                let v = src[0].clamp(-1.0, 1.0);
                dst[0] = v;
                let opp = -v / (k_players - 1) as f32;
                dst[1..k_players].fill(opp);
            } else {
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.clamp(-1.0, 1.0);
                }
            }
        }
        offset += chunk;
    }
    (logits_out, vals_out)
}

#[test]
fn test_onnx_batched_ort_duel() {
    let Some(cfg) = OnnxBenchConfig::from_env() else {
        return;
    };
    if !ep::CoreML::is_available().unwrap_or(false) {
        println!("[ORT CoreML Bench] CoreML EP unavailable on this host; skipping.");
        return;
    }

    let env = ort::init()
        .with_name("splendor-ort-bench")
        .build()
        .expect("init ort environment");
    let cache_root = std::env::var("ORT_COREML_CACHE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| {
            let p = PathBuf::from(&s);
            if p.is_absolute() {
                p
            } else {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(p)
            }
        });
    let pad_batch = pick_pad_batch(cfg.num_games, cfg.opp_model_path.is_some());

    let t_load = Instant::now();
    let mut hero = load_coreml_session(&env, &cfg.model_path, pad_batch, cache_root.as_deref());
    let mut opp = cfg
        .opp_model_path
        .as_deref()
        .map(|p| load_coreml_session(&env, p, pad_batch, cache_root.as_deref()));
    let load_s = t_load.elapsed().as_secs_f64();

    let num_deals = (cfg.num_games / cfg.num_players).max(1);
    let mut engine = BatchedEvalEngine::<SplendorTrainingGame>::new(
        num_deals,
        cfg.num_players,
        if opp.is_some() { "external" } else { &cfg.opp },
        cfg.mcts_sims,
        cfg.mcts_sims,
        70000,
    )
    .expect("create BatchedEvalEngine");

    let t0 = Instant::now();
    let mut pad_buf = vec![0.0f32; pad_batch * OBS_DIM];
    let (mut hero_idx, mut opp_idx, mut hero_obs, mut opp_obs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    while !engine.is_done() {
        let (obs_flat, is_hero) = engine.pending_batch();
        let m = is_hero.len();
        if m == 0 {
            break;
        }
        if let Some(opp_s) = opp.as_mut() {
            hero_idx.clear();
            opp_idx.clear();
            hero_obs.clear();
            opp_obs.clear();
            for (i, &h) in is_hero.iter().enumerate() {
                let row = &obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM];
                if h {
                    hero_idx.push(i);
                    hero_obs.extend_from_slice(row);
                } else {
                    opp_idx.push(i);
                    opp_obs.extend_from_slice(row);
                }
            }
            let mut logits = vec![0.0f32; m * ACTION_DIM];
            let mut vals = vec![0.0f32; m * MAX_SEATS];
            if !hero_idx.is_empty() {
                let (hl, hv) = eval_batch(
                    &mut hero,
                    &mut pad_buf,
                    &hero_obs,
                    hero_idx.len(),
                    pad_batch,
                    cfg.num_players,
                );
                for (pos, &i) in hero_idx.iter().enumerate() {
                    logits[i * ACTION_DIM..(i + 1) * ACTION_DIM]
                        .copy_from_slice(&hl[pos * ACTION_DIM..(pos + 1) * ACTION_DIM]);
                    vals[i * MAX_SEATS..(i + 1) * MAX_SEATS]
                        .copy_from_slice(&hv[pos * MAX_SEATS..(pos + 1) * MAX_SEATS]);
                }
            }
            if !opp_idx.is_empty() {
                let (ol, ov) = eval_batch(
                    opp_s,
                    &mut pad_buf,
                    &opp_obs,
                    opp_idx.len(),
                    pad_batch,
                    cfg.num_players,
                );
                for (pos, &i) in opp_idx.iter().enumerate() {
                    logits[i * ACTION_DIM..(i + 1) * ACTION_DIM]
                        .copy_from_slice(&ol[pos * ACTION_DIM..(pos + 1) * ACTION_DIM]);
                    vals[i * MAX_SEATS..(i + 1) * MAX_SEATS]
                        .copy_from_slice(&ov[pos * MAX_SEATS..(pos + 1) * MAX_SEATS]);
                }
            }
            engine.apply_eval(&logits, &vals).expect("apply_eval");
        } else {
            let (logits, vals) = eval_batch(
                &mut hero,
                &mut pad_buf,
                &obs_flat,
                m,
                pad_batch,
                cfg.num_players,
            );
            engine.apply_eval(&logits, &vals).expect("apply_eval");
        }
    }

    let secs = t0.elapsed().as_secs_f64();
    let s = engine.summary();
    let opp_label = cfg
        .opp_model_path
        .as_deref()
        .and_then(|p| p.file_stem())
        .and_then(|n| n.to_str())
        .unwrap_or(&cfg.opp);
    println!(
        "[Rust ORT CoreML Bench] {}P ({} MCTS:{} vs {}x {opp_label}, {} dup-deal games in {secs:.2}s, load={load_s:.2}s, batch={pad_batch}): win={:.1}% | tie_1st={:.1}% | avg_rnd={:.1} (win_rnd={:.1}) | brier={:.4}",
        cfg.num_players,
        cfg.model_stem,
        cfg.mcts_sims,
        cfg.num_players - 1,
        s.total_games,
        s.win_rate * 100.0,
        s.draw_rate * 100.0,
        s.avg_rounds,
        s.avg_win_rounds,
        s.value_brier,
    );
}
