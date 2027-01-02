//! Compile-time discovery of built-in `models/<game>/*.meta.json` manifests.
//!
//! Generates `$OUT_DIR/embedded_models.rs` embedding every tracked `.meta.json` via `include_str!`
//! so `boardgame-server` works standalone when installed outside the source tree.

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let models_root = manifest_dir.join("../../models");
    println!("cargo:rerun-if-changed={}", models_root.display());

    let mut entries: Vec<(String, String, PathBuf)> = Vec::new();
    if let Ok(games) = fs::read_dir(&models_root) {
        for game_entry in games.flatten() {
            let game_path = game_entry.path();
            if !game_path.is_dir() {
                continue;
            }
            let Some(game_dir) = game_path
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty() && !s.starts_with('.'))
                .map(str::to_string)
            else {
                continue;
            };
            println!("cargo:rerun-if-changed={}", game_path.display());

            if let Ok(files) = fs::read_dir(&game_path) {
                for file_entry in files.flatten() {
                    let fpath = file_entry.path();
                    if !fpath.is_file() {
                        continue;
                    }
                    let Some(fname) = fpath.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    if let Some(stem) = fname.strip_suffix(".meta.json")
                        && !stem.is_empty()
                    {
                        println!("cargo:rerun-if-changed={}", fpath.display());
                        let stem_owned = stem.to_string();
                        let abs = fs::canonicalize(&fpath).unwrap_or(fpath);
                        entries.push((game_dir.clone(), stem_owned, abs));
                    }
                }
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let out_file = out_dir.join("embedded_models.rs");
    let mut f = fs::File::create(&out_file).expect("failed to create embedded_models.rs");

    writeln!(
        f,
        "/// Compile-time embedded built-in model metadata from `models/<game>/*.meta.json`.\n\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct EmbeddedModelMeta {{\n\
             pub game_dir: &'static str,\n\
             pub stem: &'static str,\n\
             pub meta_json: &'static str,\n\
         }}\n\n\
         pub const EMBEDDED_MODEL_METAS: &[EmbeddedModelMeta] = &["
    )
    .unwrap();

    for (game_dir, stem, abs_path) in &entries {
        let escaped = escape_path_literal(abs_path);
        writeln!(
            f,
            "    EmbeddedModelMeta {{\n\
                 game_dir: {game_dir:?},\n\
                 stem: {stem:?},\n\
                 meta_json: include_str!(\"{escaped}\"),\n\
             }},"
        )
        .unwrap();
    }
    writeln!(f, "];").unwrap();
}

fn escape_path_literal(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}
