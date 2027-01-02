//! Admin model-management commands on `BotCatalog`:
//! `model pull`, `model add --meta`, `model add <game> <path|url>`, `model rm`, `model status`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tokio::sync::OnceCell;

use crate::model_zoo::{
    OnnxModelMeta, VerifyOutcome, download_onnx_atomic, format_bytes, format_onnx_description,
    format_param_count, inspect_onnx_file, quarantine_corrupt_file, verify_onnx_file,
};

use super::catalog::{BotCatalog, ModelRecord, ModelStatus, read_onnx_fingerprint};
use super::onnx::OnnxMctsBot;

impl BotCatalog {
    /// Admin-only command: verify & download built-in ONNX model(s) from embedded metadata into cache.
    pub async fn pull_builtin_models(
        &self,
        target: Option<&str>,
        force: bool,
    ) -> Result<String, String> {
        let _sync_guard = self.sync_lock.lock().await;
        let lines = self.sync_builtins_inner(true, force, target).await;
        self.prune_stale_onnx_cache();
        if lines.is_empty() {
            let names: Vec<&str> = self.builtins.iter().map(|b| b.stem).collect();
            return Err(format!(
                "No built-in model matched '{}'. Built-in models: {}",
                target.unwrap_or(""),
                names.join(", ")
            ));
        }
        Ok(lines.join("\n"))
    }

    /// Admin-only command: add/register an ONNX model from an external `.meta.json` manifest.
    pub async fn add_onnx_from_meta(&self, meta_path: &Path) -> Result<String, String> {
        let raw = std::fs::read_to_string(meta_path)
            .map_err(|e| format!("failed to read '{}': {e}", meta_path.display()))?;
        let mut meta: OnnxModelMeta = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid meta.json '{}': {e}", meta_path.display()))?;

        let fname = meta_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "invalid meta.json filename".to_string())?;
        let stem = fname
            .strip_suffix(".meta.json")
            .or_else(|| fname.strip_suffix(".json"))
            .unwrap_or(fname)
            .trim()
            .to_string();
        if stem.is_empty() {
            return Err("cannot derive model name from meta.json filename".to_string());
        }

        let canonical_game = self.validate_game_name(
            meta.game
                .as_deref()
                .ok_or_else(|| "meta.json must specify a 'game' field".to_string())?,
        )?;
        meta.game = Some(canonical_game.clone());

        let game_subdir = canonical_game.to_lowercase();
        let cache_dest = self
            .models_dir
            .join(&game_subdir)
            .join(format!("{stem}.onnx"));

        let sibling_onnx = meta_path.with_file_name(format!("{stem}.onnx"));
        let onnx_path = if sibling_onnx.is_file() {
            sibling_onnx
        } else if let Some(lp) = meta.local_path.as_deref().map(PathBuf::from).filter(|p| p.is_file()) {
            lp
        } else if let Some(url) = meta.download_url.clone().filter(|u| !u.trim().is_empty()) {
            let check = verify_onnx_file(&cache_dest, meta.size_bytes, meta.sha256.as_deref());
            match check {
                VerifyOutcome::Ok => cache_dest.clone(),
                VerifyOutcome::Mismatch(reason) => {
                    let note = match quarantine_corrupt_file(&cache_dest) {
                        Ok(moved) => format!(
                            "[Model] '{}' failed integrity check ({reason}); renamed to '{}'",
                            stem,
                            moved.display()
                        ),
                        Err(e) => format!(
                            "[Model] '{}' failed integrity check ({reason}); rename failed: {e}",
                            stem
                        ),
                    };
                    self.record_admin_warn(note);
                    download_onnx_atomic(
                        &self.http,
                        &url,
                        &cache_dest,
                        meta.size_bytes,
                        meta.sha256.as_deref(),
                    )
                    .await?;
                    cache_dest.clone()
                }
                VerifyOutcome::Missing => {
                    download_onnx_atomic(
                        &self.http,
                        &url,
                        &cache_dest,
                        meta.size_bytes,
                        meta.sha256.as_deref(),
                    )
                    .await?;
                    cache_dest.clone()
                }
            }
        } else {
            return Err(format!(
                "No sibling '{}' found and meta.json has no 'download_url' or 'local_path'",
                sibling_onnx.display()
            ));
        };

        // Verify optional integrity fields for local files too.
        if let VerifyOutcome::Mismatch(reason) =
            verify_onnx_file(&onnx_path, meta.size_bytes, meta.sha256.as_deref())
        {
            return Err(format!(
                "Integrity check failed for '{}': {reason}",
                onnx_path.display()
            ));
        }

        self.inspect_validate_and_register(stem, canonical_game, onnx_path, meta)
            .await
    }

    /// Admin-only command: add/register an ONNX model directly from `<game> <local_path_or_url>`
    /// with automatic file-size, parameter-count, and I/O dimension detection.
    pub async fn add_onnx_direct(
        &self,
        game: &str,
        source: &str,
        custom_name: Option<&str>,
        inference_mode: Option<&str>,
        temperature: Option<f32>,
        description: Option<&str>,
    ) -> Result<String, String> {
        let canonical_game = self.validate_game_name(game)?;
        let src = source.trim();
        if src.is_empty() {
            return Err("Specify a local .onnx path or http(s):// URL".to_string());
        }
        let is_url = src.starts_with("http://") || src.starts_with("https://");

        let stem = if let Some(n) = custom_name.map(str::trim).filter(|s| !s.is_empty()) {
            n.to_string()
        } else {
            derive_stem_from_source(src)
                .ok_or_else(|| format!("Cannot infer model name from '{src}'; pass --name <name>"))?
        };
        if stem.chars().any(|c| c.is_whitespace() || c == '/' || c == '\\') {
            return Err(format!("Invalid model name '{stem}'"));
        }

        let game_subdir = canonical_game.to_lowercase();
        let (onnx_path, download_url) = if is_url {
            let dest = self
                .models_dir
                .join(&game_subdir)
                .join(format!("{stem}.onnx"));
            download_onnx_atomic(&self.http, src, &dest, None, None).await?;
            (dest, Some(src.to_string()))
        } else {
            let p = PathBuf::from(src);
            if !p.is_file() {
                return Err(format!("ONNX file not found: '{}'", p.display()));
            }
            let abs = std::fs::canonicalize(&p).unwrap_or(p);
            (abs, None)
        };

        let meta = OnnxModelMeta {
            game: Some(canonical_game.clone()),
            description: description
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            inference_mode: inference_mode
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            temperature,
            download_url,
            ..OnnxModelMeta::default()
        };

        self.inspect_validate_and_register(stem, canonical_game, onnx_path, meta)
            .await
    }

    async fn inspect_validate_and_register(
        &self,
        stem: String,
        canonical_game: String,
        onnx_path: PathBuf,
        mut meta: OnnxModelMeta,
    ) -> Result<String, String> {
        let inspect_path = onnx_path.clone();
        let load_name = stem.clone();
        let load_meta = meta.clone();
        let sims = self.mcts_sims;

        // Offload protobuf inspection + tract-onnx compilation/optimization off Tokio IO threads.
        let (inspection, loaded_bot) = if let Some(pool) = &self.compute {
            pool.spawn_cpu(move || {
                let insp = inspect_onnx_file(&inspect_path)?;
                let mut m = load_meta;
                if m.obs_dim.is_none() {
                    m.obs_dim = insp.obs_dim;
                }
                let bot = OnnxMctsBot::load_with_meta(&load_name, &inspect_path, m, sims)?;
                Ok::<_, String>((insp, bot))
            })
            .await
            .map_err(|e| format!("compute pool error: {e}"))??
        } else {
            tokio::task::spawn_blocking(move || {
                let insp = inspect_onnx_file(&inspect_path)?;
                let mut m = load_meta;
                if m.obs_dim.is_none() {
                    m.obs_dim = insp.obs_dim;
                }
                let bot = OnnxMctsBot::load_with_meta(&load_name, &inspect_path, m, sims)?;
                Ok::<_, String>((insp, bot))
            })
            .await
            .map_err(|e| format!("inspect/load task failed: {e}"))??
        };

        meta.game = Some(canonical_game.clone());
        meta.size_bytes = Some(inspection.size_bytes);
        if meta.parameters.is_none() && inspection.parameters > 0 {
            meta.parameters = Some(inspection.parameters);
        }
        meta.obs_dim = Some(loaded_bot.obs_dim);
        meta.action_dim = Some(loaded_bot.action_dim);
        if meta.value_dim.is_none() {
            meta.value_dim = inspection.value_dim;
        }
        if meta.sha256.as_deref().is_none_or(|s| s.trim().is_empty()) {
            meta.sha256 = Some(inspection.sha256.clone());
        }

        // Enrich description with auto-detected parameter count and file size when omitted.
        let param_str = meta
            .parameters
            .filter(|&p| p > 0)
            .map(format_param_count)
            .unwrap_or_else(|| "?".to_string());
        let size_str = format_bytes(inspection.size_bytes);
        let auto_desc = match meta
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(user_desc) => {
                if user_desc.contains(&param_str) || user_desc.contains(&size_str) {
                    user_desc.to_string()
                } else {
                    format!("{user_desc} ({param_str}, {size_str})")
                }
            }
            None => format!("{canonical_game} ONNX ({param_str}, {size_str})"),
        };
        meta.description = Some(auto_desc);

        // Persist `.meta.json` under `models_dir/<game>/` so admin-added models survive restarts.
        let game_dir = self.models_dir.join(canonical_game.to_lowercase());
        let expected_cache_onnx = game_dir.join(format!("{stem}.onnx"));
        if onnx_path != expected_cache_onnx {
            meta.local_path = Some(onnx_path.display().to_string());
        }
        if std::fs::create_dir_all(&game_dir).is_ok()
            && let Ok(serialized) = serde_json::to_string_pretty(&meta)
        {
            let _ = std::fs::write(game_dir.join(format!("{stem}.meta.json")), serialized);
        }

        let fp = read_onnx_fingerprint(&onnx_path);
        let is_builtin = self.builtins.iter().any(|b| b.stem == stem);
        let display_desc =
            format_onnx_description(&meta, Some(inspection.size_bytes), self.mcts_sims, is_builtin);

        // Warm the runtime cache with the validated `Arc<OnnxMctsBot>`.
        let warm_cell = Arc::new(OnceCell::new());
        let _ = warm_cell.set(Arc::new(loaded_bot));
        if let Ok(mut cache) = self.onnx_cache.lock() {
            cache.insert(onnx_path.clone(), (fp, warm_cell));
        }

        {
            let mut st = self.write_state();
            st.models.insert(
                stem.clone(),
                ModelRecord {
                    name: stem.clone(),
                    game: Some(canonical_game.clone()),
                    is_builtin,
                    status: ModelStatus::Ready,
                    path: Some(onnx_path.clone()),
                    meta: meta.clone(),
                    description: display_desc.clone(),
                    fingerprint: Some(fp),
                },
            );
        }

        let summary = format!(
            "Added ONNX model '{stem}' [{canonical_game}] — {param_str} params, {size_str}, obs={} -> act={}, sha256={}... ({display_desc})",
            meta.obs_dim.unwrap_or(0),
            meta.action_dim.unwrap_or(0),
            &inspection.sha256[..inspection.sha256.len().min(12)],
        );
        self.record_admin_info(summary.clone());
        Ok(summary)
    }

    /// Admin-only command: remove/unregister an ONNX model from active server bots.
    pub fn remove_onnx(&self, name: &str) -> Result<String, String> {
        let q = name.trim();
        if q.is_empty() {
            return Err("Usage: model rm <model_name>".to_string());
        }
        let mut st = self.write_state();
        let key = st
            .models
            .keys()
            .find(|k| k.eq_ignore_ascii_case(q))
            .cloned()
            .ok_or_else(|| format!("No registered ONNX model named '{q}'"))?;
        let rec = st.models.get_mut(&key).unwrap();
        let old_path = rec.path.take();
        rec.fingerprint = None;
        let was_builtin = rec.is_builtin;
        let game_opt = rec.game.clone();
        if was_builtin {
            rec.status = ModelStatus::Missing;
        } else {
            st.models.remove(&key);
        }
        drop(st);

        if let Some(p) = old_path
            && let Ok(mut cache) = self.onnx_cache.lock()
        {
            cache.remove(&p);
        }
        if !was_builtin
            && let Some(g) = game_opt
        {
            let persisted_meta = self
                .models_dir
                .join(g.to_lowercase())
                .join(format!("{key}.meta.json"));
            let _ = std::fs::remove_file(persisted_meta);
        }
        let msg = format!("Removed ONNX model '{key}' from active bots.");
        self.record_admin_info(msg.clone());
        Ok(msg)
    }

    fn validate_game_name(&self, raw: &str) -> Result<String, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Game name cannot be empty".to_string());
        }
        if let Some(reg) = &self.registry {
            reg.get(trimmed)
                .map(|f| f.name().to_string())
                .map_err(|e| format!("Unknown game '{trimmed}': {e}"))
        } else {
            Ok(trimmed.to_string())
        }
    }

    /// Detailed admin status report of all built-in & custom ONNX models plus recent warnings/errors.
    pub fn format_model_status(&self) -> String {
        let st = self.read_state();
        let mut lines = vec![format!(
            "ONNX Model Cache: {} (MCTS sims={})",
            self.models_dir.display(),
            self.mcts_sims
        )];
        if st.models.is_empty() {
            lines.push("  (no models registered)".to_string());
        } else {
            lines.push(format!(
                "  {:<26} {:<12} {:<10} {:<9} {:<9} STATUS",
                "MODEL", "GAME", "SOURCE", "PARAMS", "SIZE"
            ));
            for rec in st.models.values() {
                let game = rec.game.as_deref().unwrap_or("-");
                let src = if rec.is_builtin { "built-in" } else { "custom" };
                let params = rec
                    .meta
                    .parameters
                    .filter(|&p| p > 0)
                    .map(format_param_count)
                    .unwrap_or_else(|| "-".to_string());
                let size = rec
                    .path
                    .as_ref()
                    .and_then(|p| std::fs::metadata(p).ok().map(|m| m.len()))
                    .or(rec.meta.size_bytes)
                    .filter(|&s| s > 0)
                    .map(format_bytes)
                    .unwrap_or_else(|| "-".to_string());
                lines.push(format!(
                    "  {:<26} {:<12} {:<10} {:<9} {:<9} {}",
                    rec.name,
                    game,
                    src,
                    params,
                    size,
                    rec.status.label()
                ));
            }
        }
        if !st.admin_logs.is_empty() {
            lines.push("Recent Model Events & Warnings:".to_string());
            for entry in st.admin_logs.iter().rev().take(10).rev() {
                lines.push(format!("  - {entry}"));
            }
        }
        lines.join("\n")
    }
}

fn derive_stem_from_source(src: &str) -> Option<String> {
    let trimmed = src.split('?').next().unwrap_or(src).trim_end_matches('/');
    let file_part = trimmed.rsplit(['/', '\\']).next()?;
    let stem = file_part
        .strip_suffix(".onnx")
        .or_else(|| file_part.strip_suffix(".ONNX"))
        .unwrap_or(file_part)
        .trim();
    (!stem.is_empty()).then(|| stem.to_string())
}
