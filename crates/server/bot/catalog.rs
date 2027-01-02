//! Admin-managed `BotCatalog`: read-only in-memory client snapshots, startup sync/caching of
//! embedded built-in and custom ONNX models, Ollama `/api/tags` discovery, and single-flight loading.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use boardgame_engine::GameRegistry;
use serde::Deserialize;
use tokio::sync::{Mutex, OnceCell};
use tracing::{info, warn};

use crate::compute::ComputePool;
use crate::model_zoo::{
    BuiltinModelSpec, OnnxModelMeta, VerifyOutcome, builtin_models, default_models_cache_dir,
    download_onnx_atomic, format_bytes, format_onnx_description, quarantine_corrupt_file,
    verify_onnx_file,
};

use super::ollama::OllamaBot;
use super::onnx::{OnnxMctsBot, read_onnx_meta};
use super::{BotAgent, BotCatalogEntry, BotCatalogSnapshot, HeuristicBot};

const MAX_ADMIN_LOGS: usize = 64;

#[derive(Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagItem>,
}

#[derive(Deserialize)]
struct OllamaTagItem {
    name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    details: Option<OllamaModelDetails>,
}

#[derive(Deserialize)]
struct OllamaModelDetails {
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    parameter_size: Option<String>,
    #[serde(default)]
    quantization_level: Option<String>,
}

fn format_ollama_description(item: &OllamaTagItem) -> String {
    let meta: Vec<&str> = item
        .details
        .as_ref()
        .map(|d| {
            [&d.family, &d.parameter_size, &d.quantization_level]
                .into_iter()
                .filter_map(|o| o.as_deref().map(str::trim).filter(|s| !s.is_empty()))
                .collect()
        })
        .unwrap_or_default();
    let size = (item.size > 0).then(|| format!("{:.1} GB", item.size as f64 / 1_073_741_824.0));
    match (meta.is_empty(), size) {
        (false, Some(sz)) => format!("{} ({sz})", meta.join(" · ")),
        (false, None) => meta.join(" · "),
        (true, Some(sz)) => format!("LLM model ({sz})"),
        (true, None) => "LLM model".to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FileStamp {
    pub(super) len: u64,
    pub(super) modified: Option<SystemTime>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OnnxFileFingerprint {
    pub(super) onnx: FileStamp,
    pub(super) meta: Option<FileStamp>,
}

fn read_file_stamp(path: &Path) -> Option<FileStamp> {
    let md = std::fs::metadata(path).ok()?;
    Some(FileStamp {
        len: md.len(),
        modified: md.modified().ok(),
    })
}

pub(super) fn read_onnx_fingerprint(onnx_path: &Path) -> OnnxFileFingerprint {
    let onnx = read_file_stamp(onnx_path).unwrap_or(FileStamp {
        len: 0,
        modified: None,
    });
    let meta = read_file_stamp(&onnx_path.with_extension("meta.json"));
    OnnxFileFingerprint { onnx, meta }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStatus {
    Ready,
    Missing,
    Downloading,
    Error(String),
}

impl ModelStatus {
    pub(super) fn label(&self) -> String {
        match self {
            Self::Ready => "READY".to_string(),
            Self::Missing => "MISSING".to_string(),
            Self::Downloading => "DOWNLOADING".to_string(),
            Self::Error(e) => format!("ERROR: {e}"),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct ModelRecord {
    pub(super) name: String,
    pub(super) game: Option<String>,
    pub(super) is_builtin: bool,
    pub(super) status: ModelStatus,
    pub(super) path: Option<PathBuf>,
    pub(super) meta: OnnxModelMeta,
    pub(super) description: String,
    pub(super) fingerprint: Option<OnnxFileFingerprint>,
}

#[derive(Clone)]
pub(super) struct CachedOllamaTags {
    pub(super) online: bool,
    pub(super) models: Vec<(String, String)>,
    pub(super) admin_notice: Option<String>,
}

impl Default for CachedOllamaTags {
    fn default() -> Self {
        Self {
            online: false,
            models: Vec::new(),
            admin_notice: Some("not probed yet".to_string()),
        }
    }
}

pub(super) struct BotRegistryState {
    /// All known ONNX models (embedded built-ins + admin-added/scanned customs), keyed by model name.
    pub(super) models: BTreeMap<String, ModelRecord>,
    /// Latest Ollama discovery state (updated ONLY at startup or by admin commands).
    pub(super) ollama: CachedOllamaTags,
    /// Recent admin-visible warnings & error logs (hash mismatches, renames, download failures).
    pub(super) admin_logs: VecDeque<String>,
}

impl BotRegistryState {
    pub(super) fn push_log(&mut self, msg: String) {
        if self.admin_logs.len() >= MAX_ADMIN_LOGS {
            self.admin_logs.pop_front();
        }
        self.admin_logs.push_back(msg);
    }

    fn init_builtins(
        &mut self,
        builtins: &[BuiltinModelSpec],
        mcts_sims: usize,
        registry: Option<&GameRegistry>,
    ) {
        for spec in builtins {
            let game = resolve_game_from_meta_or_dir(&spec.meta, Some(spec.game_dir), registry);
            let desc = format_onnx_description(&spec.meta, spec.meta.size_bytes, mcts_sims, true);
            self.models
                .entry(spec.stem.to_string())
                .or_insert_with(|| ModelRecord {
                    name: spec.stem.to_string(),
                    game,
                    is_builtin: true,
                    status: ModelStatus::Missing,
                    path: None,
                    meta: spec.meta.clone(),
                    description: desc,
                    fingerprint: None,
                });
        }
    }
}

fn resolve_game_from_meta_or_dir(
    meta: &OnnxModelMeta,
    subdir_name: Option<&str>,
    registry: Option<&GameRegistry>,
) -> Option<String> {
    if let Some(g) = meta
        .game
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(
            registry
                .and_then(|reg| reg.get(g).ok().map(|f| f.name().to_string()))
                .unwrap_or_else(|| g.to_string()),
        );
    }
    subdir_name.map(|dir| {
        registry
            .and_then(|reg| reg.get(dir).ok().map(|f| f.name().to_string()))
            .unwrap_or_else(|| dir.to_string())
    })
}

fn collect_custom_model_files(
    models_dir: &Path,
) -> Vec<(String, PathBuf, OnnxModelMeta, Option<String>)> {
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut seen: BTreeMap<String, (PathBuf, OnnxModelMeta, Option<String>)> = BTreeMap::new();

    let mut visit_dir = |dir: &Path, subdir: Option<String>| {
        let Ok(sub_entries) = std::fs::read_dir(dir) else {
            return;
        };
        for sub in sub_entries.flatten() {
            let sp = sub.path();
            if !sp.is_file() {
                continue;
            }
            let Some(fname) = sp.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(stem) = fname.strip_suffix(".meta.json")
                && !stem.is_empty()
            {
                let meta: OnnxModelMeta = std::fs::read_to_string(&sp)
                    .ok()
                    .and_then(|raw| serde_json::from_str(&raw).ok())
                    .unwrap_or_default();
                let sibling_onnx = sp.with_file_name(format!("{stem}.onnx"));
                let onnx_path = if sibling_onnx.is_file() {
                    Some(sibling_onnx)
                } else {
                    meta.local_path
                        .as_deref()
                        .map(PathBuf::from)
                        .filter(|p| p.is_file())
                };
                if let Some(path) = onnx_path {
                    seen.insert(stem.to_string(), (path, meta, subdir.clone()));
                }
            } else if sp
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
                && let Some(stem) = sp.file_stem().and_then(|s| s.to_str()).map(str::trim)
                && !stem.is_empty()
            {
                seen.entry(stem.to_string()).or_insert_with(|| {
                    let meta = read_onnx_meta(&sp);
                    (sp, meta, subdir.clone())
                });
            }
        }
    };

    visit_dir(models_dir, None);
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && let Some(dir_name) = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.starts_with('.'))
                .map(str::to_string)
        {
            visit_dir(&path, Some(dir_name));
        }
    }

    seen.into_iter()
        .map(|(stem, (path, meta, subdir))| (stem, path, meta, subdir))
        .collect()
}

fn heuristic_entry(game_filter: Option<&str>, registry: Option<&GameRegistry>) -> BotCatalogEntry {
    let heur_desc = match game_filter {
        Some(g) => registry
            .and_then(|reg| reg.heuristic_description(g))
            .unwrap_or_else(|| format!("Built-in fast rule-based bot ({g})")),
        None => "Built-in fast rule-based bot".to_string(),
    };
    BotCatalogEntry {
        id: 0,
        name: "heuristic".to_string(),
        kind: "builtin".to_string(),
        description: heur_desc,
        game: None,
        model_path: None,
    }
}

pub(super) type OnnxCacheEntry = (OnnxFileFingerprint, Arc<OnceCell<Arc<OnnxMctsBot>>>);

#[derive(Clone)]
pub struct BotCatalog {
    pub(super) http: reqwest::Client,
    pub(super) ollama_url: String,
    pub(super) ollama_timeout: Duration,
    pub(super) models_dir: PathBuf,
    pub(super) mcts_sims: usize,
    pub(super) compute: Option<ComputePool>,
    pub(super) registry: Option<GameRegistry>,
    pub(super) builtins: Arc<Vec<BuiltinModelSpec>>,
    pub(super) onnx_cache: Arc<std::sync::Mutex<HashMap<PathBuf, OnnxCacheEntry>>>,
    pub(super) state: Arc<RwLock<BotRegistryState>>,
    pub(super) sync_lock: Arc<Mutex<()>>,
}

impl BotCatalog {
    pub fn new(ollama_url: impl Into<String>, ollama_timeout: Duration) -> Self {
        let http = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let builtins = Arc::new(builtin_models());
        let mut init_state = BotRegistryState {
            models: BTreeMap::new(),
            ollama: CachedOllamaTags::default(),
            admin_logs: VecDeque::new(),
        };
        init_state.init_builtins(&builtins, 64, None);
        Self {
            http,
            ollama_url: ollama_url.into().trim_end_matches('/').to_string(),
            ollama_timeout,
            models_dir: default_models_cache_dir(),
            mcts_sims: 64,
            compute: None,
            registry: None,
            builtins,
            onnx_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
            state: Arc::new(RwLock::new(init_state)),
            sync_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn with_models_dir(mut self, dir: impl Into<PathBuf>, mcts_sims: usize) -> Self {
        self.models_dir = dir.into();
        self.mcts_sims = mcts_sims;
        if let Ok(mut st) = self.state.write() {
            for rec in st.models.values_mut() {
                if rec.is_builtin {
                    rec.description = format_onnx_description(
                        &rec.meta,
                        rec.meta.size_bytes,
                        self.mcts_sims,
                        true,
                    );
                }
            }
        }
        self
    }

    /// Attach a dedicated `ComputePool` for offloading ONNX graph loading & optimization.
    pub fn with_compute_pool(mut self, compute: ComputePool) -> Self {
        self.compute = Some(compute);
        self
    }

    /// Attach the server's `GameRegistry` for game-agnostic ONNX game resolution and descriptions.
    pub fn with_registry(mut self, registry: GameRegistry) -> Self {
        if let Ok(mut st) = self.state.write() {
            for spec in self.builtins.iter() {
                if let Some(rec) = st.models.get_mut(spec.stem) {
                    rec.game = resolve_game_from_meta_or_dir(
                        &spec.meta,
                        Some(spec.game_dir),
                        Some(&registry),
                    );
                }
            }
        }
        self.registry = Some(registry);
        self
    }

    pub fn ollama_url(&self) -> &str {
        &self.ollama_url
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub(super) fn read_state(&self) -> std::sync::RwLockReadGuard<'_, BotRegistryState> {
        self.state.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn write_state(&self) -> std::sync::RwLockWriteGuard<'_, BotRegistryState> {
        self.state.write().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn record_admin_warn(&self, msg: String) {
        warn!("{msg}");
        self.write_state().push_log(msg);
    }

    pub(super) fn record_admin_info(&self, msg: String) {
        info!("{msg}");
        self.write_state().push_log(msg);
    }

    /// Startup initialization invoked once by `boardgame-server`:
    /// - When `auto_load` is `true`: checks/verifies built-in models in cache (renaming corrupt
    ///   files and downloading missing/corrupt ones), loads persisted custom models in `models_dir`,
    ///   and probes Ollama once.
    /// - When `auto_load` is `false` (`--no-auto-models`): performs zero disk/network probing;
    ///   admin adds/pulls models explicitly via console commands.
    pub async fn sync_startup(&self, auto_load: bool) {
        if !auto_load {
            let mut st = self.write_state();
            st.ollama = CachedOllamaTags {
                online: false,
                models: Vec::new(),
                admin_notice: Some("disabled at startup (--no-auto-models)".to_string()),
            };
            st.push_log(
                "Startup auto-load disabled (--no-auto-models); use admin `model` / `ollama` / `refresh` commands to add bots."
                    .to_string(),
            );
            info!("Auto model loading disabled (--no-auto-models); only 'heuristic' is active.");
            return;
        }

        let _sync_guard = self.sync_lock.lock().await;
        info!(
            "Syncing built-in ONNX models (cache: '{}') and probing Ollama ({})...",
            self.models_dir.display(),
            self.ollama_url
        );

        let builtin_fut = self.sync_builtins_inner(true, false, None);
        let ollama_fut = self.probe_ollama_inner();
        let (_, _) = tokio::join!(builtin_fut, ollama_fut);
        self.scan_custom_models_inner().await;
        self.prune_stale_onnx_cache();
    }

    pub(super) async fn sync_builtins_inner(
        &self,
        auto_download: bool,
        force_download: bool,
        only_target: Option<&str>,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        let target_q = only_target
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
            .map(str::to_lowercase);

        for spec in self.builtins.iter() {
            if let Some(q) = &target_q {
                let stem_low = spec.stem.to_lowercase();
                let full_low = format!("{}/{}", spec.game_dir, spec.stem).to_lowercase();
                if stem_low != *q && full_low != *q && !stem_low.starts_with(q) {
                    continue;
                }
            }

            let dest = self
                .models_dir
                .join(spec.game_dir)
                .join(format!("{}.onnx", spec.stem));
            let expected_size = spec.meta.size_bytes;
            let expected_sha = spec.meta.sha256.as_deref();
            let game = resolve_game_from_meta_or_dir(
                &spec.meta,
                Some(spec.game_dir),
                self.registry.as_ref(),
            );

            let check_path = dest.clone();
            let exp_sha_owned = expected_sha.map(str::to_string);
            let verify_res = if force_download {
                VerifyOutcome::Missing
            } else {
                tokio::task::spawn_blocking(move || {
                    verify_onnx_file(&check_path, expected_size, exp_sha_owned.as_deref())
                })
                .await
                .unwrap_or(VerifyOutcome::Missing)
            };

            match verify_res {
                VerifyOutcome::Ok => {
                    let fp = read_onnx_fingerprint(&dest);
                    let disk_sz = std::fs::metadata(&dest).ok().map(|m| m.len());
                    let desc = format_onnx_description(&spec.meta, disk_sz, self.mcts_sims, true);
                    let mut st = self.write_state();
                    st.models.insert(
                        spec.stem.to_string(),
                        ModelRecord {
                            name: spec.stem.to_string(),
                            game,
                            is_builtin: true,
                            status: ModelStatus::Ready,
                            path: Some(dest.clone()),
                            meta: spec.meta.clone(),
                            description: desc,
                            fingerprint: Some(fp),
                        },
                    );
                    lines.push(format!("[OK]   {} (cached & verified)", spec.stem));
                }
                VerifyOutcome::Mismatch(reason) => {
                    let rename_note = match quarantine_corrupt_file(&dest) {
                        Ok(moved) => format!(
                            "[Model] Built-in '{}' failed integrity check ({reason}); renamed '{}' -> '{}'",
                            spec.stem,
                            dest.display(),
                            moved.display()
                        ),
                        Err(e) => format!(
                            "[Model] Built-in '{}' failed integrity check ({reason}); failed to rename '{}': {e}",
                            spec.stem,
                            dest.display()
                        ),
                    };
                    self.record_admin_warn(rename_note.clone());
                    if auto_download {
                        let res = self
                            .download_builtin_entry(spec, &dest, game, &mut lines)
                            .await;
                        if let Err(err) = res {
                            lines.push(format!("[FAIL] {} ({err})", spec.stem));
                        }
                    } else {
                        let mut st = self.write_state();
                        if let Some(rec) = st.models.get_mut(spec.stem) {
                            rec.status = ModelStatus::Error(reason.clone());
                            rec.path = None;
                            rec.fingerprint = None;
                        }
                        lines.push(format!("[WARN] {} quarantined ({reason})", spec.stem));
                    }
                }
                VerifyOutcome::Missing => {
                    if auto_download {
                        if force_download && dest.is_file() {
                            let _ = quarantine_corrupt_file(&dest);
                        }
                        let res = self
                            .download_builtin_entry(spec, &dest, game, &mut lines)
                            .await;
                        if let Err(err) = res {
                            lines.push(format!("[FAIL] {} ({err})", spec.stem));
                        }
                    } else {
                        let mut st = self.write_state();
                        if let Some(rec) = st.models.get_mut(spec.stem) {
                            rec.status = ModelStatus::Missing;
                            rec.path = None;
                            rec.fingerprint = None;
                        }
                        lines.push(format!("[MISS] {} (not cached)", spec.stem));
                    }
                }
            }
        }
        lines
    }

    async fn download_builtin_entry(
        &self,
        spec: &BuiltinModelSpec,
        dest: &Path,
        game: Option<String>,
        lines: &mut Vec<String>,
    ) -> Result<(), String> {
        let Some(url) = spec
            .meta
            .download_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            let msg = format!(
                "[Model] Built-in '{}' is missing and has no download_url in embedded metadata",
                spec.stem
            );
            self.record_admin_warn(msg.clone());
            let mut st = self.write_state();
            if let Some(rec) = st.models.get_mut(spec.stem) {
                rec.status = ModelStatus::Error("no download_url".to_string());
                rec.path = None;
                rec.fingerprint = None;
            }
            return Err("no download_url".to_string());
        };

        {
            let mut st = self.write_state();
            if let Some(rec) = st.models.get_mut(spec.stem) {
                rec.status = ModelStatus::Downloading;
            }
        }

        info!("[Model] Downloading built-in '{}' -> '{}'...", spec.stem, dest.display());
        match download_onnx_atomic(
            &self.http,
            url,
            dest,
            spec.meta.size_bytes,
            spec.meta.sha256.as_deref(),
        )
        .await
        {
            Ok((bytes, _sha)) => {
                let fp = read_onnx_fingerprint(dest);
                let desc = format_onnx_description(&spec.meta, Some(bytes), self.mcts_sims, true);
                {
                    let mut st = self.write_state();
                    st.models.insert(
                        spec.stem.to_string(),
                        ModelRecord {
                            name: spec.stem.to_string(),
                            game,
                            is_builtin: true,
                            status: ModelStatus::Ready,
                            path: Some(dest.to_path_buf()),
                            meta: spec.meta.clone(),
                            description: desc,
                            fingerprint: Some(fp),
                        },
                    );
                }
                let ok_msg = format!(
                    "[Model] Built-in '{}' ready ({}, verified SHA-256)",
                    spec.stem,
                    format_bytes(bytes)
                );
                self.record_admin_info(ok_msg);
                lines.push(format!("[OK]   {} downloaded ({})", spec.stem, format_bytes(bytes)));
                Ok(())
            }
            Err(err) => {
                let warn_msg = format!("[Model] Failed to download built-in '{}': {err}", spec.stem);
                self.record_admin_warn(warn_msg);
                let mut st = self.write_state();
                if let Some(rec) = st.models.get_mut(spec.stem) {
                    rec.status = ModelStatus::Error(err.clone());
                    rec.path = None;
                    rec.fingerprint = None;
                }
                Err(err)
            }
        }
    }

    async fn scan_custom_models_inner(&self) {
        let dir = self.models_dir.clone();
        let builtin_stems: std::collections::HashSet<String> = self
            .builtins
            .iter()
            .map(|b| b.stem.to_string())
            .collect();
        let found = tokio::task::spawn_blocking(move || collect_custom_model_files(&dir))
            .await
            .unwrap_or_default();

        let mut custom_records = Vec::new();
        for (stem, path, meta, subdir) in found {
            if builtin_stems.contains(&stem) {
                continue;
            }
            let verify_path = path.clone();
            let exp_size = meta.size_bytes;
            let exp_sha = meta.sha256.clone();
            let check = tokio::task::spawn_blocking(move || {
                verify_onnx_file(&verify_path, exp_size, exp_sha.as_deref())
            })
            .await
            .unwrap_or(VerifyOutcome::Missing);

            let game = resolve_game_from_meta_or_dir(&meta, subdir.as_deref(), self.registry.as_ref());
            match check {
                VerifyOutcome::Ok => {
                    let fp = read_onnx_fingerprint(&path);
                    let disk_sz = std::fs::metadata(&path).ok().map(|m| m.len());
                    let desc = format_onnx_description(&meta, disk_sz, self.mcts_sims, false);
                    custom_records.push(ModelRecord {
                        name: stem,
                        game,
                        is_builtin: false,
                        status: ModelStatus::Ready,
                        path: Some(path),
                        meta,
                        description: desc,
                        fingerprint: Some(fp),
                    });
                }
                VerifyOutcome::Mismatch(reason) => {
                    let warn_msg = format!(
                        "[Model] Custom model '{}' at '{}' failed integrity check ({reason}); skipped",
                        stem,
                        path.display()
                    );
                    self.record_admin_warn(warn_msg);
                    custom_records.push(ModelRecord {
                        name: stem,
                        game,
                        is_builtin: false,
                        status: ModelStatus::Error(reason),
                        path: None,
                        meta: meta.clone(),
                        description: format_onnx_description(&meta, meta.size_bytes, self.mcts_sims, false),
                        fingerprint: None,
                    });
                }
                VerifyOutcome::Missing => {}
            }
        }

        let mut st = self.write_state();
        st.models.retain(|_, rec| rec.is_builtin);
        for rec in custom_records {
            st.models.insert(rec.name.clone(), rec);
        }
    }

    async fn probe_ollama_inner(&self) -> CachedOllamaTags {
        let (online, models, admin_notice) = match self
            .http
            .get(format!("{}/api/tags", self.ollama_url))
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => match r.json::<OllamaTagsResponse>().await {
                Ok(mut parsed) => {
                    parsed.models.sort_by(|a, b| a.name.cmp(&b.name));
                    let items: Vec<(String, String)> = parsed
                        .models
                        .into_iter()
                        .map(|m| {
                            let desc = format_ollama_description(&m);
                            (m.name, desc)
                        })
                        .collect();
                    let notice = items.is_empty().then(|| "no models pulled yet".to_string());
                    (true, items, notice)
                }
                Err(e) => (false, Vec::new(), Some(format!("failed to parse /api/tags: {e}"))),
            },
            Ok(r) => (false, Vec::new(), Some(format!("HTTP {}", r.status()))),
            Err(_) => (
                false,
                Vec::new(),
                Some("unreachable (start `ollama serve`)".to_string()),
            ),
        };

        let fresh = CachedOllamaTags {
            online,
            models,
            admin_notice,
        };
        self.write_state().ollama = fresh.clone();
        fresh
    }

    pub(super) fn prune_stale_onnx_cache(&self) {
        let current_fps: HashMap<PathBuf, OnnxFileFingerprint> = {
            let st = self.read_state();
            st.models
                .values()
                .filter(|r| r.status == ModelStatus::Ready)
                .filter_map(|r| Some((r.path.clone()?, r.fingerprint?)))
                .collect()
        };
        if let Ok(mut cache) = self.onnx_cache.lock() {
            cache.retain(|path, (fp, _)| current_fps.get(path) == Some(fp));
        }
    }

    /// Pure in-memory read-only snapshot for clients (`bot.list`) and admin queries.
    /// Never performs disk scans, ONNX downloads, or Ollama HTTP requests.
    pub fn snapshot_for_game(&self, game_filter: Option<&str>) -> BotCatalogSnapshot {
        let canonical_filter = game_filter.map(|f| {
            self.registry
                .as_ref()
                .and_then(|reg| reg.get(f).ok())
                .map(|fac| fac.name())
                .unwrap_or(f)
        });
        let mut bots = vec![heuristic_entry(canonical_filter, self.registry.as_ref())];
        let st = self.read_state();

        let mut onnx_model_count = 0usize;
        for rec in st.models.values() {
            if rec.status != ModelStatus::Ready {
                continue;
            }
            let Some(path) = &rec.path else {
                continue;
            };
            if let Some(filter) = canonical_filter {
                match rec.game.as_deref() {
                    Some(g) if g.eq_ignore_ascii_case(filter) => {}
                    _ => continue,
                }
            }
            onnx_model_count += 1;
            bots.push(BotCatalogEntry {
                id: bots.len(),
                name: rec.name.clone(),
                kind: "onnx".to_string(),
                description: rec.description.clone(),
                game: rec.game.clone(),
                model_path: Some(path.clone()),
            });
        }

        let ollama_model_count = st.ollama.models.len();
        for (name, desc) in &st.ollama.models {
            bots.push(BotCatalogEntry {
                id: bots.len(),
                name: name.clone(),
                kind: "ollama".to_string(),
                description: desc.clone(),
                game: None,
                model_path: None,
            });
        }

        BotCatalogSnapshot {
            bots,
            onnx_model_count,
            models_dir: self.models_dir.display().to_string(),
            mcts_sims: self.mcts_sims,
            ollama_online: st.ollama.online,
            ollama_url: self.ollama_url.clone(),
            ollama_model_count,
            admin_notice: st.ollama.admin_notice.clone(),
        }
    }

    pub async fn list_available(&self) -> BotCatalogSnapshot {
        self.snapshot_for_game(None)
    }

    /// Pure read-only lookup of server-registered bots compatible with `game_filter`.
    pub async fn list_available_for_game(&self, game_filter: Option<&str>) -> BotCatalogSnapshot {
        self.snapshot_for_game(game_filter)
    }

    /// Admin-only refresh: re-verifies local cache (without auto-downloading), re-scans custom
    /// models in `models_dir`, and re-probes Ollama `/api/tags`.
    /// Pass `force_reload_onnx = true` to evict all cached ONNX runtime plans unconditionally.
    pub async fn refresh(&self, force_reload_onnx: bool) -> BotCatalogSnapshot {
        let _sync_guard = self.sync_lock.lock().await;
        if force_reload_onnx
            && let Ok(mut cache) = self.onnx_cache.lock()
        {
            cache.clear();
        }
        let (_, _) = tokio::join!(
            self.sync_builtins_inner(false, false, None),
            self.probe_ollama_inner(),
        );
        self.scan_custom_models_inner().await;
        self.prune_stale_onnx_cache();
        self.snapshot_for_game(None)
    }

    /// Admin-only Ollama re-probe (used after `ollama pull/rm` without touching ONNX models).
    pub async fn refresh_ollama(&self) -> BotCatalogSnapshot {
        let _sync_guard = self.sync_lock.lock().await;
        self.probe_ollama_inner().await;
        self.snapshot_for_game(None)
    }

    /// Single-flight offloaded ONNX model loader: prevents blocking Tokio IO threads and
    /// deduplicates concurrent loads of the same `.onnx` file.
    async fn load_or_get_onnx(&self, name: &str, path: &Path) -> Result<Arc<OnnxMctsBot>, String> {
        let (expected_fp, meta_override) = {
            let st = self.read_state();
            st.models
                .get(name)
                .map(|r| (r.fingerprint, Some(r.meta.clone())))
                .unwrap_or((None, None))
        };

        let cell = {
            let mut g = self
                .onnx_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((fp, existing)) = g.get(path)
                && expected_fp.is_none_or(|efp| *fp == efp)
            {
                existing.clone()
            } else {
                let fp = expected_fp.unwrap_or(OnnxFileFingerprint {
                    onnx: FileStamp {
                        len: 0,
                        modified: None,
                    },
                    meta: None,
                });
                let fresh = Arc::new(OnceCell::new());
                g.insert(path.to_path_buf(), (fp, fresh.clone()));
                fresh
            }
        };

        let bot = cell
            .get_or_try_init(|| async {
                let model_name = name.to_string();
                let model_path = path.to_path_buf();
                let sims = self.mcts_sims;
                let meta = meta_override.unwrap_or_else(|| read_onnx_meta(&model_path));
                let loaded = if let Some(pool) = &self.compute {
                    pool.spawn_cpu(move || {
                        OnnxMctsBot::load_with_meta(&model_name, &model_path, meta, sims)
                    })
                    .await
                    .map_err(|e| format!("ONNX load compute error: {e}"))??
                } else {
                    tokio::task::spawn_blocking(move || {
                        OnnxMctsBot::load_with_meta(&model_name, &model_path, meta, sims)
                    })
                    .await
                    .map_err(|e| format!("ONNX load task failed: {e}"))??
                };
                Ok::<Arc<OnnxMctsBot>, String>(Arc::new(loaded))
            })
            .await?;

        Ok(bot.clone())
    }

    pub async fn create_bot(&self, target: &str) -> Result<(BotCatalogEntry, Arc<dyn BotAgent>), String> {
        self.create_bot_for_game(target, None).await
    }

    pub async fn create_bot_for_game(
        &self,
        target: &str,
        game_filter: Option<&str>,
    ) -> Result<(BotCatalogEntry, Arc<dyn BotAgent>), String> {
        let query = target.trim();
        if query.is_empty() {
            return Err("Specify a bot id or name (run `bot list` to see available bots)".to_string());
        }

        // Zero-IO fast path for the built-in heuristic bot (id=0)
        if query == "0" || query.eq_ignore_ascii_case("heuristic") {
            return Ok((
                heuristic_entry(game_filter, self.registry.as_ref()),
                Arc::new(HeuristicBot),
            ));
        }

        let snap = self.snapshot_for_game(game_filter);

        let matched = if let Ok(id_num) = query.parse::<usize>() {
            snap.bots.iter().find(|b| b.id == id_num).cloned()
        } else {
            let low = query.to_lowercase();
            snap.bots
                .iter()
                .find(|b| b.name.to_lowercase() == low)
                .cloned()
                .or_else(|| {
                    let hits: Vec<_> = snap
                        .bots
                        .iter()
                        .filter(|b| b.name.to_lowercase().starts_with(&low))
                        .collect();
                    (hits.len() == 1).then(|| hits[0].clone())
                })
        };

        let Some(entry) = matched else {
            let names: Vec<String> = snap.bots.iter().map(|b| format!("{}:{}", b.id, b.name)).collect();
            return Err(format!("Unknown bot '{query}'. Available: [{}] (run `bot list`)", names.join(", ")));
        };

        let agent: Arc<dyn BotAgent> = match entry.kind.as_str() {
            "builtin" => Arc::new(HeuristicBot),
            "onnx" => {
                let path = entry
                    .model_path
                    .as_ref()
                    .ok_or_else(|| format!("ONNX model path missing for '{}'", entry.name))?;
                self.load_or_get_onnx(&entry.name, path).await?
            }
            "ollama" => Arc::new(OllamaBot::new(
                self.http.clone(),
                self.ollama_url.clone(),
                entry.name.clone(),
                self.ollama_timeout,
            )),
            other => return Err(format!("Unsupported bot kind '{other}'")),
        };

        Ok((entry, agent))
    }
}
