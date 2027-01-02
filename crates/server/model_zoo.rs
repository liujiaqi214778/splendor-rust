//! Embedded built-in Model Zoo metadata, user cache resolution, SHA-256 verification,
//! corrupt-file quarantine, atomic HTTP downloads, and ONNX proto inspection.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ring::digest::{Context, SHA256};
use serde::{Deserialize, Serialize};
use tract_onnx::prelude::Framework;

include!(concat!(env!("OUT_DIR"), "/embedded_models.rs"));

const HF_ORIGIN: &str = "https://huggingface.co";

/// Serializable ONNX model metadata (`.meta.json`).
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct OnnxModelMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional inference mode: `"gumbel_mcts"` (default) or `"policy_sample"` (direct neural policy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_mode: Option<String>,
    /// Softmax sampling temperature when `inference_mode == "policy_sample"` (default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Optional absolute path for admin-added local ONNX files stored outside `models_dir`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
}

/// Parsed built-in model entry embedded in the `boardgame-server` binary.
#[derive(Debug, Clone)]
pub struct BuiltinModelSpec {
    pub game_dir: &'static str,
    pub stem: &'static str,
    pub meta: OnnxModelMeta,
}

/// Return all built-in models embedded via `build.rs` / `include_str!`.
pub fn builtin_models() -> Vec<BuiltinModelSpec> {
    EMBEDDED_MODEL_METAS
        .iter()
        .filter_map(|raw| {
            let meta: OnnxModelMeta = serde_json::from_str(raw.meta_json).ok()?;
            Some(BuiltinModelSpec {
                game_dir: raw.game_dir,
                stem: raw.stem,
                meta,
            })
        })
        .collect()
}

/// Resolve default cache directory for ONNX models when `--models-dir` is omitted.
///
/// Priority:
/// 1. `BOARDGAME_MODELS_DIR` env var
/// 2. `$XDG_CACHE_HOME/boardgame-server/models` (or `%LOCALAPPDATA%\boardgame-server\models` on Windows)
/// 3. `$HOME/.cache/boardgame-server/models`
/// 4. Fallback relative `./models`
pub fn default_models_cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("BOARDGAME_MODELS_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("boardgame-server")
                .join("models");
        }
    }
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("boardgame-server")
                .join("models");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".cache")
                .join("boardgame-server")
                .join("models");
        }
    }
    PathBuf::from("models")
}

/// Resolve Hugging Face download URL with optional `HF_ENDPOINT` mirror override.
pub fn resolve_download_url(url: &str) -> String {
    if let Ok(mirror) = std::env::var("HF_ENDPOINT") {
        let clean = mirror.trim().trim_end_matches('/');
        if !clean.is_empty()
            && let Some(rest) = url.strip_prefix(HF_ORIGIN)
        {
            return format!("{clean}{rest}");
        }
    }
    url.to_string()
}

/// Compute lowercase hex SHA-256 digest of a file on disk.
pub fn compute_sha256_hex(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut ctx = Context::new(&SHA256);
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    Ok(bytes_to_hex(ctx.finish().as_ref()))
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyOutcome {
    Ok,
    Missing,
    Mismatch(String),
}

/// Verify an ONNX file against optional `size_bytes` and `sha256` from metadata.
pub fn verify_onnx_file(
    path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> VerifyOutcome {
    let Ok(md) = fs::metadata(path) else {
        return VerifyOutcome::Missing;
    };
    if !md.is_file() {
        return VerifyOutcome::Missing;
    }
    let actual_size = md.len();
    if let Some(exp) = expected_size
        && exp > 0
        && actual_size != exp
    {
        return VerifyOutcome::Mismatch(format!(
            "size mismatch (got {actual_size} bytes, expected {exp})"
        ));
    }
    if let Some(exp_sha) = expected_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        match compute_sha256_hex(path) {
            Ok(actual_sha) => {
                if !actual_sha.eq_ignore_ascii_case(exp_sha) {
                    let got_short = &actual_sha[..actual_sha.len().min(12)];
                    let exp_short = &exp_sha[..exp_sha.len().min(12)];
                    return VerifyOutcome::Mismatch(format!(
                        "sha256 mismatch (got {got_short}..., expected {exp_short}...)"
                    ));
                }
            }
            Err(e) => {
                return VerifyOutcome::Mismatch(format!("failed to read file for sha256: {e}"));
            }
        }
    }
    VerifyOutcome::Ok
}

/// Rename a corrupted/mismatched cached file to `<file>.corrupt.<unix_ts>` before re-downloading.
pub fn quarantine_corrupt_file(path: &Path) -> io::Result<PathBuf> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.onnx");
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    for suffix in 0u32..100 {
        let candidate_name = if suffix == 0 {
            format!("{fname}.corrupt.{ts}")
        } else {
            format!("{fname}.corrupt.{ts}.{suffix}")
        };
        let candidate = parent.join(candidate_name);
        if !candidate.exists() {
            fs::rename(path, &candidate)?;
            return Ok(candidate);
        }
    }
    let fallback = parent.join(format!("{fname}.corrupt.{ts}.bak"));
    fs::rename(path, &fallback)?;
    Ok(fallback)
}

/// Stream-download an ONNX file atomically via a `.part` sibling, verifying optional size & SHA-256.
pub async fn download_onnx_atomic(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> Result<(u64, String), String> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!("failed to create model cache directory '{}': {e}", parent.display())
        })?;
    }

    let resolved = resolve_download_url(url);
    let mut resp = http
        .get(&resolved)
        .header(reqwest::header::USER_AGENT, "boardgame-server-model-zoo/2.0")
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| format!("download request to '{resolved}' failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "download from '{resolved}' returned HTTP {}",
            resp.status()
        ));
    }

    let part_path = {
        let mut s = dest.as_os_str().to_os_string();
        s.push(".part");
        PathBuf::from(s)
    };
    let mut out = File::create(&part_path)
        .map_err(|e| format!("failed to create temp file '{}': {e}", part_path.display()))?;

    let mut ctx = Context::new(&SHA256);
    let mut total_bytes = 0u64;
    let stream_res: Result<(), String> = async {
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("network read error while downloading '{resolved}': {e}"))?
        {
            out.write_all(&chunk)
                .map_err(|e| format!("disk write error '{}': {e}", part_path.display()))?;
            ctx.update(&chunk);
            total_bytes = total_bytes.saturating_add(chunk.len() as u64);
        }
        out.flush()
            .map_err(|e| format!("disk flush error '{}': {e}", part_path.display()))?;
        Ok(())
    }
    .await;

    if let Err(err) = stream_res {
        drop(out);
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }
    drop(out);

    let actual_sha = bytes_to_hex(ctx.finish().as_ref());
    if let Some(exp) = expected_size
        && exp > 0
        && total_bytes != exp
    {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "downloaded size mismatch for '{}' (got {total_bytes} bytes, expected {exp})",
            dest.display()
        ));
    }
    if let Some(exp_sha) = expected_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !actual_sha.eq_ignore_ascii_case(exp_sha)
    {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "downloaded SHA-256 mismatch for '{}' (got {}, expected {})",
            dest.display(),
            &actual_sha[..actual_sha.len().min(12)],
            &exp_sha[..exp_sha.len().min(12)]
        ));
    }

    fs::rename(&part_path, dest).map_err(|e| {
        let _ = fs::remove_file(&part_path);
        format!("failed to finalize '{}': {e}", dest.display())
    })?;

    Ok((total_bytes, actual_sha))
}

/// Automatic inspection metadata extracted directly from an `.onnx` file.
#[derive(Debug, Clone)]
pub struct OnnxInspection {
    pub size_bytes: u64,
    pub parameters: u64,
    pub sha256: String,
    pub obs_dim: Option<usize>,
    pub action_dim: Option<usize>,
    pub value_dim: Option<usize>,
}

/// Inspect an ONNX file on disk to extract exact file size, parameter count, SHA-256, and I/O dims.
pub fn inspect_onnx_file(path: &Path) -> Result<OnnxInspection, String> {
    let md = fs::metadata(path)
        .map_err(|e| format!("cannot stat ONNX file '{}': {e}", path.display()))?;
    if !md.is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    let size_bytes = md.len();
    let sha256 = compute_sha256_hex(path)
        .map_err(|e| format!("failed to compute SHA-256 of '{}': {e}", path.display()))?;

    let proto = tract_onnx::onnx()
        .proto_model_for_path(path)
        .map_err(|e| format!("failed to parse ONNX protobuf '{}': {e}", path.display()))?;

    let mut parameters = 0u64;
    let mut obs_dim = None;
    let mut action_dim = None;
    let mut value_dim = None;

    if let Some(graph) = &proto.graph {
        for init in &graph.initializer {
            if init.dims.is_empty() {
                parameters = parameters.saturating_add(1);
            } else {
                let elems = init
                    .dims
                    .iter()
                    .fold(1u64, |acc, &d| acc.saturating_mul(d.max(0) as u64));
                parameters = parameters.saturating_add(elems);
            }
        }
        // Extract last static dimension from first non-initializer graph input and first two outputs.
        let init_names: std::collections::HashSet<&str> = graph
            .initializer
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        if let Some(inp) = graph
            .input
            .iter()
            .find(|i| !init_names.contains(i.name.as_str()))
        {
            obs_dim = extract_last_dim(inp);
        }
        if let Some(out0) = graph.output.first() {
            action_dim = extract_last_dim(out0);
        }
        if let Some(out1) = graph.output.get(1) {
            value_dim = extract_last_dim(out1);
        }
    }

    Ok(OnnxInspection {
        size_bytes,
        parameters,
        sha256,
        obs_dim,
        action_dim,
        value_dim,
    })
}

fn extract_last_dim(vi: &tract_onnx::pb::ValueInfoProto) -> Option<usize> {
    use tract_onnx::pb::tensor_shape_proto::dimension::Value as DimVal;
    use tract_onnx::pb::type_proto::Value as TypeVal;
    let ty = vi.r#type.as_ref()?.value.as_ref()?;
    let TypeVal::TensorType(tt) = ty;
    let shape = tt.shape.as_ref()?;
    let last = shape.dim.last()?.value.as_ref()?;
    match last {
        DimVal::DimValue(v) if *v > 0 => Some(*v as usize),
        _ => None,
    }
}

pub fn format_param_count(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.2}B", params as f64 / 1e9)
    } else if params >= 1_000_000 {
        format!("{:.2}M", params as f64 / 1e6)
    } else if params >= 1_000 {
        format!("{:.1}K", params as f64 / 1e3)
    } else {
        format!("{params}")
    }
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.2} GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1_024 {
        format!("{:.1} KB", bytes as f64 / 1_024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Format client-facing bot description with `(built-in)` marker for embedded models and `[MCTS:N]`/`[Policy]` tag.
pub fn format_onnx_description(
    meta: &OnnxModelMeta,
    disk_size_bytes: Option<u64>,
    mcts_sims: usize,
    is_builtin: bool,
) -> String {
    let sim_tag = if meta
        .inference_mode
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("policy_sample"))
    {
        "[Policy]".to_string()
    } else if mcts_sims > 0 {
        format!("[MCTS:{mcts_sims}]")
    } else {
        "[0-sim]".to_string()
    };

    let builtin_tag = if is_builtin { " (built-in)" } else { "" };

    if let Some(desc) = meta
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let has_builtin = desc.to_lowercase().contains("(built-in)");
        let btag = if is_builtin && !has_builtin {
            " (built-in)"
        } else {
            ""
        };
        return format!("{desc}{btag} {sim_tag}");
    }

    let mut extras = Vec::new();
    if let Some(p) = meta.parameters.filter(|&p| p > 0) {
        extras.push(format_param_count(p));
    }
    if let Some(sz) = disk_size_bytes.or(meta.size_bytes).filter(|&s| s > 0) {
        extras.push(format_bytes(sz));
    }
    let stats = if extras.is_empty() {
        String::new()
    } else {
        format!(" ({})", extras.join(", "))
    };
    format!("Dedicated Neural ONNX{stats}{builtin_tag} {sim_tag}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_builtin_models_parse_cleanly_and_mark_builtin() {
        let builtins = builtin_models();
        assert!(
            !builtins.is_empty(),
            "build.rs must embed models/<game>/*.meta.json manifests"
        );
        for spec in &builtins {
            assert!(
                spec.meta.game.is_some(),
                "built-in '{}' should declare game",
                spec.stem
            );
            assert!(
                spec.meta.sha256.as_deref().is_some_and(|s| s.len() == 64),
                "built-in '{}' should declare 64-hex sha256",
                spec.stem
            );
            let desc = format_onnx_description(&spec.meta, spec.meta.size_bytes, 64, true);
            assert!(
                desc.contains("(built-in)"),
                "built-in description must contain '(built-in)': {desc}"
            );
        }
    }

    #[test]
    fn verify_and_quarantine_corrupt_file_works() {
        let dir = std::env::temp_dir().join(format!(
            "boardgame-model-zoo-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let fpath = dir.join("dummy.onnx");
        fs::write(&fpath, b"hello-onnx-bytes").unwrap();
        let sha = compute_sha256_hex(&fpath).unwrap();

        assert_eq!(verify_onnx_file(&fpath, Some(16), Some(&sha)), VerifyOutcome::Ok);
        assert!(matches!(
            verify_onnx_file(&fpath, Some(16), Some("0000000000000000")),
            VerifyOutcome::Mismatch(_)
        ));
        assert!(matches!(
            verify_onnx_file(&fpath, Some(99), Some(&sha)),
            VerifyOutcome::Mismatch(_)
        ));

        let moved = quarantine_corrupt_file(&fpath).unwrap();
        assert!(!fpath.exists());
        assert!(moved.is_file());
        assert!(moved.file_name().unwrap().to_str().unwrap().contains(".corrupt."));

        let _ = fs::remove_dir_all(&dir);
    }
}
