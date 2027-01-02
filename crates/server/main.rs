//! Binary entrypoint for the Rust async board game server.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use boardgame_protocol::DEFAULT_PORT;
use boardgame_server::bot::BotCatalog;
use boardgame_server::lobby::{DEFAULT_RECONNECT_GRACE_SEC, LobbyManager};
use boardgame_server::model_zoo::default_models_cache_dir;
use boardgame_server::tls::load_tls_acceptor;
use boardgame_server::{
    ComputePool, GameServer, ServerSecurityConfig, builtin_game_registry, default_builtin_game,
    default_thread_partition, distribute_initial_rooms,
};
use clap::Parser;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tracing::info;

#[derive(Debug, Parser)]
#[command(name = "boardgame-server", about = "Async Rust Online Board Game Server")]
struct Args {
    /// Bind address (default: 127.0.0.1 for local play, use 0.0.0.0 for LAN)
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Listen port
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,

    /// Maximum concurrent online players
    #[arg(long, default_value_t = 30)]
    max_players: usize,

    /// Maximum concurrent rooms (default: max(max_players, rooms, 30))
    #[arg(long)]
    max_rooms: Option<usize>,

    /// Initial rooms created on startup (split evenly between Splendor and Texas Hold'em)
    #[arg(long, default_value_t = 4)]
    rooms: usize,

    /// Override default turn timeout in seconds (default: unlimited / 0)
    #[arg(long)]
    turn_timeout: Option<u64>,

    /// Number of Tokio async IO worker threads (default: partitioned with --cpu-threads to avoid oversubscription)
    #[arg(long)]
    io_threads: Option<usize>,

    /// Number of dedicated worker threads in the ComputePool for heavy game logic
    #[arg(long)]
    cpu_threads: Option<usize>,

    /// Ollama HTTP server URL for local LLM bot discovery and inference
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Timeout in seconds for each Ollama LLM bot decision before heuristic fallback
    #[arg(long, default_value_t = 30)]
    ollama_timeout: u64,

    /// Cache directory for built-in and custom `.onnx` neural bot models
    /// (defaults to $BOARDGAME_MODELS_DIR or ~/.cache/boardgame-server/models)
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Determinized MCTS simulations per move for local ONNX bots (0 = pure neural policy)
    #[arg(long, default_value_t = 64)]
    mcts_sims: usize,

    /// Disable automatic startup loading/downloading of built-in ONNX models and startup Ollama probing
    /// (manage models strictly via admin `model` / `ollama` / `refresh` commands)
    #[arg(long, alias = "no-auto-load-model", default_value_t = false)]
    no_auto_models: bool,

    /// Path to PEM certificate chain to enable TLS (requires --tls-key)
    #[arg(long)]
    tls_cert: Option<PathBuf>,

    /// Path to PEM private key to enable TLS (requires --tls-cert)
    #[arg(long)]
    tls_key: Option<PathBuf>,

    /// Seconds to hold a disconnected player's active match seat before forfeiting (0 = disabled)
    #[arg(long, default_value_t = DEFAULT_RECONNECT_GRACE_SEC)]
    reconnect_grace: u64,

    /// Idle read timeout in seconds for authenticated connections
    #[arg(long, default_value_t = 90)]
    idle_timeout: u64,

    /// Timeout in seconds to complete TLS handshake and auth.login after TCP connect
    #[arg(long, default_value_t = 10)]
    login_timeout: u64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let args = Args::parse();
    let total_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let (default_io, _default_cpu) = default_thread_partition(total_cpus);
    let io_threads = args.io_threads.unwrap_or(default_io).max(1);
    let cpu_threads = args
        .cpu_threads
        .unwrap_or_else(|| total_cpus.saturating_sub(io_threads).max(1))
        .max(1);

    let io_idx = AtomicUsize::new(0);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(io_threads)
        .thread_name_fn(move || format!("game-io-{}", io_idx.fetch_add(1, Ordering::Relaxed)))
        .enable_all()
        .build()?;

    runtime.block_on(async_main(args, total_cpus, io_threads, cpu_threads))
}

async fn async_main(
    args: Args,
    total_cpus: usize,
    io_threads: usize,
    cpu_threads: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    info!(
        "Thread partition ({total_cpus} logical cores): {io_threads} Tokio IO worker(s) + {cpu_threads} Rayon CPU worker(s)"
    );
    let models_dir = args.models_dir.unwrap_or_else(default_models_cache_dir);
    let compute = ComputePool::new(cpu_threads)?;
    let bot_catalog = BotCatalog::new(args.ollama_url, Duration::from_secs(args.ollama_timeout))
        .with_models_dir(models_dir, args.mcts_sims);
    let registry = builtin_game_registry();
    let initial_rooms = distribute_initial_rooms(&registry, args.rooms);
    let default_game = default_builtin_game(&registry);
    let max_rooms = resolve_max_rooms(args.max_rooms, args.max_players, args.rooms);
    let lobby = LobbyManager::new_with_initial_rooms(
        registry,
        args.max_players,
        max_rooms,
        &initial_rooms,
        default_game,
        args.turn_timeout,
        compute,
        bot_catalog,
    );
    lobby.set_reconnect_grace_sec(args.reconnect_grace);

    let security = ServerSecurityConfig {
        max_connections: args.max_players.saturating_mul(4).max(64),
        login_timeout: Duration::from_secs(args.login_timeout.max(1)),
        idle_timeout: Duration::from_secs(args.idle_timeout.max(5)),
        ..ServerSecurityConfig::default()
    };
    let mut game_server = GameServer::new(lobby).with_security_config(security);
    match (&args.tls_cert, &args.tls_key) {
        (Some(cert), Some(key)) => {
            let acceptor = load_tls_acceptor(cert, key)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
            game_server = game_server.with_tls(acceptor);
        }
        (None, None) => {}
        _ => {
            return Err("Both --tls-cert and --tls-key must be provided together to enable TLS".into());
        }
    }
    let server = Arc::new(game_server);

    // Background startup model sync (non-blocking to TCP bind):
    // verifies/downloads embedded built-in ONNX cache + probes Ollama once unless `--no-auto-models` is set.
    let auto_models = !args.no_auto_models;
    let startup_catalog = server.lobby.bot_catalog().clone();
    tokio::spawn(async move {
        startup_catalog.sync_startup(auto_models).await;
    });

    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr).await?;

    // Ctrl+C graceful shutdown
    let shutdown_sig = server.shutdown_handle();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            shutdown_sig.notify_waiters();
        }
    });

    // Optional interactive admin console when attached to a TTY
    if std::io::stdin().is_terminal() {
        let admin_srv = server.clone();
        tokio::spawn(async move {
            println!("Type 'help' for server admin commands.");
            let mut lines = BufReader::new(tokio::io::stdin()).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let out = admin_srv.execute_admin_command(&line).await;
                if !out.is_empty() {
                    println!("{out}");
                }
                if matches!(line.trim().to_lowercase().as_str(), "quit" | "exit") {
                    break;
                }
            }
        });
    }

    server.serve_listener(listener).await?;
    Ok(())
}

fn resolve_max_rooms(
    max_rooms_arg: Option<usize>,
    max_players: usize,
    initial_rooms: usize,
) -> usize {
    match max_rooms_arg {
        Some(limit) => limit.max(initial_rooms).max(1),
        None => max_players.max(initial_rooms).max(30),
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_max_rooms;

    #[test]
    fn max_rooms_defaults_and_clamps_safely() {
        assert_eq!(resolve_max_rooms(None, 30, 4), 30);
        assert_eq!(resolve_max_rooms(None, 12, 4), 30);
        assert_eq!(resolve_max_rooms(None, 200, 4), 200);
        assert_eq!(resolve_max_rooms(None, 30, 40), 40);
        assert_eq!(resolve_max_rooms(Some(100), 30, 4), 100);
        assert_eq!(resolve_max_rooms(Some(2), 30, 6), 6);
        assert_eq!(resolve_max_rooms(Some(0), 30, 0), 1);
    }
}
