//! Binary entrypoint for the Rust async board game server.

use std::io::IsTerminal;
use std::sync::Arc;
use std::time::Duration;

use boardgame_engine::ComputePool;
use boardgame_protocol::DEFAULT_PORT;
use boardgame_server::GameServer;
use boardgame_server::bot::BotCatalog;
use boardgame_server::lobby::LobbyManager;
use clap::Parser;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;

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

    /// Initial rooms created on startup (split evenly between Splendor and Texas Hold'em)
    #[arg(long, default_value_t = 4)]
    rooms: usize,

    /// Override default turn timeout in seconds (default: unlimited / 0)
    #[arg(long)]
    turn_timeout: Option<u64>,

    /// Number of dedicated worker threads in the ComputePool for heavy game logic
    #[arg(long)]
    cpu_threads: Option<usize>,

    /// Ollama HTTP server URL for local LLM bot discovery and inference
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Timeout in seconds for each Ollama LLM bot decision before heuristic fallback
    #[arg(long, default_value_t = 30)]
    ollama_timeout: u64,

    /// Directory containing local dedicated `.onnx` neural bot models
    #[arg(long, default_value = "models")]
    models_dir: String,

    /// Determinized MCTS simulations per move for local ONNX bots (0 = pure neural policy)
    #[arg(long, default_value_t = 64)]
    mcts_sims: usize,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let args = Args::parse();
    let compute = match args.cpu_threads {
        Some(n) => ComputePool::new(n)?,
        None => ComputePool::default_sized(),
    };
    let bot_catalog = BotCatalog::new(args.ollama_url, Duration::from_secs(args.ollama_timeout))
        .with_models_dir(args.models_dir, args.mcts_sims);
    let splendor_rooms = args.rooms.div_ceil(2);
    let holdem_rooms = args.rooms - splendor_rooms;
    let lobby = LobbyManager::new_with_initial_rooms(
        args.max_players,
        30,
        &[("Splendor", splendor_rooms), ("TexasHoldem", holdem_rooms)],
        "Splendor",
        args.turn_timeout,
        compute,
        bot_catalog,
    );
    let server = Arc::new(GameServer::new(lobby));

    // Warm bot discovery cache once on startup (off-thread, non-blocking to TCP bind)
    let warm_catalog = server.lobby.bot_catalog().clone();
    tokio::spawn(async move {
        let _ = warm_catalog.list_available().await;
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
