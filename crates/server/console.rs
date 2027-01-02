//! Interactive async admin console backed by `rustyline-async`.
//!
//! When both stdin and stdout are attached to a TTY, provides a shell-like `> ` prompt with
//! in-memory Up/Down command history and routes all `tracing` logs + command outputs through
//! `rustyline_async::SharedWriter` so background server logs never corrupt the active input line.

use std::io::{self, IsTerminal, Write};
use std::sync::{Arc, Mutex};

use boardgame_server::GameServer;
use rustyline_async::{Readline, ReadlineError, ReadlineEvent, SharedWriter};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::task::JoinHandle;
use tracing::warn;

const ADMIN_PROMPT: &str = "> ";
const MAX_HISTORY_ENTRIES: usize = 500;
const ADMIN_CMD_QUEUE_CAP: usize = 32;

/// Dynamic `tracing_subscriber` writer that emits straight to stdout before/after the interactive
/// prompt is active and switches to `SharedWriter` while `> ` is live.
#[derive(Clone, Default)]
pub(crate) struct ConsoleLogWriter {
    shared: Arc<Mutex<Option<SharedWriter>>>,
}

impl ConsoleLogWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn attach(&self, writer: SharedWriter) {
        *self.shared.lock().unwrap_or_else(|e| e.into_inner()) = Some(writer);
    }

    pub(crate) fn detach(&self) {
        *self.shared.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

pub(crate) enum ConsoleLogGuard {
    Shared(SharedWriter),
    Stdout(io::Stdout),
}

impl Write for ConsoleLogGuard {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Shared(w) => match w.write(buf) {
                Ok(n) => Ok(n),
                // Avoid stalling or failing tracing formatting if the terminal output ring is full.
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => Ok(buf.len()),
                Err(_) => io::stdout().write(buf),
            },
            Self::Stdout(out) => out.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Shared(w) => w.flush(),
            Self::Stdout(out) => out.flush(),
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for ConsoleLogWriter {
    type Writer = ConsoleLogGuard;

    fn make_writer(&'a self) -> Self::Writer {
        let shared = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        match shared {
            Some(w) => ConsoleLogGuard::Shared(w),
            None => ConsoleLogGuard::Stdout(io::stdout()),
        }
    }
}

/// Spawn the interactive admin console if stdin is a TTY.
///
/// Returns a `JoinHandle` that should be awaited during shutdown so terminal raw mode is always
/// cleanly restored before the process exits.
pub(crate) fn spawn_admin_console(
    server: Arc<GameServer>,
    log_writer: ConsoleLogWriter,
) -> Option<JoinHandle<()>> {
    if !io::stdin().is_terminal() {
        return None;
    }

    if io::stdout().is_terminal() {
        match Readline::new(ADMIN_PROMPT.to_string()) {
            Ok((rl, writer)) => return Some(spawn_readline_console(server, log_writer, rl, writer)),
            Err(err) => {
                warn!(
                    "Interactive readline prompt unavailable ({err}); falling back to plain stdin admin console"
                );
            }
        }
    }

    Some(spawn_plain_console(server))
}

fn spawn_readline_console(
    server: Arc<GameServer>,
    log_writer: ConsoleLogWriter,
    mut rl: Readline,
    mut writer: SharedWriter,
) -> JoinHandle<()> {
    rl.set_max_history(MAX_HISTORY_ENTRIES);
    log_writer.attach(writer.clone());
    let _ = writeln!(
        writer,
        "Type 'help' for server admin commands. (Up/Down: history, Ctrl+C/Ctrl+D or 'quit': exit)"
    );

    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<String>(ADMIN_CMD_QUEUE_CAP);
    let exec_srv = server.clone();
    let mut exec_writer = writer.clone();
    let exec_handle = tokio::spawn(async move {
        while let Some(cmd) = cmd_rx.recv().await {
            let out = exec_srv.execute_admin_command(&cmd).await;
            if !out.is_empty() {
                write_line(&mut exec_writer, &out).await;
            }
        }
    });

    let shutdown_sig = server.shutdown_handle();
    tokio::spawn(async move {
        let shutdown_notified = shutdown_sig.notified();
        tokio::pin!(shutdown_notified);
        shutdown_notified.as_mut().enable();

        loop {
            tokio::select! {
                biased;
                _ = &mut shutdown_notified => break,
                ev = rl.readline() => match ev {
                    Ok(ReadlineEvent::Line(line)) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        rl.add_history_entry(trimmed.to_string());
                        if is_quit_command(trimmed) {
                            let out = server.execute_admin_command(trimmed).await;
                            if !out.is_empty() {
                                write_line(&mut writer, &out).await;
                            }
                            break;
                        }
                        if cmd_tx.try_send(trimmed.to_string()).is_err() {
                            write_line(&mut writer, "Admin command queue is busy; please wait.")
                                .await;
                        }
                    }
                    Ok(ReadlineEvent::Interrupted | ReadlineEvent::Eof) => {
                        write_line(&mut writer, "Shutting down server...").await;
                        shutdown_sig.notify_waiters();
                        break;
                    }
                    Err(ReadlineError::Closed) => break,
                    Err(ReadlineError::IO(err)) => {
                        write_line(&mut writer, &format!("Admin console IO error: {err}")).await;
                        break;
                    }
                }
            }
        }

        drop(cmd_tx);
        exec_handle.abort();
        log_writer.detach();
        let _ = rl.flush();
        // Dropping `rl` disables terminal raw mode cleanly.
        drop(rl);
    })
}

async fn write_line(writer: &mut SharedWriter, text: &str) {
    let mut msg = text.to_string();
    if !msg.ends_with('\n') {
        msg.push('\n');
    }
    let _ = futures::AsyncWriteExt::write_all(writer, msg.as_bytes()).await;
}

fn spawn_plain_console(server: Arc<GameServer>) -> JoinHandle<()> {
    let shutdown_sig = server.shutdown_handle();
    tokio::spawn(async move {
        println!("Type 'help' for server admin commands.");
        let shutdown_notified = shutdown_sig.notified();
        tokio::pin!(shutdown_notified);
        shutdown_notified.as_mut().enable();

        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        loop {
            tokio::select! {
                biased;
                _ = &mut shutdown_notified => break,
                res = lines.next_line() => match res {
                    Ok(Some(line)) => {
                        let out = server.execute_admin_command(&line).await;
                        if !out.is_empty() {
                            println!("{out}");
                        }
                        if is_quit_command(line.trim()) {
                            break;
                        }
                    }
                    Ok(None) | Err(_) => break,
                }
            }
        }
    })
}

fn is_quit_command(trimmed: &str) -> bool {
    trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit")
}

#[cfg(test)]
mod tests {
    use super::{ConsoleLogWriter, is_quit_command};
    use std::io::Write;
    use tracing_subscriber::fmt::MakeWriter;

    #[test]
    fn quit_command_detection_is_case_insensitive() {
        assert!(is_quit_command("quit"));
        assert!(is_quit_command("QUIT"));
        assert!(is_quit_command("exit"));
        assert!(is_quit_command("Exit"));
        assert!(!is_quit_command("help"));
        assert!(!is_quit_command("quit now"));
    }

    #[test]
    fn console_log_writer_defaults_to_stdout_and_detaches_cleanly() {
        let writer = ConsoleLogWriter::new();
        let mut guard = writer.make_writer();
        assert!(guard.write(b"").is_ok());
        assert!(guard.flush().is_ok());
        writer.detach();
    }
}
