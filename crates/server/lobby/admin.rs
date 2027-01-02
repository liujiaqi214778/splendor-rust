//! Admin console controls (lock/kick/shutdown) and live diagnostic reports for `LobbyManager`.

use std::sync::Arc;

use crate::room::Room;
use crate::session::ClientHandle;

use super::LobbyManager;

impl LobbyManager {
    pub async fn set_locked(&self, locked: bool) {
        self.write_inner().locked = locked;
    }

    pub async fn kick_player(&self, name: &str, reason: &str) -> bool {
        let online_target = self.read_inner().players.get(name).map(|p| p.handle.clone());
        if let Some(h) = online_target {
            h.kick(reason);
            self.disconnect_immediate(h.conn_id).await;
            return true;
        }
        let disc_room = {
            let mut g = self.write_inner();
            g.disconnected_sessions.remove(name).and_then(|disc| {
                disc.grace_task.abort();
                g.rooms.get(&disc.room_id).cloned()
            })
        };
        if let Some(room) = disc_room {
            if room.remove_player(name, "was kicked from").await {
                self.maybe_gc_dynamic_room(&room).await;
            }
            return true;
        }
        false
    }

    pub async fn kick_all(&self, reason: &str) {
        let handles: Vec<ClientHandle> = self
            .read_inner()
            .players
            .values()
            .map(|p| p.handle.clone())
            .collect();
        for h in handles {
            h.kick(reason);
            self.disconnect_immediate(h.conn_id).await;
        }
        let disc_entries: Vec<(String, Option<Arc<Room>>)> = {
            let mut g = self.write_inner();
            let drained: Vec<_> = g.disconnected_sessions.drain().collect();
            drained
                .into_iter()
                .map(|(name, disc)| {
                    disc.grace_task.abort();
                    let room = g.rooms.get(&disc.room_id).cloned();
                    (name, room)
                })
                .collect()
        };
        for (name, room_opt) in disc_entries {
            if let Some(room) = room_opt
                && room.remove_player(&name, "was kicked from").await
            {
                self.maybe_gc_dynamic_room(&room).await;
            }
        }
    }

    pub async fn shutdown(&self) {
        self.set_locked(true).await;
        {
            let mut g = self.write_inner();
            for (_, disc) in g.disconnected_sessions.drain() {
                disc.grace_task.abort();
            }
        }
        let rooms: Vec<Arc<Room>> = self.read_inner().rooms.values().cloned().collect();
        for r in rooms {
            r.shutdown().await;
        }
        self.kick_all("Server is shutting down").await;
    }

    pub fn report_help() -> &'static str {
        "Usage: report <scope>\n  \
         report p | player   Online players & connection summary\n  \
         report b | bot      Ollama backend status & available bot models\n  \
         report r | room     Room statuses, seats, and active games\n  \
         report a | all      Full server report (uptime, players, bots, rooms)\n  \
         report -h           Show this help"
    }

    pub async fn format_report(&self, scope: Option<&str>) -> String {
        let mode = match scope.map(|s| s.trim().to_lowercase()).as_deref() {
            None | Some("") | Some("-h") | Some("--help") | Some("help") => {
                return Self::report_help().to_string();
            }
            Some("p") | Some("player") | Some("players") => "player",
            Some("b") | Some("bot") | Some("bots") => "bot",
            Some("r") | Some("room") | Some("rooms") => "room",
            Some("a") | Some("all") => "all",
            Some(other) => return format!("Unknown report scope '{other}'.\n{}", Self::report_help()),
        };

        let mut sections = Vec::new();
        let (online, disconnected, locked, logins, attempts) = {
            let g = self.read_inner();
            (
                g.players.len(),
                g.disconnected_sessions.len(),
                g.locked,
                g.total_logins,
                g.total_attempts,
            )
        };
        let disc_suffix = if disconnected > 0 {
            format!(", {disconnected} reconnecting")
        } else {
            String::new()
        };

        if mode == "all" {
            let up = self.started_at.elapsed().as_secs();
            sections.push(format!(
                "Server: Uptime {}h {}m {}s | Locked: {locked} | CPU pool: {}/{} active ({} queued)\n\
                 Connections: {online}/{} online{disc_suffix} ({logins} logged in / {attempts} attempted)",
                up / 3600,
                (up % 3600) / 60,
                up % 60,
                self.compute.active_jobs(),
                self.compute.num_threads(),
                self.compute.queued_jobs(),
                self.max_players
            ));
        }

        if mode == "player" || mode == "all" {
            let snap = self.lobby_snapshot().await;
            let mut lines = Vec::new();
            if mode == "player" {
                lines.push(format!(
                    "Online players: {online}/{}{disc_suffix} | Locked: {locked} | Connections: {logins} logged in / {attempts} attempted",
                    self.max_players
                ));
            }
            lines.push("Players:".to_string());
            let players = snap["players"].as_array().cloned().unwrap_or_default();
            if players.is_empty() {
                lines.push("  (none)".to_string());
            } else {
                for (i, p) in players.iter().enumerate() {
                    let tag = p["room_id"].as_u64().map(|r| format!(" (Room #{r})")).unwrap_or_default();
                    lines.push(format!(
                        "  {}. {} [{}]{tag}",
                        i + 1,
                        p["name"].as_str().unwrap_or("?"),
                        p["status"].as_str().unwrap_or("?")
                    ));
                }
            }
            sections.push(lines.join("\n"));
        }

        if mode == "bot" || mode == "all" {
            let bot_snap = self.bot_catalog.snapshot_for_game(None);
            let mut lines = vec![
                format!("ONNX Models: {}", bot_snap.format_onnx_admin_status()),
                format!("Ollama: {}", bot_snap.format_admin_status()),
                "Active Server Bots:".to_string(),
            ];
            for b in &bot_snap.bots {
                lines.push(format!("  {:>2}: {:<22} {}", b.id, b.name, b.description));
            }
            lines.push(self.bot_catalog.format_model_status());
            sections.push(lines.join("\n"));
        }

        if mode == "room" || mode == "all" {
            let summaries = self.collect_room_summaries();
            let mut lines = vec!["Rooms:".to_string()];
            for s in summaries {
                let members: Vec<String> = s
                    .players
                    .iter()
                    .map(|p| {
                        if p.is_bot {
                            format!("{}[BOT:{}]", p.name, p.bot_model.as_deref().unwrap_or("bot"))
                        } else {
                            p.name.clone()
                        }
                    })
                    .collect();
                let mem_str = if members.is_empty() { "(empty)".to_string() } else { members.join(", ") };
                let spec_str = if s.spectators.is_empty() {
                    String::new()
                } else {
                    let names: Vec<&str> = s.spectators.iter().map(|sp| sp.name.as_str()).collect();
                    format!(" | Spectators: {}", names.join(", "))
                };
                lines.push(format!(
                    "  Room #{} [{}] - {} ({}/{}) | {mem_str}{spec_str}",
                    s.room_id, s.game, s.status, s.player_count, s.max_players
                ));
            }
            sections.push(lines.join("\n"));
        }

        sections.join("\n")
    }
}
