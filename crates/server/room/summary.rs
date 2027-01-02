//! Typed wire-compatible room, seat, spectator, and lobby summary DTOs.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomStatus {
    Waiting,
    Playing,
}

impl RoomStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Waiting => "WAITING",
            Self::Playing => "PLAYING",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SeatSummary {
    pub seat: usize,
    pub name: String,
    pub status: &'static str,
    pub room_id: u32,
    pub ready: bool,
    pub is_bot: bool,
    pub disconnected: bool,
    pub bot_model: Option<String>,
    pub delegate_model: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeatSlotSummary {
    pub seat: usize,
    pub occupant: Option<SeatSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpectatorSummary {
    pub name: String,
    pub status: &'static str,
    pub room_id: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LobbySeatBrief {
    pub name: String,
    pub is_bot: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bot_model: Option<String>,
}

/// Lean room summary for paginated lobby listings (omits `config_help`, `seats`, `spectators`).
#[derive(Debug, Clone, Serialize)]
pub struct LobbyRoomSummary {
    pub room_id: u32,
    pub game: &'static str,
    pub status: &'static str,
    pub player_count: usize,
    pub spectator_count: usize,
    pub max_players: usize,
    pub config: BTreeMap<String, Value>,
    pub players: Vec<LobbySeatBrief>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoomSummary {
    pub room_id: u32,
    pub game: &'static str,
    pub status: &'static str,
    pub player_count: usize,
    pub spectator_count: usize,
    pub min_players: usize,
    pub max_players: usize,
    pub config: BTreeMap<String, Value>,
    pub config_help: BTreeMap<String, String>,
    pub players: Vec<SeatSummary>,
    pub seats: Vec<SeatSlotSummary>,
    pub spectators: Vec<SpectatorSummary>,
}

impl RoomSummary {
    /// Project into the compact lobby-list wire representation.
    pub fn to_lobby_summary(&self) -> LobbyRoomSummary {
        LobbyRoomSummary {
            room_id: self.room_id,
            game: self.game,
            status: self.status,
            player_count: self.player_count,
            spectator_count: self.spectator_count,
            max_players: self.max_players,
            config: self.config.clone(),
            players: self
                .players
                .iter()
                .map(|p| LobbySeatBrief {
                    name: p.name.clone(),
                    is_bot: p.is_bot,
                    bot_model: p.bot_model.clone(),
                })
                .collect(),
        }
    }
}
