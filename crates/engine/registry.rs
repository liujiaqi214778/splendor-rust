//! Plugin registry mapping game names to GameFactory implementations.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::base::GameFactory;

#[derive(Clone, Default)]
pub struct GameRegistry {
    factories: HashMap<String, Arc<dyn GameFactory>>,
    aliases: HashMap<String, String>,
    order: Vec<String>,
}

impl GameRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, factory: Arc<dyn GameFactory>) {
        let key = factory.name().to_lowercase();
        if !self.factories.contains_key(&key) {
            self.order.push(key.clone());
        }
        self.factories.insert(key, factory);
    }

    pub fn register_alias(&mut self, alias: &str, canonical_name: &str) {
        let a = alias.trim().to_lowercase();
        let c = canonical_name.trim().to_lowercase();
        if !a.is_empty() && self.factories.contains_key(&c) {
            self.aliases.insert(a, c);
        }
    }

    pub fn get(&self, name: &str) -> Result<Arc<dyn GameFactory>, String> {
        let raw = name.trim().to_lowercase();
        let key = self.aliases.get(&raw).cloned().unwrap_or(raw);
        self.factories.get(&key).cloned().ok_or_else(|| {
            let available = self.list_names().join(", ");
            format!("Unknown game '{name}'. Available: [{available}]")
        })
    }

    pub fn list_names(&self) -> Vec<&'static str> {
        self.order
            .iter()
            .filter_map(|k| self.factories.get(k).map(|f| f.name()))
            .collect()
    }

    /// Fetch the game-specific built-in heuristic bot description, if registered.
    pub fn heuristic_description(&self, game_name: &str) -> Option<String> {
        self.get(game_name)
            .ok()
            .map(|f| f.heuristic_bot_description())
    }

    pub fn list_specs(&self) -> Vec<Value> {
        self.order
            .iter()
            .filter_map(|k| self.factories.get(k))
            .map(|f| {
                json!({
                    "name": f.name(),
                    "min_players": f.min_players(),
                    "max_players": f.max_players(),
                    "turn_timeout_sec": f.default_turn_timeout(),
                })
            })
            .collect()
    }
}
