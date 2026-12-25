//! Plugin registry mapping game names to GameFactory implementations.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::base::GameFactory;
use crate::splendor::SplendorFactory;

#[derive(Clone, Default)]
pub struct GameRegistry {
    factories: HashMap<String, Arc<dyn GameFactory>>,
    order: Vec<String>,
}

impl GameRegistry {
    pub fn with_builtin_games() -> Self {
        let mut reg = Self::default();
        reg.register(Arc::new(SplendorFactory));
        reg
    }

    pub fn register(&mut self, factory: Arc<dyn GameFactory>) {
        let key = factory.name().to_lowercase();
        if !self.factories.contains_key(&key) {
            self.order.push(key.clone());
        }
        self.factories.insert(key, factory);
    }

    pub fn get(&self, name: &str) -> Result<Arc<dyn GameFactory>, String> {
        let key = name.trim().to_lowercase();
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
