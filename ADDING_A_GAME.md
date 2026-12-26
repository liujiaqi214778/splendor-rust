# 扩展新游戏开发指南（`ADDING_A_GAME.md`）

本文档说明如何在 `splendor-rust` 框架中接入一款新的回合制桌游（如五子棋、象棋、德州扑克、UNO 等）。
得益于核心 Trait 抽象，**大厅、房间、超时计时器、聊天、重计算线程池以及全部服务端托管 Bot（含 `OllamaBot` 与 `HeuristicBot`）均为游戏无关设计**，新游戏无需修改服务端网络层和 Bot 调度层即可直接复用。

---

## 整体接入步骤一览

```text
  Step 1: crates/engine/src/<your_game>/   实现 GameMatch + GameFactory（核心规则 + 可选 Bot 钩子）
  Step 2: crates/engine/src/registry.rs    在 GameRegistry::with_builtin_games() 中注册工厂
  Step 3: crates/client-rs/                添加 Rust CLI 棋盘渲染与命令解析（可选）
  Step 4: client-py/client/renderers/      添加 Python CLI 渲染器与命令解析（可选，自动支持 CLI）
  Step 5: client-py/client/tui/            添加 Textual TUI 棋盘组件（可选）
  Step 6: 单元 & 端到端测试                验证规则、legal_actions 合法性、Bot 对战与断线清理
```

---

## Step 1：在 `crates/engine` 实现游戏引擎

在 `crates/engine/src/` 下新建模块目录（例如 `crates/engine/src/gomoku/mod.rs`），并在 `crates/engine/src/lib.rs` 导出。

### 1.1 必须实现的 `GameMatch` 方法

参考 [crates/engine/src/base.rs](crates/engine/src/base.rs)：

| 方法 | 职责说明 |
| :--- | :--- |
| `game_name(&self)` | 返回游戏唯一名称（如 `"Gomoku"`），与 `GameFactory::name()` 一致 |
| `player_order(&self)` | 返回当前仍在对局中的玩家顺序 |
| `current_actors(&self)` | 返回当前有权行动的玩家列表（回合制为 1 人，同时出牌制可多人） |
| `legal_actions(&self, player_id)` | 枚举该玩家当前阶段所有合法动作 `Vec<LegalAction>`（`{ action: Value, label: String }`） |
| `apply_action(&mut self, player_id, action, compute)` | 校验并原子执行动作，返回 `Vec<DomainEvent>`；重计算可卸载到 `compute` |
| `handle_timeout(&mut self, player_id)` | 回合超时时的默认兜底动作（如自动 pass 或随机出牌） |
| `remove_player(&mut self, player_id)` | 玩家中途退出/断线时的状态清理与判负逻辑 |
| `get_view(&self, viewer_id)` | 返回面向 `viewer_id` 的脱敏视图 JSON（**隐藏其他玩家的暗牌/手牌**） |
| `is_over(&self)` / `get_result(&self)` | 判断对局是否结束并返回结算 JSON（`winners`, `rankings`, `summary`） |

> **关键设计**：不同游戏的交互结构（如坐标落子 `{"type":"place","x":7,"y":7}`、出多张牌、加注等）全部封装在 `LegalAction.action` 里。`OllamaBot` 只做“从 `0..N-1` 中选整数 `choice`”的单选题，服务端直接取出 `legal_actions[choice].action` 喂给 `apply_action()`，因此**任意交互结构的新游戏都能零改动接入 Ollama 大模型 Bot**。

### 1.2 可选实现的 3 个 Bot 钩子（带默认 Fallback）

`GameMatch` 提供 3 个带默认实现的钩子，新游戏**不重写也能直接跑通 `heuristic` 和本地 Ollama Bot**，按需重写即可显著提升棋力和节省 Token：

```rust
impl GameMatch for MyGameMatch {
    // 1. [可选] 系统提示词：告诉 LLM 本游戏目标、核心规则与策略要点
    //    默认：通用桌游提示词
    fn bot_rules_prompt(&self) -> String {
        "You are a strong Gomoku AI...".to_string()
    }

    // 2. [可选] 决定发送给 Ollama 的盘面文本格式
    //    默认 fallback：直接把 self.get_view(Some(player_id)) 序列化为紧凑 JSON 发给 LLM！
    fn bot_prompt_summary(&self, player_id: &str) -> String {
        // 自定义精简 ASCII 盘面，大幅减少 Token 消耗并提升小模型理解力
        format!("Board:\n{}", self.render_compact_board())
    }

    // 3. [可选] 内置 heuristic Bot（以及 Ollama 离线/超时降级时）的选招逻辑
    //    返回 legal_actions 中的下标；默认 fallback：返回 0（选第一个合法动作）
    fn heuristic_pick(&self, player_id: &str, legal_actions: &[LegalAction]) -> usize {
        // 对每个 legal_action 做静态评分，返回得分最高的索引
        0
    }
}
```

### 1.3 重计算游戏如何使用 `ComputePool`

如果新游戏的规则校验或内置 AI 计算耗时超过几毫秒，**切勿在 `apply_action` 里直接同步阻塞 Tokio 线程**，请使用框架注入的 `compute: &ComputePool`：

```rust
fn apply_action<'a>(
    &'a mut self,
    player_id: &'a str,
    action: Value,
    compute: &'a ComputePool,
) -> BoxFuture<'a, Result<Vec<DomainEvent>, RuleError>> {
    let snapshot = self.state.clone();
    Box::pin(async move {
        // 在独立 Rayon 线程池执行重计算，绝不阻塞大厅和其他房间
        let next_state = compute
            .spawn_cpu(move || heavy_rules_or_eval(snapshot, &action))
            .await
            .map_err(|e| RuleError::new(e.to_string()))??;
        self.state = next_state;
        Ok(vec![DomainEvent::new("move", "Applied heavy move")])
    })
}
```

### 1.4 实现 `GameFactory`

```rust
pub struct MyGameFactory;

impl GameFactory for MyGameFactory {
    fn name(&self) -> &'static str { "MyGame" }
    fn min_players(&self) -> usize { 2 }
    fn max_players(&self) -> usize { 4 }

    // 可选：支持开局前 `set <key> <value>` 参数配置
    fn default_config(&self) -> BTreeMap<String, Value> { /* ... */ }
    fn config_help(&self) -> BTreeMap<String, String> { /* ... */ }
    fn parse_config_option(&self, key: &str, raw: &Value) -> Result<(String, Value), RuleError> { /* ... */ }

    fn create_match(
        &self,
        player_ids: &[String],
        seed: Option<u64>,
        config: &BTreeMap<String, Value>,
    ) -> Result<Box<dyn GameMatch>, RuleError> {
        Ok(Box::new(MyGameMatch::new(player_ids, seed, config)?))
    }
}
```

---

## Step 2：注册到 `GameRegistry`

打开 `crates/engine/src/registry.rs`，在 `GameRegistry::with_builtin_games()` 中加一行：

```rust
reg.register(Arc::new(crate::my_game::MyGameFactory));
```

注册完成后，服务端无需任何改动即可支持：
- 客户端执行 `create MyGame` 创建新游戏房间；
- `set` 修改开局参数；
- `bot list` / `bot add <id|name>` 直接往该游戏房间添加 `heuristic` 或本地 Ollama 大模型 Bot。

---

## Step 3：接入客户端界面（按需）

1. **Rust CLI（`crates/client-rs/src/`）**：
   - 在 `render.rs` 中根据 `game == "MyGame"` 分发棋盘渲染；
   - 在 `main.rs` 的对局命令解析与 `command_help()`（支持 `<cmd> -h`）中添加新游戏指令。
2. **Python CLI（`client-py/client/renderers/`）**：
   - 新建 `my_game.py` 继承 `GameRenderer`，实现 `render_board(view, viewer)`、`parse_command(tokens)`、`help_text()`；
   - 在 `client-py/client/renderers/__init__.py` 注册到 `RENDERER_REGISTRY`。
3. **Python Textual TUI（`client-py/client/tui/`，可选）**：
   - 新建可交互盘面 Widget 并在 `app.py` 切入 `pane-game` 时按 `game` 名称挂载。

---

## Step 4：必写验证测试

建议至少为新游戏补充三类测试（参考 `crates/engine/src/splendor/mod.rs` 中的测试）：

1. **`legal_actions` 完备性测试**：遍历 `legal_actions(actor)` 返回的每一个动作，在克隆状态上调用 `apply_action` 均必须返回 `Ok`（确保 LLM 选任意编号都不会触发规则报错）。
2. **`heuristic_pick` 边界测试**：验证返回值始终落在 `0..legal_actions.len()` 内，且连续自动推进能够正常打完一局不死循环。
3. **暗信息脱敏测试**（若为不完全信息游戏）：验证 `get_view(Some(opponent))` 不会泄露当前玩家的隐藏手牌/暗牌。
