# 架构设计说明（`splendor-rust`）

> 如需接入新游戏，请参阅 **[ADDING_A_GAME.md](ADDING_A_GAME.md)**；通信协议细则请参阅 **[PROTOCOL.md](PROTOCOL.md)**。

## 1. 多语言混合分层架构

```text
  ┌──────────────────────────┐        ┌───────────────────────────────────┐
  │ Rust Client (client-rs)  │        │ Python Client (client-py/, uv)    │
  │ CLI 默认 | --features gui│        │ --mode cli | --tui (Textual) | MCP│
  │ (iced 原生桌面 GUI 可选) │        │                                   │
  └────────────┬─────────────┘        └─────────────────┬─────────────────┘
               └──────────────────┬─────────────────────┘
                                  │ TCP + 4B BE Length + UTF-8 JSON (v2.0)
                                  │ (客户端只看纯模型列表，完全不感知 Ollama)
                                  ▼
+===========================================================================+
|                  boardgame-server (Rust / Tokio Multi-Thread)             |
|                                                                           |
|  Admin Console (report / ollama <args> / kick / lock)                     |
|                                                                           |
|  ClientHandle (per-conn mpsc 无阻塞写队列) ──▶ LobbyManager ──▶ BotCatalog |
|                                                  │                │       |
|                    ┌─────────────────────────────┼────────┐   GET /api/tags
|                    ▼                             ▼        │       ▼       |
|           Room #0 (Tokio Mutex)         Room #1 (Mutex)   │  ollama serve |
|             ├─ Seat::Human / Seat::Bot                    │ (--ollama-url)|
|             ├─ Box<dyn GameMatch> (+ Bot hooks)           │       ▲       |
|             ├─ 代数版本号 TimerTask                        │       │       |
|             └─ 两段式无锁 BotTask ──(POST /api/chat)──────┼───────┘       |
|                    │                                                      |
|                    ▼  (重计算游戏/未来 MCTS+ONNX 按需调用)                 |
|           ComputePool (独立 Rayon 线程池: spawn_cpu / spawn_cpu_timeout)   |
+===========================================================================+
```

---

## 2. 核心并发与隔离设计

1. **网络 IO 与重计算线程隔离（`crates/engine/src/compute.rs`）**：
   - 框架全局维护独立的 `ComputePool`（封装 `rayon::ThreadPool` + `tokio::sync::oneshot`），通过 `GameMatch::apply_action(..., compute: &ComputePool)` 与 `BotAgent::decide(..., compute: &ComputePool)` 注入。
   - 轻计算游戏（如 `SplendorMatch`）直接同步完成，零开销；重计算逻辑（如未来 MCTS + ONNX 搜索）调用 `compute.spawn_cpu(move || ...).await` 在 Rayon 线程池多核运行，绝不阻塞 Tokio 网络线程和其他房间。
2. **房间级细粒度锁（`crates/server/src/room.rs`）**：
   - 每个 `Room` 持有独立的 `tokio::sync::Mutex<RoomInner>`。房间 A 的重计算或状态更新不会阻塞大厅和房间 B。
3. **无阻塞客户端写通道（`crates/server/src/session.rs`）**：
   - 每个人类连接拆分为独立读写协程，广播仅向 `mpsc::UnboundedSender<Envelope>` 入队，慢连接绝不拖慢房间锁释放。
4. **单文件分发**：
   - `crates/engine/src/splendor/cards.json` 通过 `include_str!` 编译期内嵌，所有依赖静态链接；`cargo build --release` 产出两个完全独立的单文件可执行程序 `boardgame-server` 与 `boardgame-client`。

---

## 3. 服务端托管 Bot 体系（`crates/server/src/bot.rs` & `room.rs`）

为了做到 **“客户端完全不感知底层推理后端（Ollama / 内置规则 / 未来 MCTS+ONNX），且扩展新游戏无需重写 Bot 调度与推理代码”**，服务端按“发现与创建”和“对局推理”两个阶段做了清晰解耦：

### 3.1 四大核心组件关系与生命周期

```text
  [1. 发现与创建阶段: 大厅 / 进房准备]              [2. 对局推理阶段: 每轮到 Bot 回合]

  Client: bot list / bot add <id|name>            Room (持有 Arc<dyn BotAgent>)
         │                                                │ 1) 调用 GameMatch 钩子构造 BotTurnContext:
         ▼                                                │    - legal_actions()
  ┌──────────────┐   GET {ollama_url}/api/tags            │    - bot_rules_prompt()
  │  BotCatalog  │ ──────────────────────────► Ollama     │    - bot_prompt_summary() (默认 JSON fallback)
  │ (目录/工厂)   │                            Server     │    - heuristic_pick()
  └──────┬───────┘                                        │ 2) 释放 Room 锁 (无锁异步)
         │ create_bot("0" | "1" | "qwen3:8b")             ▼
         │ 按需实例化并返回 Arc<dyn BotAgent>       ┌──────────────────────────────┐
         ├─────────────────────────┐              │  trait BotAgent (游戏无关)    │
         ▼                         ▼              │  decide(ctx, compute) -> 落子 │
  ┌──────────────┐         ┌──────────────┐       └──────────┬──────────┬────────┘
  │ HeuristicBot │         │  OllamaBot   │                  │          │
  │ (id=0, 无状态)│         │ (持有last_plan│                 ▼          ▼
  └──────────────┘         │  微上下文记忆) │       ┌──────────────┐  ┌──────────────┐
                           └──────────────┘       │ HeuristicBot │  │  OllamaBot   │
                                                  │ 直接取引擎的 │  │ POST /api/chat│
                                                  │ heuristic结果│  │ 失败时自动降级│
                                                  └──────────────┘  └──────┬───────┘
                                                                           │ fallback
                                                                           ▼
                                                                    HeuristicBot::pick_best()
```

- **`BotCatalog`（目录与工厂）**：只在 `bot list`、`bot add`、`auto` 和管理员 `report` 时工作。
  - `id = 0` 固定注册内置 `heuristic`；
  - 扫描 `--models-dir`（默认 `models/`）下的 `*.onnx` 专用神经网络模型（读取伴随 `.meta.json` 描述并按路径缓存 `Arc<OnnxMctsBot>` 共享权重）；
  - 实时向 `--ollama-url`（默认 `http://127.0.0.1:11434`）请求 `GET /api/tags`，解析模型的 `details`（`family`、`parameter_size`、`quantization_level`）与体积生成纯模型描述；
  - **前后端运维隔离**：向客户端返回 `bot.list` 时严格剥离 `ollama_online`、`ollama_url`、模型文件路径等后端细节，客户端只看到干净的模型列表；ONNX 模型数量与 Ollama 状态仅向服务端管理员 `report b` 暴露。
- **`BotAgent`（统一异步 Trait）**：房间座位 `SeatKind::Bot` 与人类托管字段 `RoomSeat.delegate` 均仅持有 `Arc<dyn BotAgent>`，对上层完全隐藏实现差异。
- **`HeuristicBot`（游戏无关规则封装）**：本身不包含任何具体游戏规则，直接返回引擎 `GameMatch::heuristic_pick()` 给出的最优合法动作下标；既是 `id = 0` 的零延迟默认 Bot，也是其他 Bot 异常/超时时的兜底引擎。
- **`OnnxMctsBot`（专用神经网络 + Determinized PUCT MCTS）**：
  - 使用纯 Rust `tract-onnx`（零 C++ 依赖）加载离线训练导出的 `.onnx` 权重（输入 `541` 维规范化视角特征，输出 `72` 维策略 logits 与价值标量）；
  - 通过 `BotAgent::needs_match_snapshot() == true` 按需克隆轻量 `GameMatch` 状态，在 `ComputePool`（Rayon 独立线程池）上执行 Determinized PUCT MCTS（对隐藏牌堆与对手盲留牌做均匀后验重采样，支持同玩家多子阶段与 2–4 人局价值向量回传）；
  - 详见离线训练与基准文档 **[training/splendor/README.md](training/splendor/README.md)**。
- **`OllamaBot`（游戏无关大模型封装）**：每个入房的 LLM Bot 持有独立实例，内存仅保留 1 句 `last_plan` 滚动便签；通过 Ollama `/api/chat` 原生 **`format` JSON Schema** 强制输出 `{"thought", "plan", "choice", "chat"}`，从编号列表中选择合法动作。

### 3.2 游戏无关解耦：`GameMatch` 的 4 个 Bot 钩子

为了让不同交互结构的新游戏（选坐标、出多张牌、下注等）都能零改动接入全部 Bot，`crates/engine/src/base.rs` 在 `GameMatch` 上定义了 1 个必选 + 3 个带默认回退的可选方法：

1. **`legal_actions(&self, player_id) -> Vec<LegalAction>`（必选）**：枚举当前阶段全部合法动作 `(action_json, label)`，一份逻辑同时服务于 LLM 单选题、启发式选招和未来 MCTS/DL 动作掩码。
2. **`bot_rules_prompt(&self) -> String`（可选）**：系统提示词，默认提供通用桌游策略提示，具体游戏可重写。
3. **`bot_prompt_summary(&self, player_id) -> String`（可选）**：发给 LLM 的当前盘面摘要；**若新游戏未重写，默认自动 fallback 为 `get_view(Some(player_id))` 的紧凑 JSON**。
4. **`heuristic_pick(&self, player_id, legal_actions) -> usize`（可选）**：返回启发式选招下标；**若新游戏未重写，默认 fallback 为 `0`（首个合法动作）**。

#### 《璀璨宝石》内置启发式打分机制（`SplendorMatch::heuristic_pick`）
- **`CHOOSE_NOBLE`**：直接领取首位满足条件的贵族（分值相同）。
- **`DISCARD_GEMS`**：优先弃掉持有数量最多的普通宝石，黄金（`Y`）打 `-1000` 最后考虑。
- **`MAIN`**：先根据场上贵族缺口计算各色权重，再寻找“距离最近且分值/贵族价值最高”的目标牌计算缺口色；随后对所有合法动作单步静态估值：
  - **买保留牌 / 买场上牌**：`1000 + 分数×120 + 匹配贵族权重×35 + 牌级×12`（能买牌永远优先）；
  - **拿宝石**：`300 + 颗数×20 + 命中目标牌缺口×80 + 贵族权重×8`，若会超过 10 颗上限则 `-90`；
  - **保留牌**：明牌 `110` / 盲抽 `60`，场上有黄金且未满 10 颗 `+40`。

### 3.3 极简微上下文、双层容错与两段式无锁调度

- **无状态 + 极简微上下文**：每次请求 Ollama 仅发当前 `board_summary` + 带编号 `legal_actions` + 最近 6 条战报（`RoomInner.recent_events`）+ 上回合 1 句 `Your Previous Plan`，避免长对话上下文随回合膨胀。
- **双层容错**：`choice` 越界时附带合法范围自动重试 1 次；若 Ollama 离线、HTTP 报错或超时（`--ollama-timeout`，默认 30s），立即降级使用 `HeuristicBot`，对局永不卡死。
- **两段式无锁调度**：
  ```text
  [持 Room 锁，微秒级] 抽 BotTurnContext + 递增/读取 bot_gen -> 释放 Room 锁
          │
          ▼
  [无锁 tokio::spawn]  await agent.decide(ctx, &compute) (不阻塞聊天/退房/其他桌)
          │
          ▼
  [重新持 Room 锁]     校验 bot_gen 未过期且仍在 Playing -> apply_action -> 广播 -> 递归检测下一行动者
  ```
- **生命周期管理**：Bot 入房即 `ready = true`（复赛保持准备）；当房间内**最后一位人类玩家离开或断线**时，自动取消在途 Bot 任务并清空房间内所有 Bot。
- **对局中实时托管模式（`game.delegate` / `auto <id|name|off>`）**：
  - 人类座位 `RoomSeat` 在保留 `SeatKind::Human(ClientHandle)` 的同时，增加可选字段 `delegate: Option<DelegatedBot>`。
  - 开启托管后，人类仍实时接收全部 `game.state` 与事件推送（可围观自己的 Bot 与对手实时出招），同时 `maybe_trigger_bot_locked` 通过 `seat.active_bot_agent()` 统一调度该玩家的回合，且禁止手动落子与在途 Bot 竞态；
  - 随时执行 `auto off`（或点击 GUI 的 `Stop Auto-Play`）立即清除 `delegate`、中止在途 Bot 任务并恢复手动控制；对局结束自动清零 `delegate`。

---

## 4. 服务端管理员控制台（Admin Console）

在服务端 TTY 终端可直接输入管理命令（无需切到其他终端）：
- `report [-h | p/player | b/bot | r/room | a/all]`：空参数等价 `report -h`；可按需分别查看在线玩家、**Ollama 后端状态与可用 Bot 模型**、房间/座位明细或完整汇总报告。
- `ollama <args...>`：自动注入 `OLLAMA_HOST=<--ollama-url>` 并转发至本机 `ollama` CLI（支持 `ollama list`、`ollama ps`、`ollama pull <model>`、`ollama rm <model>`、`ollama show <model>` 等非交互命令；自动拦截会占用终端的 `ollama serve` / `ollama run`）。
- **统一房间日志前缀**：所有源自房间的 `info` / `warn` / `error` 日志（包括 Bot 推理超时、降级与非法动作兜底）均由服务端房间框架统一前置 `[Room #<id> | <game>]`，便于多桌并发时快速定位问题。
- `lock` / `unlock` / `kick <user...>` / `kickall` / `quit`。
