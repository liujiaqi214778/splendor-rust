# 架构设计说明（`splendor-rust`）

## 1. 多语言混合分层架构

```text
  ┌──────────────────────────┐        ┌───────────────────────────────────┐
  │ Rust CLI (client-rs)     │        │ Python Client (client-py/, uv)    │
  │ 单文件二进制纯命令行     │        │ --mode cli | --tui (Textual) | MCP│
  └────────────┬─────────────┘        └─────────────────┬─────────────────┘
               └──────────────────┬─────────────────────┘
                                  │ TCP + 4B BE Length + UTF-8 JSON (v2.0)
                                  ▼
+===========================================================================+
|                  boardgame-server (Rust / Tokio Multi-Thread)             |
|                                                                           |
|  ClientHandle (per-conn mpsc 无阻塞写队列) ──▶ LobbyManager ──▶ BotCatalog |
|                                                  │                │       |
|                    ┌─────────────────────────────┼────────┐   GET /api/tags
|                    ▼                             ▼        │       ▼       |
|           Room #0 (Tokio Mutex)         Room #1 (Mutex)   │  ollama serve |
|             ├─ Seat::Human / Seat::Bot                    │  (11434 HTTP) |
|             ├─ Box<dyn GameMatch> (+ legal_actions)       │       ▲       |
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

为了在客户端做到 **“用户只执行 `bot list` / `bot add <id|name>`，完全不感知底层是内置算法、Ollama 大模型还是未来 MCTS+ONNX”**，服务端在引擎层与房间层实现了四项核心机制：

### 3.1 统一合法动作枚举：`GameMatch::legal_actions`
- 引擎层新增 `GameMatch::legal_actions(&self, player_id) -> Vec<LegalAction>`，将当前阶段（`MAIN`、`DISCARD_GEMS`、`CHOOSE_NOBLE`）下所有合法动作打包为 `(action_json, human_label)` 列表。
- 一份逻辑三处复用：
  1. **给 `OllamaBot` 做带编号单选题**，彻底消除小模型手写指令算错折扣或拼错参数导致的非法招；
  2. **给 `HeuristicBot` 直接评分选招**，用作零依赖默认 Bot 及降级兜底；
  3. **给未来 MCTS + DL / ONNX 策略网络**提供合法动作掩码。

### 3.2 动态模型发现：`BotCatalog`
- `bot.list` 触发 `BotCatalog::list_available()`：
  - `id = 0` 固定注册内置 `heuristic`（无需启动 Ollama 也可立即游玩）；
  - 实时向 `--ollama-url`（默认 `http://127.0.0.1:11434`）发起异步 `GET /api/tags`（2 秒超时），自动将本地已拉取的模型（与 `ollama list` 一致）映射为 `id = 1..N` 的 `<id, bot_name>` 列表返回给客户端；
  - 若 Ollama 未启动，接口优雅返回 `ollama_online: false` 与提示文案，不报错。

### 3.3 `BotAgent` Trait、JSON Schema 约束与极简微上下文
所有服务端托管 Bot 均实现统一的 `BotAgent::decide(ctx, compute) -> BotDecision`：
- **`OllamaBot`**：
  - 使用 Ollama `/api/chat` 原生 **`format` JSON Schema** 强制约束返回 `{"thought", "plan", "choice", "chat"}`，避免自由文本解析失败。
  - **无状态 + 极简微上下文**：每步只发送当前棋盘紧凑摘要、带编号的 `legal_actions`，外加两项极低开销的微上下文：
    1. **最近 6 条事件摘要**（`RoomInner.recent_events`），让模型感知对手刚刚抢了什么色或保留了什么牌；
    2. **1 句滚动自我计划便签（`last_plan`）**：`OllamaBot` 内存仅保留上一回合输出的 1 句 `plan` 拼入下一回合，既维持多步连贯策略，又避免长对话上下文随回合膨胀拖慢本地 8B/14B 模型。
  - **双层容错降级**：若 `choice` 越界则附带合法范围自动重试 1 次；若 Ollama 未启动、HTTP 失败或超时（默认 30s），自动无缝降级调用 `HeuristicBot::pick_best(&ctx)` 并在房间内发出降级提示，牌局永不卡死。

### 3.4 两段式无锁 Bot 调度与生命周期清理
```text
[阶段 1: 持 Room 锁，微秒级]
  检测到当前行动者为 SeatKind::Bot -> 提取 view + legal_actions + recent_events + bot_gen -> 立即释放 Room 锁
      │
      ▼
[阶段 2: 无锁 tokio::spawn 异步执行]
  await agent.decide(ctx, &compute)  (HTTP 等 Ollama 或 Rayon 算 MCTS 期间，房间聊天/退房/其他桌完全无阻塞)
      │
      ▼
[阶段 3: 重新获取 Room 锁]
  核对 bot_gen 未过期且状态仍为 Playing -> apply_action -> 广播新棋盘与可选 chat -> 递归检测下一行动者是否仍为 Bot
```
- **自动准备与复赛**：Bot 入房即 `ready = true`；一局结束后人类重置为未准备，Bot 仍保持 `ready = true` 方便立刻再来一局。
- **空房自动清理**：当房间内**最后一个人类玩家离开或断线**时，服务端自动取消进行中的 Bot 任务并清空房间内所有 Bot，防止 Bot 在空房中死循环空耗本机 GPU/CPU。
