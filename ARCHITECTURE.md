# 架构设计说明（`splendor-rust`）

## 1. 多语言混合分层架构

```text
  ┌──────────────────────────┐        ┌───────────────────────────────────┐
  │ Rust CLI (client-rs)     │        │ Python Client (client-py/, uv)    │
  │ 单文件二进制纯命令行     │        │ --mode cli | --tui (Textual TUI)  │
  └────────────┬─────────────┘        └─────────────────┬─────────────────┘
               └──────────────────┬─────────────────────┘
                                  │ TCP + 4B BE Length + UTF-8 JSON (v2.0)
                                  ▼
+===========================================================================+
|                  boardgame-server (Rust / Tokio Multi-Thread)             |
|                                                                           |
|  ClientHandle (per-conn mpsc 无阻塞写队列) ──▶ LobbyManager                |
|                                                  │                        |
|                    ┌─────────────────────────────┼──────────────────┐     |
|                    ▼                             ▼                  ▼     |
|           Room #0 (Tokio Mutex)         Room #1 (Tokio Mutex)    Room #N  |
|             ├─ Box<dyn GameMatch>         ├─ Box<dyn GameMatch>           |
|             └─ 代数版本号 TimerTask       └─ 代数版本号 TimerTask         |
|                    │                                                      |
|                    ▼  (重计算游戏按需调用，不阻塞 Tokio IO 与其他房间)      |
|           ComputePool (独立 Rayon 线程池: spawn_cpu / spawn_cpu_timeout)   |
+===========================================================================+
```

## 2. 关键并发与扩展设计

1. **网络 IO 与重计算线程隔离（`crates/engine/src/compute.rs`）**：
   - 框架全局维护一个独立的 `ComputePool`（封装 `rayon::ThreadPool` + `tokio::sync::oneshot`），通过 `GameMatch::apply_action(..., compute: &ComputePool)` 注入给每个游戏引擎。
   - 轻计算游戏（如 `SplendorMatch`）直接同步完成，零开销；重计算游戏（如带 MCTS 搜索的 AI 棋类）只需调用 `compute.spawn_cpu(move || ...).await`，计算在 Rayon 线程池多核运行，Tokio 网络线程和其他房间不受任何影响。
2. **房间级细粒度锁（`crates/server/src/room.rs`）**：
   - 每个 `Room` 持有独立的 `tokio::sync::Mutex<RoomInner>`。即使 Room #0 正在 `await compute.spawn_cpu(...)`，也只锁住 Room #0 自己，大厅和其他房间完全并行响应。
3. **无阻塞客户端写通道（`crates/server/src/session.rs`）**：
   - 每个客户端拆分为独立读/写任务，广播只向各 `ClientHandle` 的 `mpsc::UnboundedSender<Envelope>` 入队，慢连接绝不拖慢房间锁释放。
4. **单文件分发**：
   - `crates/engine/src/splendor/cards.json` 通过 `include_str!` 编译期内嵌，所有依赖静态链接。`cargo build --release` 产出两个完全独立的单文件可执行程序：`boardgame-server` 与 `boardgame-client`。
