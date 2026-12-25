# 使用 MCP Server 让桌面 AI 客户端陪你打《璀璨宝石》

`client/mcp_server.py` 将 `NetworkClient` 包装成了标准 **MCP（stdio）Server**，提供 7 个工具：
- `connect_and_login(name, host, port)` — 连接游戏服务端并登录
- `list_lobby()` — 查看大厅玩家与房间
- `join_or_create_room(room_id, game, ready)` — 加入/创建房间并自动准备
- `wait_for_turn(timeout_sec)` — 阻塞等待轮到 AI 行动（或对局结束），返回纯文本棋盘、近期事件与合法指令提示
- `submit_move(command)` — 提交桌游指令（如 `take r u g`、`buy 1 2`、`reserve 2`、`redeem 1`、`discard r`、`noble 1`、`pass`）
- `send_chat(message, to)` — 房间聊天或私聊
- `leave_and_disconnect()` — 退房并断开连接

---

## 第一步：在桌面 AI 客户端中注册该 MCP Server

把下面的配置加入你正在使用的桌面 AI 客户端的 MCP 配置文件（**Claude Desktop** 的 `claude_desktop_config.json`、**Cursor** 的 `.cursor/mcp.json`、或 **Antigravity** 的 MCP 设置中）：

```json
{
  "mcpServers": {
    "splendor-boardgame": {
      "command": "<path/to/uv>",
      "args": [
        "run",
        "--directory",
        "<path/to/splendor-rust>/client-py",
        "boardgame-mcp"
      ]
    }
  }
}
```

> 或直接指向虚拟环境内的可执行文件（启动更快）：`"command": "<path/to/splendor-rust>/client-py/.venv/bin/boardgame-mcp", "args": []`。
> 保存配置后重启（或刷新）桌面 AI 客户端，确认工具列表里出现了 `splendor-boardgame` 的 7 个工具即可。

---

## 第二步：你如何启动服务端、自己进房、并让桌面 AI 加入陪你玩？

1. **终端 1 — 启动 Rust 服务端**：
   ```bash
   cd <path/to/splendor-rust>
   cargo run -p boardgame-server -- --host 127.0.0.1 --port 26104
   ```
2. **终端 2 — 你自己启动客户端进 0 号房并准备**（Rust CLI 或 Python TUI 任选）：
   ```bash
   cd <path/to/splendor-rust>/client-py
   uv run client.py --host 127.0.0.1 --port 26104 --name alice --tui
   # 进入 0 号房后点 Ready（或命令行版输入 cd 0 -> ready）
   ```
3. **在桌面 AI 客户端聊天框里，直接给 AI 发一句指令**：
   > “请调用 `splendor-boardgame` MCP 工具：以 `AI_Bot` 名字连接 `127.0.0.1:26104`，加入 `0` 号房并准备。开局后循环调用 `wait_for_turn` 和 `submit_move` 认真跟我下完一整局《璀璨宝石》（每步可以先思考策略，顺便偶尔用 `send_chat` 跟我互动），直到游戏结束再调用 `leave_and_disconnect`。”

4. **开始对战**：
   - AI 会自动调用 `connect_and_login` → `join_or_create_room(0, ready=True)`，游戏立刻自动开局！
   - 轮到你时，你在自己的终端 / Textual TUI 里正常操作；同时 AI 处于 `wait_for_turn(60)` 等待状态；
   - 你一落子，AI 的 `wait_for_turn` 立刻返回最新棋盘，AI 看完盘面后调用 `submit_move(...)` 落子，然后再次 `wait_for_turn` 等你下一手，直到分出胜负！
