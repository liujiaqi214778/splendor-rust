# Ollama 本地大模型部署指南（Apple Silicon macOS）

本目录用于记录本地 **Ollama** 的安装全过程、服务启停、模型拉取与本地 API 测试命令，供 `splendor-rust` 后续接入本地 LLM 桌游 Bot 使用（默认 OpenAI 兼容接口：`http://127.0.0.1:11434/v1`，**无需 API Key、零费用**）。

---

## 1. 安装全过程命令

在 Apple Silicon macOS（已安装 Homebrew）下通过以下命令安装与验证：

```bash
# 1. 检查本机统一内存大小（例如 16 GB 统一内存适合流畅运行 7B~14B 量化模型）
sysctl -n hw.memsize

# 2. 通过 Homebrew 安装 Ollama CLI 与服务端
brew install ollama

# 3. 验证安装成功
ollama --version
```

> 若未来需要升级或卸载：
> - 升级：`brew upgrade ollama`
> - 卸载：`brew uninstall ollama`（模型缓存默认存放在 `~/.ollama/models`）

---

## 2. 启动与停止 Ollama 服务

Ollama 有两种启动方式，按需二选一：

### 方式 A：前台临时启动（推荐开发调试，按 `Ctrl+C` 即停）
```bash
# 基础启动
ollama serve

# 推荐（Apple Silicon 省显存提速：开启 Flash Attention + Q8 KV Cache）
OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" ollama serve
```

### 方式 B：作为 macOS 后台常驻服务（开机自启）
```bash
# 启动后台服务
brew services start ollama

# 查看运行状态
brew services list | grep ollama

# 停止后台服务
brew services stop ollama
```

---

## 3. 拉取与运行模型（16 GB 统一内存推荐）

启动 `ollama serve` 后，另开一个终端拉取模型（默认使用 Q4 4-bit 量化，Metal GPU 自动加速）：

```bash
# 推荐 1：均衡快速，适合桌游指令生成（~5 GB）
ollama pull qwen3:8b

# 推荐 2：更轻量、响应极快（~4.7 GB）
ollama pull qwen2.5:7b

# 推荐 3：策略与算术更强，16 GB 内存上限甜点（~8-9 GB）
ollama pull qwen3:14b
```

常用模型管理命令：
```bash
# 交互式对话测试（输入 /bye 退出）
ollama run qwen3:8b

# 查看已下载的本地模型列表
ollama list

# 查看当前加载在内存/显存中的模型
ollama ps

# 删除不再需要的模型释放磁盘空间
ollama rm qwen2.5:7b
```

---

## 4. 本地 API 部署验证（供桌游 Bot 调用）

Ollama 启动后会自动监听 **`http://127.0.0.1:11434`**，同时提供原生 API 与 **OpenAI 兼容接口（`/v1/chat/completions`）**：

```bash
# 1. 检查服务健康与已安装模型
curl http://127.0.0.1:11434/api/tags

# 2. 测试 OpenAI 兼容对话接口（结构化 JSON 输出示例）
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:8b",
    "messages": [
      {"role": "system", "content": "You are a Splendor board game bot. Reply in JSON only."},
      {"role": "user", "content": "Pick 3 distinct colors from w, u, g, r, b."}
    ],
    "temperature": 0.2
  }'
```

### 可选部署环境变量（启动 `ollama serve` 前设置）
```bash
# 允许局域网其他机器访问（默认仅监听 127.0.0.1:11434）
OLLAMA_HOST=0.0.0.0:11434 ollama serve

# 调整空闲卸载显存的时间（默认 5m，设为 15m 避免下棋思考间隙频繁重载模型）
OLLAMA_KEEP_ALIVE=15m ollama serve
```
