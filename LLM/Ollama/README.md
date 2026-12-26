# Local Ollama Deployment Guide (Apple Silicon macOS)

This directory documents the full installation, service startup/shutdown, model pulling, and local API verification commands for **Ollama**, powering `splendor-rust`'s server-hosted local LLM board game bots (default endpoint: `http://127.0.0.1:11434`, **zero API keys, zero cost**).

---

## 1. Installation

On Apple Silicon macOS (with Homebrew installed):

```bash
# 1. Check unified memory size (16 GB unified memory runs 7B~14B quantized models smoothly)
sysctl -n hw.memsize

# 2. Install Ollama CLI & server via Homebrew
brew install ollama

# 3. Verify installation
ollama --version
```

> Maintenance commands:
> - Upgrade: `brew upgrade ollama`
> - Uninstall: `brew uninstall ollama` (cached models live in `~/.ollama/models`)

---

## 2. Starting & Stopping Ollama

Choose either option:

### Option A: Foreground (Recommended for Development — `Ctrl+C` to Stop)
```bash
# Basic startup
ollama serve

# Recommended for Apple Silicon (Flash Attention + Q8 KV Cache for faster inference & lower RAM)
OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" ollama serve
```

### Option B: macOS Background Daemon (Auto-Start on Login)
```bash
# Start background service
brew services start ollama

# Check status
brew services list | grep ollama

# Stop background service
brew services stop ollama
```

---

## 3. Pulling & Managing Models (16 GB Unified Memory Recommendations)

Once `ollama serve` is running, pull models in another terminal (defaults to 4-bit quantization with Metal GPU acceleration):

```bash
# Pick 1: Balanced & fast, great for board game JSON decisions (~5 GB)
ollama pull qwen3:8b

# Pick 2: Lighter & ultra-fast (~4.7 GB)
ollama pull qwen2.5:7b

# Pick 3: Stronger strategy & arithmetic, sweet spot for 16 GB RAM (~8-9 GB)
ollama pull qwen3:14b
```

Common model management commands:
```bash
# Interactive chat test (type /bye to exit)
ollama run qwen3:8b

# List downloaded local models
ollama list

# Show models currently loaded in memory
ollama ps

# Delete a model to reclaim disk space
ollama rm qwen2.5:7b
```

---

## 4. Local API Verification

Ollama listens on **`http://127.0.0.1:11434`** by default, exposing both its native API (`/api/tags`, `/api/chat`) and an **OpenAI-compatible endpoint (`/v1/chat/completions`)**:

```bash
# 1. Check health and installed models
curl http://127.0.0.1:11434/api/tags

# 2. Test chat completion endpoint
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

### Optional Environment Variables (Set Before `ollama serve`)
```bash
# Expose to other LAN machines (default binds 127.0.0.1:11434 only)
OLLAMA_HOST=0.0.0.0:11434 ollama serve

# Keep models loaded longer between turns (default 5m)
OLLAMA_KEEP_ALIVE=15m ollama serve
```
