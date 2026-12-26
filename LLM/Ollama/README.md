# Local Ollama Setup (Optional LLM Bots)

`boardgame-server` auto-discovers models from a local Ollama server (`http://127.0.0.1:11434`, zero API keys).

## 1. Install & Run (macOS)

```bash
brew install ollama

# Foreground (recommended for dev; Flash Attention + Q8 KV cache on Apple Silicon):
OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" ollama serve

# Or background daemon:
brew services start ollama   # stop with: brew services stop ollama
```

## 2. Pull Models

```bash
ollama pull qwen3:8b     # Balanced (~5 GB)
ollama pull qwen2.5:7b   # Fast (~4.7 GB)
ollama pull qwen3:14b    # Stronger reasoning (~9 GB, 16 GB RAM)
```

Useful management commands: `ollama list`, `ollama ps`, `ollama rm <model>` (also available inside the server admin console via `ollama <args>`).

## 3. Verify Endpoint

```bash
curl http://127.0.0.1:11434/api/tags
```

Optional env vars before `ollama serve`: `OLLAMA_HOST=0.0.0.0:11434` (LAN), `OLLAMA_KEEP_ALIVE=15m`.
