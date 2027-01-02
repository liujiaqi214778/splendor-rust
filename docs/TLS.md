# TLS Encryption Guide (`tokio-rustls`)

`boardgame-server` and `boardgame-client` (CLI, `iced` GUI, and `rmcp` MCP) support optional **TLS 1.2 / 1.3** encryption over TCP via `tokio-rustls` + `ring`.

- **Local dev (`127.0.0.1`)**: Omit `--tls-cert` / `--tls-key` to run plaintext TCP with zero setup.
- **LAN / Internet deployment**: Supply a certificate chain (`cert.pem`) and private key (`key.pem`).

---

## 1. What Are `cert.pem` and `key.pem`?

`.pem` is a standard Base64 text encoding wrapper (`-----BEGIN ...-----`):

- **`cert.pem` (Certificate / Public Key)**: Sent to every connecting client during the TLS handshake to prove server identity and carry the server's public key.
- **`key.pem` (Private Key)**: Stays strictly on the server host (**never commit to Git or share**). Used during the handshake to prove ownership of the certificate and negotiate the session cipher.

---

## 2. Option A: Self-Signed Certificate (Local / LAN Testing)

Generate an ECDSA P-256 certificate valid for 365 days using `openssl`. Include every hostname/IP clients will connect to in `subjectAltName` (SAN) — `rustls` strictly verifies SAN entries against `--host`:

```bash
# Localhost only
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 \
  -keyout key.pem -out cert.pem -days 365 -nodes \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"

# LAN example (replace 192.168.1.10 with your server's LAN IP)
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 \
  -keyout key.pem -out cert.pem -days 365 -nodes \
  -subj "/CN=boardgame-lan" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:192.168.1.10"
```

### Start Server & Connect Clients (Self-Signed)

```bash
# Server
cargo run --release -p boardgame-server -- --host 0.0.0.0 --port 26104 \
  --tls-cert cert.pem --tls-key key.pem --reconnect-grace 60

# Rust CLI (trust self-signed CA; --tls-ca implies --tls)
cargo run -p boardgame-client -- --host 127.0.0.1 --port 26104 --name alice --tls-ca cert.pem

# Native iced GUI
cargo run -p boardgame-client --features gui -- --host 127.0.0.1 --port 26104 --name alice --gui --tls-ca cert.pem
```

For MCP (`mcp_config.json`), pass `--tls-ca` in `args` (or `tls_ca` per call in `connect_and_login`):

```json
{
  "mcpServers": {
    "splendor-boardgame": {
      "command": "/path/to/splendor-rust/target/release/boardgame-client",
      "args": ["--mcp", "--host", "127.0.0.1", "--port", "26104", "--tls-ca", "/path/to/cert.pem"]
    }
  }
}
```

---

## 3. Option B: Public CA Certificate (Production with a Domain)

Obtain a free certificate with [Let's Encrypt (`certbot`)](https://certbot.eff.org/):

```bash
sudo certbot certonly --standalone -d game.example.com
```

Start the server pointing at the issued chain and private key:

```bash
boardgame-server --host 0.0.0.0 --port 26104 \
  --tls-cert /etc/letsencrypt/live/game.example.com/fullchain.pem \
  --tls-key  /etc/letsencrypt/live/game.example.com/privkey.pem
```

Clients connect with `--tls` only (verified automatically against bundled `webpki-roots`; no `--tls-ca` needed):

```bash
boardgame-client --host game.example.com --port 26104 --name alice --tls
```

---

## 4. Security Checklist

- Keep private keys (`*.pem`, `*.key`) out of Git (ignored via `.gitignore`) and restrict permissions (`chmod 600 key.pem`).
- Both `--tls-cert` and `--tls-key` must be provided together; plaintext clients connecting to a TLS server are rejected during the handshake (`--login-timeout`).
- Pair TLS with the built-in 256-bit `session_token` reconnect flow (`--reconnect-grace`) so tokens are never transmitted in cleartext on untrusted networks.
