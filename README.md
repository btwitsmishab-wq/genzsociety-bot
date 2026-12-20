# Telegram Anonymous Random Chat Bot

An async Telegram bot that connects users with random strangers in real time, designed to handle **500+ concurrent live users** without needing a custom domain.

## Features
- **Instant Atomic Matchmaking:** Pairs online users with zero self-matches or race conditions (`InMemoryMatchmaker` by default; optional `RedisMatchmaker` for multi-worker scaling).
- **500-User Rate-Limit Protection:**
  - Global token-bucket throttle (`27 msg/sec`) keeps outgoing traffic safely below Telegram's ~30 msg/sec cap, with automatic `RetryAfter` handling.
  - Per-user anti-flood (`5 messages / 5s`) and `/search` cooldown (`2s`).
- **Full Anonymous Relay:** Relays text, stickers, photos, voice, video, and documents via `copy_to` without exposing usernames or profiles.
- **Moderation & Safety:** `/report` command with duplicate-report protection and automatic banning, plus optional link blocking (`ALLOW_LINKS_RELAY=false`).

## Quick Start (Local / Any VPS — No Domain Needed)

1. **Create your bot on Telegram:**
   - Message [@BotFather](https://t.me/BotFather) on Telegram, send `/newbot`, and copy your `BOT_TOKEN`.

2. **Configure environment:**
   ```powershell
   copy .env.example .env
   ```
   Edit `.env` and paste your `BOT_TOKEN`.

3. **Run the bot:**
   ```powershell
   .venv\Scripts\python.exe main.py
   ```

## Running Tests (Including 500-User Load Test)
```powershell
.venv\Scripts\pytest.exe -v
```

## Deploying 24/7 (No Domain Needed)
Because the bot uses **Long Polling**, you do **not** need a domain or SSL certificate:
- **VPS / Cloud VM / Railway / Fly.io / Render (Background Worker):** Deploy using the included `Dockerfile` and set `BOT_TOKEN` in environment variables.
- **Multi-instance scaling:** If you later scale beyond 1 worker, provision a Redis instance and set `REDIS_URL=redis://...` in `.env`.
