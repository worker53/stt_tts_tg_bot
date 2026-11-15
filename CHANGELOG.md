# Changelog

## 2026-11-15 — Long-audio STT chunking

- Inbound voice/audio longer than `CHUNK_SECONDS` is split with ffmpeg and transcribed in parallel (`STT_CONCURRENCY`)
- Progress message while chunking; STT client timeout raised for long jobs
- `CHUNK_SECONDS` / `STT_CONCURRENCY` in `.env` (defaults `60` / `3`)

## 2026-11-12 — `/status` health check

- `/status` pings STT, Chat, TTS (`/models`) and DuckDuckGo HTML
- `/start` lists `/status`

## 2026-11-12 — DuckDuckGo search

- `search.py` — DDG HTML scrape with Wikipedia fallback
- Tool calling (`web_search`) plus forced search via `/разберись` / `/razberis` / `/search`
- `SEARCH_MAX_RESULTS` in `.env`

## 2026-11-12 — Initial release

- Telegram voice/text → local STT → LLM → TTS → voice reply
- Allowlist, in-memory history, `/reset`
- ffmpeg bridges for Opus ↔ WAV
