# Changelog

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
