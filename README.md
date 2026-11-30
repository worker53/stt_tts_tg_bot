# stt-tts-tg-bot

Telegram **STT → chat → TTS** bot: send a voice note or text, get a spoken reply back.

It runs a local STT → LLM → TTS loop over OpenAI-compatible HTTP APIs, with optional web search when the model needs fresh facts.

## What it does

- Accepts Telegram **voice**, **audio**, **video notes**, or plain **text**
- Transcribes speech (local STT), generates a reply (local chat model), speaks it back (local TTS)
- Long recordings are **split into chunks** and transcribed in parallel (so a 10‑minute voice note still works)
- Keeps short per-user conversation memory in process memory (`/reset` clears it)
- Optional **DuckDuckGo** web search (tool calling + `/разберись` / `/search`)
- Optional allowlist by Telegram user id / username
- `/status` pings STT, chat, TTS, and search

## Requirements

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/) and **ffprobe** on `PATH` (Ogg/Opus ↔ WAV, duration + chunking)
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- Local (or remote) OpenAI-compatible endpoints for:
  - **STT** — `POST /v1/audio/transcriptions` (WAV in)
  - **Chat** — `POST /v1/chat/completions` (tool calling optional but recommended)
  - **TTS** — `POST /v1/audio/speech` (WAV out)

Brought up against Qwen3-ASR, a local chat server, and Qwen3-TTS CustomVoice; any compatible stack should work by changing `.env`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env — at least TELEGRAM_BOT_TOKEN and the three *_BASE_URL / *_MODEL values
```

```bash
python bot.py
```

Helpers (kill / restart the process that lives in this directory):

```bash
bash kill.txt
bash restart.txt   # uses .venv and appends logs to /tmp/vocal_minority.log
```

## Configuration

See `.env.example`. Important knobs:

| Variable | Purpose |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Bot token |
| `ALLOWED_TELEGRAM_ID` / `ALLOWED_TELEGRAM_USERNAME` | Comma-separated allowlists. **Both empty = open to everyone** |
| `STT_BASE_URL` / `CHAT_BASE_URL` / `TTS_BASE_URL` | OpenAI-compatible base URLs |
| `STT_MODEL` / `CHAT_MODEL` / `TTS_MODEL` | Model ids your servers expect |
| `TTS_VOICE` / `TTS_LANGUAGE` | Voice id + language hint for TTS |
| `CHUNK_SECONDS` | Segment length for long inbound audio (default `60`) |
| `STT_CONCURRENCY` | Parallel chunk transcriptions (default `3`) |
| `SEARCH_MAX_RESULTS` | Hits fed back from DuckDuckGo |

Persona and voice style live in `system_prompt.txt` and `voice_prompt.txt`.

## Commands

| Command | Behavior |
|---|---|
| `/start` | Help |
| `/status` | Health check for STT / chat / TTS / search |
| `/reset` | Clear this user’s chat history |
| `/разберись …` / `/razberis …` / `/search …` | Force web search, then speak a short answer |

## Layout

```
stt-tts-tg-bot/
  bot.py              # Telegram bot + pipeline
  search.py           # DuckDuckGo HTML search (+ Wikipedia fallback)
  system_prompt.txt   # LLM persona
  voice_prompt.txt    # TTS style instructions
  .env.example
  requirements.txt
  kill.txt / restart.txt
```

## Notes

- History is **in-memory only** — lost on restart.
- Audio longer than `CHUNK_SECONDS` is segmented on disk and transcribed with bounded concurrency; progress updates appear in chat while that runs.
- Search scrapes DuckDuckGo’s HTML endpoint (no API key). If DDG challenges the client, a Wikipedia fallback is used.
- Keep a **single** bot process per token; Telegram rejects concurrent `getUpdates` polling.

## License

MIT — see [LICENSE](LICENSE).
