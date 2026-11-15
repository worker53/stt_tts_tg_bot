#!/usr/bin/env python3
"""Telegram voice chat: voice/text in → STT → LLM → TTS → voice out."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction
from aiogram.filters import BaseFilter, Command, CommandObject, CommandStart
from aiogram.types import BufferedInputFile, Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

from search import web_search


def _message_text(msg) -> str:
    """Prefer visible assistant content; never leak chain-of-thought."""
    return (getattr(msg, "content", None) or "").strip()


def _spoken_from_digest(digest: str) -> str:
    """Last-resort spoken line when the LLM returns empty content after search."""
    for line in (digest or "").splitlines():
        line = line.strip()
        if not line or line.startswith("Поиск не удался"):
            continue
        # "1. Title — body (url)" → drop index + trailing url
        line = re.sub(r"^\d+\.\s*", "", line)
        line = re.sub(r"\s*\(https?://[^)]+\)\s*$", "", line).strip()
        if line:
            return line[:400]
    return "Нашла что-то в сети, но не смогла коротко сформулировать — спроси ещё раз."

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vocal_minority")

HISTORY_LIMIT = 20
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8").strip()
VOICE_PROMPT = (ROOT / "voice_prompt.txt").read_text(encoding="utf-8").strip()

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ALLOWED_TELEGRAM_IDS = {
    int(x.strip())
    for x in os.environ.get("ALLOWED_TELEGRAM_ID", "").split(",")
    if x.strip()
}
ALLOWED_TELEGRAM_USERNAMES = {
    x.strip().lstrip("@").lower()
    for x in os.environ.get("ALLOWED_TELEGRAM_USERNAME", "").split(",")
    if x.strip()
}
STT_BASE_URL = os.environ.get("STT_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")
CHAT_BASE_URL = os.environ.get("CHAT_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
TTS_BASE_URL = os.environ.get("TTS_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/")
STT_MODEL = os.environ.get("STT_MODEL", "")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "")
TTS_MODEL = os.environ.get("TTS_MODEL", "")
TTS_VOICE = os.environ.get("TTS_VOICE", "").strip().lower()
TTS_LANGUAGE = os.environ.get("TTS_LANGUAGE", "").strip()
SEARCH_MAX_RESULTS = int(os.environ.get("SEARCH_MAX_RESULTS", "5") or "5")
# 60s: fewer STT round-trips than 30s, still small enough for local ASR
CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "60") or "60")
STT_CONCURRENCY = max(1, int(os.environ.get("STT_CONCURRENCY", "3") or "3"))
SEARCH_TOOL_ROUNDS = 2

# openai client requires a key string even when the local server ignores it
stt = AsyncOpenAI(api_key="local", base_url=STT_BASE_URL, timeout=300.0)
chat = AsyncOpenAI(api_key="local", base_url=CHAT_BASE_URL)
tts = AsyncOpenAI(api_key="local", base_url=TTS_BASE_URL)
histories: dict[int, deque[dict[str, str]]] = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))

SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current facts, news, prices, weather, or anything "
                "you need to look up (разберись / узнай). Use when the answer needs "
                "fresh information you do not already know."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query in the user's language",
                    }
                },
                "required": ["query"],
            },
        },
    }
]


def is_allowed_user(user) -> bool:
    # Empty allowlists = open to everyone
    if not ALLOWED_TELEGRAM_IDS and not ALLOWED_TELEGRAM_USERNAMES:
        return True
    if user is None:
        return False
    if getattr(user, "id", None) in ALLOWED_TELEGRAM_IDS:
        return True
    username = (getattr(user, "username", None) or "").lower()
    return bool(username and username in ALLOWED_TELEGRAM_USERNAMES)


class AllowlistFilter(BaseFilter):
    async def __call__(self, message: Message) -> bool:
        return is_allowed_user(message.from_user)


allow = AllowlistFilter()


async def keep_recording(bot: Bot, chat_id: int, stop: asyncio.Event) -> None:
    """Refresh Telegram's 'recording voice…' indicator while we work."""
    while not stop.is_set():
        try:
            await bot.send_chat_action(chat_id, ChatAction.RECORD_VOICE)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4.0)
        except asyncio.TimeoutError:
            continue


async def ffmpeg_convert(data: bytes, *out_args: str) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        "pipe:0",
        *out_args,
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(data)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode(errors='replace')[:400]}")
    return out


async def to_wav(src: Path) -> Path:
    """Qwen3-ASR requires RIFF WAV; Telegram voice notes are Ogg/Opus.

    Write to a real file (not a pipe) so ffmpeg can finalize RIFF sizes —
    pipe WAVs look truncated to this ASR server.
    """
    wav_path = src.with_suffix(".wav")
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(wav_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    if proc.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"ffmpeg wav convert failed: {err.decode(errors='replace')[:400]}")
    return wav_path


async def wav_duration(path: Path) -> float:
    proc = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "csv=p=0",
        str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {err.decode(errors='replace')[:400]}")
    try:
        return float(out.decode().strip())
    except ValueError as exc:
        raise RuntimeError(f"ffprobe bad duration: {out!r}") from exc


async def split_wav(wav_path: Path, chunk_dir: Path, seconds: int) -> list[Path]:
    """Split into ~seconds-long WAV chunks (last one may be shorter)."""
    pattern = chunk_dir / "chunk_%03d.wav"
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(wav_path),
        "-f",
        "segment",
        "-segment_time",
        str(seconds),
        "-reset_timestamps",
        "1",
        "-c",
        "copy",
        str(pattern),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    chunks = sorted(chunk_dir.glob("chunk_*.wav"))
    if proc.returncode != 0 or not chunks:
        raise RuntimeError(f"ffmpeg segment failed: {err.decode(errors='replace')[:400]}")
    return chunks


async def transcribe_wav(path: Path) -> str:
    # Pass an explicit filename so the multipart part is recognized as audio/wav
    with path.open("rb") as audio:
        result = await stt.audio.transcriptions.create(
            model=STT_MODEL,
            file=("audio.wav", audio, "audio/wav"),
        )
    return (result.text or "").strip()


async def transcribe(path: Path, progress: Message | None = None) -> str:
    """Transcribe audio; long clips are split and transcribed in parallel."""
    wav_path = path if path.suffix.lower() == ".wav" else await to_wav(path)
    duration = await wav_duration(wav_path)

    if duration <= CHUNK_SECONDS + 0.5:
        return await transcribe_wav(wav_path)

    chunk_dir = wav_path.parent / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    chunks = await split_wav(wav_path, chunk_dir, CHUNK_SECONDS)
    log.info(
        "chunking %.1fs audio into %d x %ds (concurrency=%d)",
        duration,
        len(chunks),
        CHUNK_SECONDS,
        STT_CONCURRENCY,
    )

    if progress is not None:
        try:
            await progress.edit_text(f"Транскрибирование 0/{len(chunks)} фрагментов…")
        except Exception:
            pass

    sem = asyncio.Semaphore(STT_CONCURRENCY)
    done = 0
    lock = asyncio.Lock()

    async def one(index: int, chunk: Path) -> tuple[int, str]:
        nonlocal done
        async with sem:
            text = await transcribe_wav(chunk)
        async with lock:
            done += 1
            if progress is not None:
                try:
                    await progress.edit_text(
                        f"Транскрибирование {done}/{len(chunks)} фрагментов…"
                    )
                except Exception:
                    pass
        return index, text

    parts = await asyncio.gather(*(one(i, c) for i, c in enumerate(chunks)))
    parts.sort(key=lambda x: x[0])
    return " ".join(t for _, t in parts if t).strip()


def _run_search(query: str) -> str:
    return web_search(query, max_results=SEARCH_MAX_RESULTS)


async def chat_reply(
    user_id: int,
    user_text: str,
    *,
    force_search: bool = False,
) -> str:
    """Chat with optional DuckDuckGo tool use.

    force_search=True (from /разберись or /search): always run web search first,
    then ask the model to answer from those results.
    Otherwise the model may call web_search via tool calling when it needs facts.
    """
    history = histories[user_id]

    if force_search:
        digest = await asyncio.to_thread(_run_search, user_text)
        log.info("forced search for user=%s q=%r hits=%d chars", user_id, user_text, len(digest))
        history.append({"role": "user", "content": user_text})
        history.append(
            {
                "role": "assistant",
                "content": f"(нашла в сети)\n{digest}",
            }
        )
        history.append(
            {
                "role": "user",
                "content": (
                    "Ответь коротко голосом по этим результатам поиска. "
                    "Не перечисляй ссылки — просто скажи суть."
                ),
            }
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
        result = await chat.chat.completions.create(model=CHAT_MODEL, messages=messages)
        reply = _message_text(result.choices[0].message)
        if not reply:
            # gpt-oss sometimes leaves content empty — nudge a spoken line
            nudge = await chat.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    *messages,
                    {
                        "role": "user",
                        "content": "Скажи один короткий устный ответ по поиску, без рассуждений.",
                    },
                ],
            )
            reply = _message_text(nudge.choices[0].message)
        if not reply:
            log.warning("force_search empty LLM content; speaking digest fallback")
            reply = _spoken_from_digest(digest)
        # drop scaffolding turns; keep user question + final answer
        history.pop()  # follow-up instruction
        history.pop()  # search digest assistant
        if reply:
            history.append({"role": "assistant", "content": reply})
        return reply

    history.append({"role": "user", "content": user_text})
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

    for _ in range(SEARCH_TOOL_ROUNDS + 1):
        result = await chat.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            tools=SEARCH_TOOLS,
            tool_choice="auto",
        )
        msg = result.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if tool_calls:
            assistant_msg: dict = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)
            for tc in tool_calls:
                name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                query = ""
                try:
                    query = str(json.loads(raw_args).get("query") or "").strip()
                except Exception:
                    query = raw_args.strip()
                if name != "web_search" or not query:
                    digest = "Инструмент недоступен или пустой запрос."
                else:
                    digest = await asyncio.to_thread(_run_search, query)
                    log.info("tool web_search q=%r chars=%d", query, len(digest))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": digest,
                    }
                )
            continue

        reply = _message_text(msg)
        if reply:
            history.append({"role": "assistant", "content": reply})
        return reply

    return ""


async def wav_to_ogg_opus(wav: bytes) -> bytes:
    """Telegram voice notes want Ogg/Opus; local Qwen TTS only returns wav/pcm."""
    return await ffmpeg_convert(wav, "-c:a", "libopus", "-b:a", "48k", "-f", "ogg")


async def synthesize(text: str) -> bytes:
    # CustomVoice needs `voice`; VoiceDesign needs `instructions` and rejects unknown voices.
    # Call HTTP directly so we can omit `voice` when unset.
    payload: dict = {
        "model": TTS_MODEL,
        "input": text,
        "response_format": "wav",
    }
    if TTS_VOICE:
        payload["voice"] = TTS_VOICE
    if TTS_LANGUAGE:
        payload["language"] = TTS_LANGUAGE
    if VOICE_PROMPT:
        payload["instructions"] = VOICE_PROMPT
    async with httpx.AsyncClient(base_url=TTS_BASE_URL, timeout=180.0) as client:
        resp = await client.post("/audio/speech", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"TTS {resp.status_code}: {resp.text[:400]}")
        wav = resp.content
    return await wav_to_ogg_opus(wav)


async def reply_with_voice(message: Message, text: str) -> None:
    audio = await synthesize(text)
    voice = BufferedInputFile(audio, filename="reply.ogg")
    await message.answer_voice(voice)


async def handle_turn(message: Message, user_text: str) -> None:
    if not user_text:
        await message.answer("I didn't catch that — try again?")
        return

    stop = asyncio.Event()
    ticker = asyncio.create_task(keep_recording(message.bot, message.chat.id, stop))
    try:
        reply = await chat_reply(message.from_user.id, user_text)
        if not reply:
            await message.answer("…")
            return
        await reply_with_voice(message, reply)
    finally:
        stop.set()
        await ticker


async def _ping_models(base_url: str, timeout: float = 4.0) -> bool:
    """True if OpenAI-compatible /models answers with HTTP < 500."""
    url = base_url.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url)
            return resp.status_code < 500
    except Exception:
        return False


async def _ping_ddg(timeout: float = 6.0) -> bool:
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get("https://html.duckduckgo.com/html/")
            return resp.status_code < 500
    except Exception:
        return False


async def build_status_report() -> str:
    checks = [
        ("STT (слух)", STT_BASE_URL),
        ("Chat (мозг)", CHAT_BASE_URL),
        ("TTS (голос)", TTS_BASE_URL),
        ("Search (поиск)", "https://html.duckduckgo.com/html/"),
    ]
    results = await asyncio.gather(
        _ping_models(STT_BASE_URL),
        _ping_models(CHAT_BASE_URL),
        _ping_models(TTS_BASE_URL),
        _ping_ddg(),
    )
    lines = ["🩺 Статус серверов:\n"]
    for (label, _url), ok in zip(checks, results):
        if ok:
            lines.append(f"✅ {label} — онлайн 💚✨😊")
        else:
            lines.append(f"❌ {label} — молчит 😵💢🙈")
    up = sum(1 for x in results if x)
    total = len(results)
    if up == total:
        lines.append("\n🎉 Всё живое — можно болтать!")
    elif up == 0:
        lines.append("\n☠️ Полный штиль… никого дома.")
    else:
        lines.append(f"\n⚖️ В строю: {up}/{total}.")
    return "\n".join(lines)


def build_dispatcher() -> Dispatcher:
    dp = Dispatcher()

    help_text = (
        "Пришли голосовое или текст — отвечу голосом.\n"
        "Поиск: /разберись …  /razberis …  /search …\n"
        "Статус: /status\n"
        "Сброс памяти: /reset"
    )

    @dp.message(CommandStart(ignore_case=True), allow)
    async def start(message: Message) -> None:
        await message.answer(help_text)

    @dp.message(Command("status", ignore_case=True), allow)
    async def status_cmd(message: Message) -> None:
        await message.answer("Проверяю сервера… 🔎")
        await message.answer(await build_status_report())

    @dp.message(Command("reset", ignore_case=True), allow)
    async def reset(message: Message) -> None:
        uid = message.from_user.id if message.from_user else None
        if uid is not None:
            histories.pop(uid, None)
        await message.answer("Контекст очищен — начинаем заново.")

    @dp.message(
        Command("search", "разберись", "razberis", ignore_case=True),
        allow,
    )
    async def search_cmd(message: Message, command: CommandObject) -> None:
        """Explicit search: /разберись, /razberis, or /search."""
        query = (command.args or "").strip()
        if not query:
            await message.answer(
                "Напиши запрос: /разберись …  /razberis …  или  /search …"
            )
            return
        stop = asyncio.Event()
        ticker = asyncio.create_task(keep_recording(message.bot, message.chat.id, stop))
        try:
            reply = await chat_reply(message.from_user.id, query, force_search=True)
            if not reply:
                await message.answer("…")
                return
            await reply_with_voice(message, reply)
        except Exception:
            log.exception("search command failed")
            await message.answer("Что-то сломалось при поиске — повтори?")
        finally:
            stop.set()
            await ticker

    @dp.message(F.voice | F.audio | F.video_note, allow)
    async def on_audio(message: Message) -> None:
        file_id = (
            message.voice.file_id
            if message.voice
            else message.audio.file_id
            if message.audio
            else message.video_note.file_id
        )
        tg_file = await message.bot.get_file(file_id)

        stop = asyncio.Event()
        ticker = asyncio.create_task(keep_recording(message.bot, message.chat.id, stop))
        progress: Message | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "in.ogg"
                await message.bot.download_file(tg_file.file_path, destination=path)
                wav_path = await to_wav(path)
                duration = await wav_duration(wav_path)
                if duration > CHUNK_SECONDS + 0.5:
                    progress = await message.answer(
                        f"Got {duration / 60:.1f} min — splitting into ~{CHUNK_SECONDS}s chunks…"
                    )
                user_text = await transcribe(wav_path, progress=progress)

            if progress is not None:
                try:
                    await progress.delete()
                except Exception:
                    pass

            if not user_text:
                await message.answer("Couldn't hear anything clear — send another?")
                return

            reply = await chat_reply(message.from_user.id, user_text)
            if not reply:
                await message.answer("…")
                return
            await reply_with_voice(message, reply)
        except Exception:
            log.exception("audio turn failed")
            if progress is not None:
                try:
                    await progress.edit_text(
                        "Something glitched on my side — say that again?"
                    )
                    return
                except Exception:
                    pass
            await message.answer("Something glitched on my side — say that again?")
        finally:
            stop.set()
            await ticker

    # Do not claim /commands here — unknown ones fall through to on_other.
    @dp.message(F.text, ~F.text.startswith("/"), allow)
    async def on_text(message: Message) -> None:
        text = (message.text or "").strip()
        if not text:
            return
        try:
            await handle_turn(message, text)
        except Exception:
            log.exception("text turn failed")
            await message.answer("Something glitched on my side — say that again?")

    @dp.message(allow)
    async def on_other(message: Message) -> None:
        await message.answer(help_text)

    @dp.message()
    async def deny(message: Message) -> None:
        await message.answer("Access denied.")

    return dp


async def main() -> None:
    bot = Bot(TELEGRAM_BOT_TOKEN)
    dp = build_dispatcher()
    if not ALLOWED_TELEGRAM_IDS and not ALLOWED_TELEGRAM_USERNAMES:
        log.info("allowlist empty — accepting all users")
    else:
        log.info(
            "allowlist ids=%s usernames=%s",
            ALLOWED_TELEGRAM_IDS or "-",
            ALLOWED_TELEGRAM_USERNAMES or "-",
        )
    log.info(
        "vocal_minority starting (stt=%s chat=%s tts=%s chunk=%ds concurrency=%d)",
        STT_BASE_URL,
        CHAT_BASE_URL,
        TTS_BASE_URL,
        CHUNK_SECONDS,
        STT_CONCURRENCY,
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
