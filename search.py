"""DuckDuckGo web search via the public HTML endpoint (no API key)."""

from __future__ import annotations

import logging
import re
import time
from html import unescape
from urllib.parse import parse_qs, unquote, urlparse

import httpx

log = logging.getLogger("vocal_minority.search")

_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_RESULT_RE = re.compile(
    r'class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'.*?(?:class="result__snippet"[^>]*>(?P<body>.*?)</(?:a|td)|(?=class="result__a"|$</))',
    re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean(html: str) -> str:
    return unescape(_TAG_RE.sub("", html or "")).strip()


def _unwrap_ddg_href(href: str) -> str:
    if "uddg=" in href:
        qs = parse_qs(urlparse(href).query)
        if qs.get("uddg"):
            return unquote(qs["uddg"][0])
    return href


def _parse_results(html: str, max_results: int) -> list[str]:
    lines: list[str] = []
    for i, m in enumerate(_RESULT_RE.finditer(html), 1):
        if i > max_results:
            break
        title = _clean(m.group("title"))
        body = _clean(m.group("body") or "")
        href = _unwrap_ddg_href(m.group("href"))
        if not title:
            continue
        bit = f"{i}. {title}"
        if body:
            bit += f" — {body}"
        if href:
            bit += f" ({href})"
        lines.append(bit)
    return lines


def _wikipedia_fallback(query: str, max_results: int) -> list[str]:
    """Lightweight fallback when DDG challenges the request (HTTP 202)."""
    try:
        with httpx.Client(timeout=20.0, headers={"User-Agent": _UA}) as client:
            sug = client.get(
                "https://ru.wikipedia.org/w/api.php",
                params={
                    "action": "opensearch",
                    "search": query,
                    "limit": max_results,
                    "namespace": 0,
                    "format": "json",
                },
            )
            sug.raise_for_status()
            data = sug.json()
            titles = data[1] if len(data) > 1 else []
            urls = data[3] if len(data) > 3 else []
            lines: list[str] = []
            for i, title in enumerate(titles[:max_results], 1):
                summary = ""
                try:
                    s = client.get(
                        "https://ru.wikipedia.org/api/rest_v1/page/summary/"
                        + title.replace(" ", "_")
                    )
                    if s.status_code == 200:
                        summary = (s.json().get("extract") or "").strip()
                except Exception:
                    summary = ""
                href = urls[i - 1] if i - 1 < len(urls) else ""
                bit = f"{i}. {title}"
                if summary:
                    bit += f" — {summary[:240]}"
                if href:
                    bit += f" ({href})"
                lines.append(bit)
            return lines
    except Exception as exc:
        log.warning("wikipedia fallback failed: %s", exc)
        return []


def web_search(query: str, max_results: int = 5) -> str:
    """Return a short plain-text digest of top DuckDuckGo HTML results."""
    q = (query or "").strip()
    if not q:
        return "Пустой поисковый запрос."

    headers = {
        "User-Agent": _UA,
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://duckduckgo.com/",
    }

    last_err = ""
    try:
        with httpx.Client(timeout=25.0, follow_redirects=True, headers=headers) as client:
            for attempt in range(3):
                resp = client.post("https://html.duckduckgo.com/html/", data={"q": q})
                if resp.status_code == 202:
                    last_err = "DDG challenge (202)"
                    time.sleep(1.2 * (attempt + 1))
                    resp = client.get("https://html.duckduckgo.com/html/", params={"q": q})
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code}"
                    time.sleep(1.0)
                    continue
                if resp.status_code == 202 or "result__a" not in resp.text:
                    last_err = f"no results (status {resp.status_code})"
                    time.sleep(1.2 * (attempt + 1))
                    continue
                lines = _parse_results(resp.text, max_results)
                if lines:
                    return "\n".join(lines)
                last_err = "parse empty"
    except Exception as exc:
        log.warning("ddg html search failed: %s", exc)
        last_err = str(exc)

    wiki = _wikipedia_fallback(q, max_results)
    if wiki:
        log.info("using wikipedia fallback for q=%r", q)
        return "\n".join(wiki)

    return f"Поиск не удался ({last_err})."
