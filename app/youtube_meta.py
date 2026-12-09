"""No-API-key YouTube title & channel metadata resolver and cache backfill (SwaraScope v0.5.3).

Uses a resilient 2-tier strategy that never requires a YouTube Data API key and never
fails audio ingestion on timeout or network error:
1. Primary (``yt-dlp``): extracts ``title`` and ``uploader``/``channel`` via ``yt-dlp --dump-single-json``.
2. Fallback (YouTube oEmbed): stdlib ``urllib.request`` GET to ``https://www.youtube.com/oembed``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_YT_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:v=|youtu\.be/|/embed/|/shorts/|/live/)([A-Za-z0-9_-]{11})"),
    re.compile(r"^([A-Za-z0-9_-]{11})$"),
)
_PLACEHOLDER_TITLE_RE = re.compile(r"^YouTube \([A-Za-z0-9_-]{6,16}\)$")


def extract_youtube_video_id(url_or_id: str | None) -> str | None:
    """Extract an 11-character YouTube video ID from a URL or bare ID string."""
    if not url_or_id:
        return None
    raw = str(url_or_id).strip()
    if not raw:
        return None
    for pat in _YT_ID_PATTERNS:
        m = pat.search(raw)
        if m:
            return m.group(1)
    # Fallback for non-standard test/fixture IDs after v=
    for marker in ("v=", "youtu.be/", "/embed/", "/shorts/"):
        if marker in raw:
            tail = raw.split(marker, 1)[1]
            vid = tail.split("&", 1)[0].split("?", 1)[0].split("/", 1)[0]
            if vid:
                return vid
    return None


def is_placeholder_youtube_title(title: str | None) -> bool:
    """Return True if ``title`` is empty or a placeholder ``YouTube (<id>)`` string."""
    if not title or not str(title).strip():
        return True
    return bool(_PLACEHOLDER_TITLE_RE.match(str(title).strip()))


def truncate_dropdown_title(title: str, max_len: int = 62) -> str:
    """Gracefully truncate overly long clip titles for compact dropdown display."""
    cleaned = " ".join(str(title).split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 1)].rstrip() + "…"


def fetch_youtube_title_ytdlp(
    url: str,
    *,
    timeout_s: float = 8.0,
) -> tuple[str | None, str | None]:
    """Query ``yt-dlp --dump-single-json --no-download`` for ``(title, channel)``. Never raises."""
    if not url or not str(url).strip():
        return None, None
    try:
        from core.ingest.youtube import _resolve_yt_dlp_cmd

        cmd = [
            *_resolve_yt_dlp_cmd(),
            "--no-playlist",
            "--skip-download",
            "--no-warnings",
            "--dump-single-json",
        ]
        if os.environ.get("SSL_CERT_FILE"):
            cmd.extend(["--compat-options", "no-certifi"])
        cmd.append(str(url).strip())
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_s)),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None
        info = json.loads(proc.stdout.splitlines()[0])
        if not isinstance(info, dict):
            return None, None
        title = info.get("title")
        channel = info.get("channel") or info.get("uploader")
        clean_title = " ".join(str(title).split()) if title else None
        clean_channel = " ".join(str(channel).split()) if channel else None
        return (clean_title or None), (clean_channel or None)
    except Exception:
        return None, None


def fetch_youtube_title_oembed(
    video_id: str,
    *,
    timeout_s: float = 4.0,
) -> tuple[str | None, str | None]:
    """Query YouTube's public oEmbed endpoint (no API key) for ``(title, author_name)``. Never raises."""
    vid = extract_youtube_video_id(video_id)
    if not vid:
        return None, None
    watch_url = f"https://www.youtube.com/watch?v={vid}"
    oembed_url = (
        "https://www.youtube.com/oembed?"
        + urllib.parse.urlencode({"url": watch_url, "format": "json"})
    )
    req = urllib.request.Request(
        oembed_url,
        headers={"User-Agent": "SwaraScope/0.5.3 (+https://github.com/swara-scope)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout_s))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return None, None
        title = payload.get("title")
        author = payload.get("author_name")
        clean_title = " ".join(str(title).split()) if title else None
        clean_author = " ".join(str(author).split()) if author else None
        return (clean_title or None), (clean_author or None)
    except Exception:
        return None, None


def resolve_youtube_metadata(
    url_or_id: str | None,
    *,
    prefer_ytdlp: bool = True,
    timeout_s: float = 4.0,
) -> dict[str, str | None]:
    """Resolve ``video_id``, ``youtube_title``, and ``channel`` with graceful 2-tier fallback."""
    vid = extract_youtube_video_id(url_or_id)
    if not vid:
        return {
            "video_id": None,
            "youtube_title": None,
            "channel": None,
            "title_source": None,
        }

    watch_url = (
        str(url_or_id).strip()
        if (url_or_id and ("http://" in str(url_or_id) or "https://" in str(url_or_id)))
        else f"https://www.youtube.com/watch?v={vid}"
    )

    tiers = (
        (("yt-dlp", lambda: fetch_youtube_title_ytdlp(watch_url, timeout_s=max(timeout_s, 6.0))),
         ("oembed", lambda: fetch_youtube_title_oembed(vid, timeout_s=timeout_s)))
        if prefer_ytdlp
        else (("oembed", lambda: fetch_youtube_title_oembed(vid, timeout_s=timeout_s)),
              ("yt-dlp", lambda: fetch_youtube_title_ytdlp(watch_url, timeout_s=max(timeout_s, 6.0))))
    )

    for source_name, fn in tiers:
        title, channel = fn()
        if title and not is_placeholder_youtube_title(title):
            return {
                "video_id": vid,
                "youtube_title": title,
                "channel": channel,
                "title_source": source_name,
            }

    return {
        "video_id": vid,
        "youtube_title": None,
        "channel": None,
        "title_source": None,
    }


def backfill_cached_clip_titles(
    cache_dir: Path,
    *,
    force: bool = False,
    prefer_ytdlp: bool = False,
    timeout_s: float = 4.0,
) -> list[dict[str, Any]]:
    """Backfill ``metadata.json`` with resolved YouTube titles without touching audio/Parquet files."""
    if not cache_dir.is_dir():
        return []

    results: list[dict[str, Any]] = []
    # Deduplicate network lookups when multiple slices share the same YouTube video_id
    resolved_cache: dict[str, dict[str, str | None]] = {}

    for run_dir in sorted(cache_dir.iterdir(), key=lambda p: p.name):
        if not run_dir.is_dir():
            continue
        meta_path = run_dir / "metadata.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        source = meta.get("source")
        if not isinstance(source, dict):
            continue

        url = source.get("url")
        vid = source.get("video_id") or extract_youtube_video_id(url)
        if not vid:
            continue

        existing_title = source.get("youtube_title")
        before_title = existing_title if not is_placeholder_youtube_title(existing_title) else f"YouTube ({vid})"

        if not force and not is_placeholder_youtube_title(existing_title):
            results.append(
                {
                    "clip_id": run_dir.name,
                    "video_id": vid,
                    "before_title": before_title,
                    "after_title": existing_title,
                    "channel": source.get("channel"),
                    "updated": False,
                    "title_source": "cached",
                }
            )
            continue

        if vid not in resolved_cache:
            resolved_cache[vid] = resolve_youtube_metadata(
                url or vid,
                prefer_ytdlp=prefer_ytdlp,
                timeout_s=timeout_s,
            )
        fetched = resolved_cache[vid]

        new_title = fetched.get("youtube_title")
        new_channel = fetched.get("channel")
        updated = False
        if new_title:
            source["video_id"] = vid
            source["youtube_title"] = new_title
            if new_channel:
                source["channel"] = new_channel
            meta["source"] = source
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            updated = True
        elif not source.get("video_id"):
            source["video_id"] = vid
            meta["source"] = source
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        results.append(
            {
                "clip_id": run_dir.name,
                "video_id": vid,
                "before_title": before_title,
                "after_title": new_title or before_title,
                "channel": new_channel or source.get("channel"),
                "updated": updated,
                "title_source": fetched.get("title_source"),
            }
        )

    return results
