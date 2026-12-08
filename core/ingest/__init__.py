"""SwaraScope audio ingestion package (clip-first YouTube downloader & local WAV loader)."""

from core.ingest.loader import AudioClip, load_wav, resample_audio, save_wav
from core.ingest.youtube import (
    download_youtube_clip,
    format_timestamp,
    parse_timestamp_to_seconds,
)

__all__ = [
    "AudioClip",
    "download_youtube_clip",
    "format_timestamp",
    "load_wav",
    "parse_timestamp_to_seconds",
    "resample_audio",
    "save_wav",
]
