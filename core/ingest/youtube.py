"""Clip-first YouTube audio downloader for SwaraScope.

Uses ``yt-dlp --download-sections "*start-end"`` and ``ffmpeg`` to download only
the requested time slice (never the full video) and transcode it to a 44.1 kHz
stereo PCM WAV file ready for stem separation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_timestamp_to_seconds(value: str | int | float) -> float:
    """Parse a timestamp (``HH:MM:SS``, ``MM:SS``, or seconds) into float seconds."""
    if isinstance(value, (int, float)):
        secs = float(value)
        if secs < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value!r}")
        return secs

    raw = str(value).strip()
    if not raw:
        raise ValueError("Timestamp string cannot be empty")

    parts = raw.split(":")
    if len(parts) == 1:
        secs = float(parts[0])
    elif len(parts) == 2:
        minutes, seconds = float(parts[0]), float(parts[1])
        secs = minutes * 60.0 + seconds
    elif len(parts) == 3:
        hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
        secs = hours * 3600.0 + minutes * 60.0 + seconds
    else:
        raise ValueError(f"Unsupported timestamp format: {value!r}")

    if secs < 0:
        raise ValueError(f"Timestamp must be non-negative, got {value!r}")
    return secs


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS`` (with fractional part when non-integer)."""
    if seconds < 0:
        raise ValueError(f"Seconds must be non-negative, got {seconds}")
    total_ms = round(seconds * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    whole_secs, ms = divmod(rem_ms, 1000)
    if ms:
        return f"{hours:02d}:{minutes:02d}:{whole_secs:02d}.{ms:03d}"
    return f"{hours:02d}:{minutes:02d}:{whole_secs:02d}"


def _resolve_yt_dlp_cmd() -> list[str]:
    """Locate yt-dlp inside the active virtual environment or PATH."""
    exe_dir = Path(sys.executable).resolve().parent
    for candidate in ("yt-dlp.exe", "yt-dlp"):
        local_bin = exe_dir / candidate
        if local_bin.is_file():
            return [str(local_bin)]
    which_bin = shutil.which("yt-dlp")
    if which_bin:
        return [which_bin]
    return [sys.executable, "-m", "yt_dlp"]


def _resolve_ffmpeg_bin() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on PATH; install ffmpeg to ingest clips.")
    return ffmpeg_bin


def download_youtube_clip(
    url: str,
    start: str | int | float,
    end: str | int | float,
    output_path: str | Path,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Download strictly the ``[start, end]`` clip from a YouTube URL as 44.1 kHz stereo WAV.

    Never downloads the full video; always enforces ``--download-sections "*start-end"``.
    """
    if not url or not url.strip():
        raise ValueError("YouTube URL must be a non-empty string.")

    start_s = parse_timestamp_to_seconds(start)
    end_s = parse_timestamp_to_seconds(end)
    if end_s <= start_s:
        raise ValueError(f"Clip end ({end}) must be strictly greater than start ({start}).")

    start_str = format_timestamp(start_s)
    end_str = format_timestamp(end_s)
    section_spec = f"*{start_str}-{end_str}"

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    yt_dlp_cmd = _resolve_yt_dlp_cmd()
    ffmpeg_bin = _resolve_ffmpeg_bin()
    ffmpeg_dir = str(Path(ffmpeg_bin).parent)

    with tempfile.TemporaryDirectory(prefix="swarascope_ingest_") as tmp_dir:
        tmp_template = str(Path(tmp_dir) / "clip.%(ext)s")
        dl_cmd = [
            *yt_dlp_cmd,
            "--no-playlist",
            "--no-progress",
            "--ffmpeg-location",
            ffmpeg_dir,
            "--download-sections",
            section_spec,
            "--force-keyframes-at-cuts",
            "-f",
            "bestaudio/best",
            "-o",
            tmp_template,
        ]
        # Honor system/proxy SSL_CERT_FILE when configured instead of forcing certifi-only
        ssl_cert_file = os.environ.get("SSL_CERT_FILE")
        if ssl_cert_file:
            ca_posix = Path(ssl_cert_file).as_posix()
            dl_cmd.extend(
                [
                    "--compat-options",
                    "no-certifi",
                    "--downloader-args",
                    f"ffmpeg_i:-ca_file {ca_posix}",
                ]
            )
        dl_cmd.append(url)
        dl_proc = subprocess.run(dl_cmd, capture_output=True, text=True)
        if dl_proc.returncode != 0:
            raise RuntimeError(
                f"yt-dlp failed (exit {dl_proc.returncode}) for section {section_spec}:\n"
                f"{dl_proc.stderr.strip() or dl_proc.stdout.strip()}"
            )

        downloaded_files = [p for p in Path(tmp_dir).iterdir() if p.is_file()]
        if not downloaded_files:
            raise RuntimeError(f"yt-dlp produced no audio file for {url} ({section_spec}).")
        raw_clip = downloaded_files[0]

        target_duration = end_s - start_s
        ff_cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_clip),
            "-t",
            f"{target_duration:.3f}",
            "-vn",
            "-ar",
            str(int(sample_rate)),
            "-ac",
            str(int(channels)),
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
        ff_proc = subprocess.run(ff_cmd, capture_output=True, text=True)
        if ff_proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg transcoding failed (exit {ff_proc.returncode}):\n"
                f"{ff_proc.stderr.strip()}"
            )

    return out_path
