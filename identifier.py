#!/usr/bin/env python3
"""
tv_episode_id.py

Walk a directory tree of TV show video files, extract/transcribe dialogue,
then ask an OpenAI model to identify season/episode from the transcript.

Process:
1. Scan for video files.
2. Check local JSON cache for previous results.
3. Attempt to extract existing text subtitles (SRT/ASS/etc.).
4. If no subtitles, extract audio and transcribe with `faster-whisper`.
5. Send the transcript (first N characters) to OpenAI to guess the show/season/episode.
6. Write results to CSV and update JSON cache.

Outputs:
- Prints a table to stdout
- Writes a CSV (default: episode_map.csv)
- Writes a JSON cache (default: .episode_id_cache.json) so you can resume

Dependencies:
- ffmpeg + ffprobe in PATH
- pip: openai, pydantic, faster-whisper
"""

from __future__ import annotations

# =========================
# CONFIG: SET THESE FIRST
# =========================
OPENAI_API_KEY = "PASTE_YOUR_OPENAI_API_KEY_HERE"
OPENAI_MODEL = "gpt-5.2"
# =========================

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from faster_whisper import WhisperModel
from openai import OpenAI
from pydantic import BaseModel, Field


VIDEO_EXTS_DEFAULT = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".ts", ".mpeg", ".mpg", ".wmv"}

logger = logging.getLogger("tv_episode_id")


class EpisodeGuess(BaseModel):
    season: Optional[int] = Field(default=None, ge=0)
    episode: Optional[int] = Field(default=None, ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    title: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class Row:
    filename: str
    season: Optional[int]
    episode: Optional[int]
    confidence: Optional[float]
    title: Optional[str]
    method: str
    error: Optional[str] = None


def setup_logging(level: str, log_file: Optional[str]) -> None:
    """
    Configure the logging subsystem.

    Args:
        level: Logging level (e.g., 'INFO', 'DEBUG').
        log_file: Optional path to write logs to a file.
    """
    lvl = getattr(logging, level.upper(), None)
    if not isinstance(lvl, int):
        raise ValueError(f"Invalid log level: {level}")

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=lvl,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=handlers,
    )
    logging.getLogger("openai").setLevel(max(lvl, logging.WARNING))
    logging.getLogger("httpx").setLevel(max(lvl, logging.WARNING))


def get_openai_client() -> OpenAI:
    """
    Initialize and return the OpenAI client.

    Returns:
        OpenAI: Authenticated OpenAI client.

    Raises:
        RuntimeError: If the API key is missing or invalid.
    """
    key = (OPENAI_API_KEY or "").strip()
    if not key or key == "PASTE_YOUR_OPENAI_API_KEY_HERE":
        env_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if env_key:
            logger.warning("OPENAI_API_KEY constant not set; using OPENAI_API_KEY from environment.")
            key = env_key

    if not key or key == "PASTE_YOUR_OPENAI_API_KEY_HERE":
        raise RuntimeError(
            "OpenAI API key not set. Edit OPENAI_API_KEY at the top of this file "
            "or set OPENAI_API_KEY environment variable."
        )

    return OpenAI(api_key=key)


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    """
    Run a subprocess command and return exit code, stdout, and stderr.

    Args:
        cmd: List of command arguments.

    Returns:
        tuple[int, str, str]: (return_code, stdout_text, stderr_text)
    """
    logger.debug("Running command: %s", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        logger.debug("Command failed rc=%s stderr=%s", p.returncode, p.stderr.strip())
    return p.returncode, p.stdout, p.stderr


def ffprobe_streams(video_path: Path) -> dict:
    """
    Use ffprobe to get stream information from a video file in JSON format.
    
    Args:
        video_path: Path to the video file.

    Returns:
        dict: Parsed JSON output from ffprobe containing stream details.
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_type,codec_name:stream_tags=language,title",
        "-of", "json",
        str(video_path),
    ]
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        raise RuntimeError(f"ffprobe failed: {err.strip()}")
    return json.loads(out)


def is_text_subtitle_codec(codec_name: str) -> bool:
    """
    Check if a codec name corresponds to a known text-based subtitle format.

    Args:
        codec_name: Name of the codec (e.g., 'subrip', 'ass').

    Returns:
        bool: True if it's a text subtitle format, False otherwise.
    """
    return codec_name.lower() in {"subrip", "ass", "ssa", "webvtt", "mov_text"}


def extract_text_subtitles_to_text(video_path: Path) -> Optional[str]:
    """
    Attempt to extract the first text subtitle track from a video file.

    Args:
        video_path: Path to the video file.

    Returns:
        Optional[str]: Extracted subtitle text, or None if extraction failed or no text track found.
    """
    t0 = time.time()
    info = ffprobe_streams(video_path)
    streams = info.get("streams", [])

    sub_stream_index = None
    sub_codec = None
    for s in streams:
        if s.get("codec_type") == "subtitle":
            codec = s.get("codec_name") or ""
            if is_text_subtitle_codec(codec):
                sub_stream_index = s.get("index")
                sub_codec = codec
                break

    if sub_stream_index is None:
        logger.debug("No text subtitle stream found for %s", video_path.name)
        return None

    logger.info("Extracting text subtitles (%s) from: %s", sub_codec, video_path.name)

    with tempfile.TemporaryDirectory() as td:
        srt_path = Path(td) / "subtitles.srt"
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-map", f"0:{sub_stream_index}",  # Extract specific stream
            str(srt_path),
        ]
        rc, _, err = run_cmd(cmd)
        if rc != 0 or not srt_path.exists():
            logger.warning("Subtitle extraction failed; will fall back to transcription. (%s) err=%s",
                           video_path.name, err.strip())
            return None

        srt = srt_path.read_text(errors="ignore")

    lines = []
    for line in srt.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"\d+", line):
            continue
        if "-->" in line:
            continue
        lines.append(line)

    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    logger.info("Subtitle text extracted (%d chars) in %.2fs", len(text), time.time() - t0)
    return text if len(text) >= 50 else None


def file_fingerprint(path: Path) -> str:
    """
    Create a stable fingerprint for a file based on path, size, and mtime.
    Used for caching results.

    Args:
        path: Path to the file.

    Returns:
        str: SHA256 hex digest of the file metadata.
    """
    st = path.stat()
    payload = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ffmpeg_extract_audio_clip(video_path: Path, wav_path: Path, clip_seconds: int, audio_track: int = 0) -> None:
    """
    Extract a specific audio track from a video file to a WAV file.

    Args:
        video_path: Source video file.
        wav_path: Destination WAV file.
        clip_seconds: Duration to extract in seconds.
        audio_track: Index of the audio track to extract (default: 0).
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-map", f"0:a:{audio_track}",
        "-vn",           # No video
        "-ac", "1",      # Downmix to mono
        "-ar", "16000",  # Resample to 16kHz for Whisper
    ]
    if clip_seconds > 0:
        cmd.extend(["-t", str(clip_seconds)])
    
    cmd.append(str(wav_path))
    rc, _, err = run_cmd(cmd)
    if rc != 0 or not wav_path.exists():
        raise RuntimeError(f"ffmpeg audio extract failed: {err.strip()}")


def transcribe_with_faster_whisper(
    model: WhisperModel,
    video_path: Path,
    clip_seconds: int,
    audio_track: int = 0,
) -> str:
    """
    Transcribe the audio of a video file using faster-whisper.

    Args:
        model: Loaded WhisperModel instance.
        video_path: Path to the video file.
        clip_seconds: Amount of audio to process (in seconds).
        audio_track: Audio track index to use.

    Returns:
        str: The transcribed text joined into a single string.
    """
    t0 = time.time()
    logger.info("Transcribing audio (first %ss) with Whisper from: %s", clip_seconds, video_path.name)

    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "clip.wav"
        logger.debug("Extracting audio clip to WAV: %s", wav_path)
        ffmpeg_extract_audio_clip(video_path, wav_path, clip_seconds=clip_seconds, audio_track=audio_track)

        segments, _info = model.transcribe(
            str(wav_path),
            beam_size=5,
            vad_filter=True,
        )

        parts = []
        seg_count = 0
        for seg in segments:
            seg_count += 1
            t = (seg.text or "").strip()
            if t:
                parts.append(t)

    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    logger.info("Transcription complete (%d segments, %d chars) in %.2fs",
                seg_count, len(text), time.time() - t0)
    return text


def guess_show_from_path(video_path: Path, root: Path) -> Optional[str]:
    """
    Heuristically guess the show name from the directory structure.
    Assumes structure like: root / Show Name / Season X / Episode.mkv

    Args:
        video_path: Path to the video file.
        root: Root directory of the scan.

    Returns:
        Optional[str]: The name of the immediate subdirectory in root, or None.
    """
    try:
        rel = video_path.resolve().relative_to(root.resolve())
    except Exception:
        return None
    parts = rel.parts
    return parts[0] if len(parts) >= 2 else None


def make_excerpt(text: str, max_chars: int = 12000) -> str:
    """
    Truncate text to a maximum length, keeping the beginning and end.

    Args:
        text: Input text (transcript).
        max_chars: Maximum characters to allow.

    Returns:
        str: Truncated text with a '... [TRUNCATED] ...' marker if needed.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-(max_chars // 2) :]
    return head + " ... [TRUNCATED] ... " + tail


def read_text_file(path: Path, max_chars: int = 50000) -> str:
    """
    Read a text file safely and cap size so prompts don't explode.

    Args:
        path: Path to the text file.
        max_chars: Maximum characters to read.

    Returns:
        str: File content (possibly truncated).
    """
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        txt = path.read_text(errors="ignore")
    txt = txt.strip()
    if len(txt) > max_chars:
        txt = txt[:max_chars] + "\n...[TRUNCATED]..."
    return txt


def build_additional_context(
    global_contexts: list[str],
    global_context_files: list[Path],
    per_file_context_enabled: bool,
    video_path: Path,
) -> str:
    """
    Combine global context strings, context files, and per-file sidecars.

    Args:
        global_contexts: strict context strings passed via CLI.
        global_context_files: List of context text files.
        per_file_context_enabled: Whether to look for <video>.context.txt.
        video_path: Path to the current video file (for sidecar lookup).

    Returns:
        str: Combined context string.
    """
    """
    Combine:
      - repeated --context strings
      - repeated --context-file contents
      - optional per-file sidecar: "<video>.context.txt"
    """
    parts: list[str] = []

    for c in global_contexts:
        c = (c or "").strip()
        if c:
            parts.append(c)

    for f in global_context_files:
        if f.exists() and f.is_file():
            parts.append(read_text_file(f))
        else:
            logger.warning("Context file missing/unreadable: %s", f)

    if per_file_context_enabled:
        sidecar = Path(str(video_path) + ".context.txt")
        if sidecar.exists() and sidecar.is_file():
            logger.info("Using per-file context sidecar: %s", sidecar.name)
            parts.append(read_text_file(sidecar))

    combined = "\n\n".join(p for p in parts if p.strip())
    return combined.strip()


def identify_episode_with_openai(
    client: OpenAI,
    transcript: str,
    filename_hint: str,
    show_hint: Optional[str],
    additional_context: str,
    log_transcript: bool,
) -> EpisodeGuess:
    """
    Send the transcript and context to OpenAI to identify the TV episode.

    Args:
        client: OpenAI client instance.
        transcript: The extracted dialogue text.
        filename_hint: The filename (useful for context).
        show_hint: Optional show name hint.
        additional_context: Any extra context strings.
        log_transcript: Whether to log the transcript excerpt (debug).

    Returns:
        EpisodeGuess: Structured object containing season, episode, etc.
    """
    t0 = time.time()
    excerpt = make_excerpt(transcript)

    logger.info("Calling OpenAI (%s) for episode ID: %s show_hint=%s",
                OPENAI_MODEL, filename_hint, show_hint or "unknown")
    logger.debug("Transcript length=%d excerpt length=%d", len(transcript), len(excerpt))
    logger.debug("Additional context length=%d", len(additional_context) if additional_context else 0)

    if log_transcript:
        logger.debug("Transcript excerpt (may contain spoilers): %s", excerpt)

    system = (
        "You identify TV episodes from dialogue transcripts.\n"
        "If you are not confident, set season/episode to null and lower confidence.\n"
        "Do not guess wildly.\n"
        "Use any additional context provided, but treat it as possibly incomplete or partially wrong."
    )

    context_block = ""
    if additional_context:
        context_block = (
            "\n\nAdditional context from the user about these files:\n"
            f"{additional_context}\n"
        )

    user = (
        f"Filename hint: {filename_hint}\n"
        f"Show hint (may be wrong): {show_hint or 'unknown'}\n"
        f"{context_block}\n"
        "Transcript excerpt:\n"
        f"{excerpt}\n\n"
        "Return the most likely season and episode number for this transcript."
    )

    try:
        resp = client.responses.parse(
            model=OPENAI_MODEL,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            text_format=EpisodeGuess,
        )
        parsed: EpisodeGuess = resp.output_parsed
        logger.info("OpenAI result: S%sE%s conf=%.2f title=%s (%.2fs)",
                    parsed.season if parsed.season is not None else "?",
                    parsed.episode if parsed.episode is not None else "?",
                    parsed.confidence,
                    parsed.title or "",
                    time.time() - t0)
        return parsed
    except Exception as e:
        logger.warning("OpenAI parse() failed (%s). Falling back. Error: %s", filename_hint, str(e))

    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system + "\nOutput ONLY valid JSON."},
            {"role": "user", "content": user + "\n\nJSON keys: season, episode, confidence, title, notes"},
        ],
    )
    raw = (resp.output_text or "").strip()
    logger.debug("OpenAI raw fallback output (trunc): %s", raw[:800] + ("…" if len(raw) > 800 else ""))

    try:
        data = json.loads(raw)
        parsed = EpisodeGuess(**data)
        logger.info("OpenAI fallback result: S%sE%s conf=%.2f title=%s (%.2fs)",
                    parsed.season if parsed.season is not None else "?",
                    parsed.episode if parsed.episode is not None else "?",
                    parsed.confidence,
                    parsed.title or "",
                    time.time() - t0)
        return parsed
    except Exception:
        m = re.search(r"(?:season|s)\D*(\d+).*(?:episode|e)\D*(\d+)", raw, re.IGNORECASE)
        if m:
            parsed = EpisodeGuess(season=int(m.group(1)), episode=int(m.group(2)), confidence=0.25, notes="regex fallback")
            logger.info("Regex fallback identified: S%dE%d", parsed.season, parsed.episode)
            return parsed
        logger.error("Unable to parse OpenAI output for %s", filename_hint)
        return EpisodeGuess(season=None, episode=None, confidence=0.0, notes="unparseable model output")


def iter_videos(root: Path, exts: set[str]) -> Iterable[Path]:
    """
    Recursively find video files in a directory.

    Args:
        root: Root directory to search.
        exts: Set of allowed file extensions (must be lowercase).

    Yields:
        Path: Path objects for each found video file.
    """
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in exts:
                yield p


def print_table(rows: list[Row]) -> None:
    """
    Print a formatted ASCII table of the results.

    Args:
        rows: List of Row data objects to display.
    """
    headers = ["Filename", "Season", "Episode", "Conf", "Title", "Method", "Error"]
    data = []
    for r in rows:
        data.append([
            r.filename,
            "" if r.season is None else str(r.season),
            "" if r.episode is None else str(r.episode),
            "" if r.confidence is None else f"{r.confidence:.2f}",
            r.title or "",
            r.method,
            r.error or "",
        ])

    widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            widths[i] = min(max(widths[i], len(cell)), 80)

    def fmt_row(row: list[str]) -> str:
        clipped = []
        for i, cell in enumerate(row):
            c = cell
            if len(c) > widths[i]:
                c = c[: widths[i] - 1] + "…"
            clipped.append(c.ljust(widths[i]))
        return " | ".join(clipped)

    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for row in data:
        print(fmt_row(row))


def main() -> int:
    """
    Main entry point for the CLI.

    Returns:
        int: Exit code (0 for success, non-zero for error).
    """
    ap = argparse.ArgumentParser(description="Transcribe TV show videos, then identify season/episode using OpenAI.")
    ap.add_argument("root", type=str, help="Root directory to scan")
    ap.add_argument("--show", type=str, default=None, help="Show name hint to pass to the model (optional)")
    ap.add_argument("--clip-seconds", type=int, default=0, help="Seconds of audio to transcribe if no text subs (0 = all, default: 0)")
    ap.add_argument("--audio-track", type=int, default=0, help="Audio track index for ffmpeg (default: 0)")
    ap.add_argument("--whisper-model", type=str, default="small", help="faster-whisper model size")
    ap.add_argument("--device", type=str, default="cpu", help="faster-whisper device: cpu or cuda")
    ap.add_argument("--compute-type", type=str, default="int8", help="faster-whisper compute type")
    ap.add_argument("--exts", type=str, default=",".join(sorted(VIDEO_EXTS_DEFAULT)), help="Comma-separated video extensions to include")
    ap.add_argument("--csv", type=str, default="episode_map.csv", help="Output CSV path")
    ap.add_argument("--cache", type=str, default=".episode_id_cache.json", help="Cache JSON path")
    ap.add_argument("--max-files", type=int, default=0, help="Process at most N files (0 = no limit)")

    # Logging options
    ap.add_argument("--log-level", type=str, default="INFO", help="DEBUG, INFO, WARNING, ERROR (default: INFO)")
    ap.add_argument("--log-file", type=str, default=None, help="Also write logs to this file")
    ap.add_argument("--log-transcript", action="store_true", help="DEBUG: log transcript excerpts (spoilers/privacy)")

    # NEW: prompt context options
    ap.add_argument(
        "--context",
        action="append",
        default=[],
        help="Additional context to include in the episode-identification prompt (repeatable).",
    )
    ap.add_argument(
        "--context-file",
        action="append",
        default=[],
        help="Path to a text file with additional context to include in the prompt (repeatable).",
    )
    ap.add_argument(
        "--context-per-file",
        action="store_true",
        help="If set, also read per-file sidecar context '<video_path>.context.txt' when present.",
    )

    args = ap.parse_args()
    setup_logging(args.log_level, args.log_file)

    root = Path(args.root).expanduser().resolve()
    logger.info("Starting scan. root=%s", root)

    if not root.exists():
        logger.error("Root path does not exist: %s", root)
        return 2

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        logger.error("ffmpeg/ffprobe not found in PATH. Install ffmpeg first.")
        return 2

    exts = {e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
            for e in args.exts.split(",") if e.strip()}
    logger.debug("Extensions: %s", sorted(exts))

    # Normalize context files into Paths
    global_context_files: list[Path] = [Path(p).expanduser().resolve() for p in (args.context_file or [])]
    global_contexts: list[str] = list(args.context or [])

    if global_contexts or global_context_files or args.context_per_file:
        logger.info(
            "Context enabled: %d inline context blocks, %d context files, per-file=%s",
            len(global_contexts),
            len(global_context_files),
            args.context_per_file,
        )

    cache_path = Path(args.cache)
    cache: dict[str, dict] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
            logger.info("Loaded cache: %s (%d entries)", cache_path, len(cache))
        except Exception as e:
            logger.warning("Failed to load cache (%s). Starting fresh. Error: %s", cache_path, str(e))
            cache = {}
    else:
        logger.info("No cache found. Will create: %s", cache_path)

    logger.info("Initializing OpenAI client and Whisper model...")
    client = get_openai_client()
    whisper = WhisperModel(args.whisper_model, device=args.device, compute_type=args.compute_type)
    logger.info("Whisper ready: model=%s device=%s compute=%s", args.whisper_model, args.device, args.compute_type)

    videos = list(iter_videos(root, exts))
    logger.info("Found %d video files to consider.", len(videos))

    rows: list[Row] = []
    processed = 0

    for i, vp in enumerate(videos, start=1):
        if args.max_files and processed >= args.max_files:
            logger.warning("Reached --max-files=%d, stopping.", args.max_files)
            break

        logger.info("[%d/%d] Processing: %s", i, len(videos), vp)
        fp = file_fingerprint(vp)

        cached = cache.get(fp)
        if cached is not None:
            logger.info("Cache hit: %s -> S%sE%s conf=%s",
                        vp.name,
                        cached.get("season") if cached.get("season") is not None else "?",
                        cached.get("episode") if cached.get("episode") is not None else "?",
                        cached.get("confidence"))
            rows.append(Row(
                filename=str(vp),
                season=cached.get("season"),
                episode=cached.get("episode"),
                confidence=cached.get("confidence"),
                title=cached.get("title"),
                method=cached.get("method", "cache"),
                error=cached.get("error"),
            ))
            processed += 1
            continue

        method = "unknown"
        t_file = time.time()

        try:
            text = extract_text_subtitles_to_text(vp)
            if text:
                method = "subs"
            else:
                text = transcribe_with_faster_whisper(
                    whisper, vp, clip_seconds=args.clip_seconds, audio_track=args.audio_track
                )
                method = "whisper"

            if not text or len(text) < 50:
                logger.warning("Transcript too short/empty for %s (len=%d).", vp.name, 0 if not text else len(text))
                guess = EpisodeGuess(season=None, episode=None, confidence=0.0, notes="empty transcript")
            else:
                show_hint = args.show or guess_show_from_path(vp, root)

                additional_context = build_additional_context(
                    global_contexts=global_contexts,
                    global_context_files=global_context_files,
                    per_file_context_enabled=args.context_per_file,
                    video_path=vp,
                )

                guess = identify_episode_with_openai(
                    client=client,
                    transcript=text,
                    filename_hint=vp.name,
                    show_hint=show_hint,
                    additional_context=additional_context,
                    log_transcript=args.log_transcript,
                )

            row = Row(
                filename=str(vp),
                season=guess.season,
                episode=guess.episode,
                confidence=guess.confidence,
                title=guess.title,
                method=method,
                error=None,
            )

            logger.info("Done: %s -> S%sE%s (conf=%.2f, method=%s, %.2fs)",
                        vp.name,
                        row.season if row.season is not None else "?",
                        row.episode if row.episode is not None else "?",
                        row.confidence if row.confidence is not None else 0.0,
                        method,
                        time.time() - t_file)

        except Exception as e:
            err = str(e)
            logger.exception("Error processing %s: %s", vp.name, err)
            row = Row(
                filename=str(vp),
                season=None,
                episode=None,
                confidence=None,
                title=None,
                method=method,
                error=err,
            )

        rows.append(row)

        cache[fp] = {
            "path": str(vp),
            "season": row.season,
            "episode": row.episode,
            "confidence": row.confidence,
            "title": row.title,
            "method": row.method,
            "error": row.error,
            "ts": int(time.time()),
        }
        try:
            cache_path.write_text(json.dumps(cache, indent=2))
            logger.debug("Cache updated: %s", cache_path)
        except Exception as e:
            logger.warning("Failed to write cache (%s): %s", cache_path, str(e))

        processed += 1

    logger.info("Printing results table (%d rows)...", len(rows))
    print_table(rows)

    csv_path = Path(args.csv)
    logger.info("Writing CSV: %s", csv_path)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "season", "episode", "confidence", "title", "method", "error"])
        for r in rows:
            w.writerow([r.filename, r.season, r.episode, r.confidence, r.title, r.method, r.error])

    logger.info("Finished. CSV=%s Cache=%s", csv_path, cache_path)
    print(f"\nWrote CSV: {csv_path}")
    print(f"Wrote cache: {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

