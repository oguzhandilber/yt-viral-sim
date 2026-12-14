"""YouTube VTT subtitle/transcript downloader & clean parser via yt-dlp."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s+-->")
_SHORT_TS_RE = re.compile(r"^(\d{2}):(\d{2})\.(\d{3})\s+-->")
_TAG_RE = re.compile(r"<[^>]+>")


def _parse_ts_seconds(line: str) -> float | None:
    m = _TS_RE.match(line.strip())
    if m:
        hh, mm, ss, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return hh * 3600 + mm * 60 + ss + ms / 1000.0
    m2 = _SHORT_TS_RE.match(line.strip())
    if m2:
        mm, ss, ms = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        return mm * 60 + ss + ms / 1000.0
    return None


def parse_vtt_excerpt(vtt_text: str, max_seconds: int = 75) -> str:
    """Parse WEBVTT captions up to max_seconds, stripping tags and rolling duplicates."""
    if not vtt_text:
        return ""
    lines_out: list[str] = []
    seen_lines: set[str] = set()
    curr_start: float | None = None

    for raw in vtt_text.splitlines():
        s = raw.strip()
        if not s or s == "WEBVTT" or s.startswith(("Kind:", "Language:", "NOTE", "STYLE", "align:", "position:")):
            continue
        ts = _parse_ts_seconds(s)
        if ts is not None:
            curr_start = ts
            continue
        if s.isdigit():
            continue
        if curr_start is not None and curr_start > max_seconds:
            break

        clean = _TAG_RE.sub("", s)
        clean = re.sub(r"&nbsp;", " ", clean)
        clean = re.sub(r"&amp;", "&", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        if not clean:
            continue

        norm = clean.lower()
        if norm in seen_lines:
            continue
        # Rolling captions often extend the previous line by 1-3 words
        if lines_out and norm.startswith(lines_out[-1].lower()):
            lines_out[-1] = clean
            seen_lines.add(norm)
            continue
        seen_lines.add(norm)
        lines_out.append(clean)

    return " ".join(lines_out).strip()


def fetch_transcript_excerpt(
    video_id: str,
    langs: tuple[str, ...] = ("en", "tr"),
    max_seconds: int = 75,
    timeout_s: int = 18,
) -> str:
    """Download first max_seconds of real spoken subtitles/auto-captions via yt-dlp."""
    if not video_id:
        return ""
    lang_str = ",".join(langs)
    url = f"https://www.youtube.com/watch?v={video_id}"
    with tempfile.TemporaryDirectory(prefix="yt_vtt_") as tmpdir:
        out_tmpl = str(Path(tmpdir) / "%(id)s.%(ext)s")
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--no-warnings",
            "--write-auto-sub",
            "--write-sub",
            "--sub-lang",
            lang_str,
            "--sub-format",
            "vtt",
            "-o",
            out_tmpl,
            url,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except Exception:
            return ""

        vtt_files = sorted(Path(tmpdir).glob("*.vtt"))
        if not vtt_files:
            return ""
        # Prefer explicit language ordering if multiple downloaded
        chosen = vtt_files[0]
        for lang in langs:
            for vf in vtt_files:
                if f".{lang}." in vf.name:
                    chosen = vf
                    break
            else:
                continue
            break
        try:
            text = chosen.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ""
        return parse_vtt_excerpt(text, max_seconds=max_seconds)
