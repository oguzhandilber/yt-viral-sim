"""YouTube channel & video outlier miner using yt-dlp (and optional YouTube Data API v3)."""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from yt_viral_sim.config import THUMB_DIR, ensure_dirs, load_seed_niches
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.miner.heatmap import parse_heatmap_metrics


def _parse_upload_date(upload_date: str | None) -> datetime | None:
    if not upload_date or len(upload_date) != 8:
        return None
    try:
        return datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _normalize_channel_url(handle_or_url: str, tab: str = "videos") -> str:
    s = handle_or_url.strip()
    if s.startswith("http://") or s.startswith("https://"):
        base = s.rstrip("/")
        if base.endswith("/videos") or base.endswith("/shorts"):
            return base
        return f"{base}/{tab}"
    if not s.startswith("@"):
        s = f"@{s}"
    return f"https://www.youtube.com/{s}/{tab}"


def _pick_thumbnail_url(info: dict[str, Any]) -> str:
    vid = info.get("id", "")
    thumbs = info.get("thumbnails") or []
    preferred = [
        t.get("url", "")
        for t in thumbs
        if t.get("url") and ("mqdefault" in t["url"] or "hqdefault" in t["url"] or "hq720" in t["url"])
    ]
    if preferred:
        return preferred[-1]
    if info.get("thumbnail"):
        return str(info["thumbnail"])
    if vid:
        return f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
    return ""


def _download_thumbnail(video_id: str, url: str, thumb_dir: Path | None = None) -> str:
    if not url or not video_id:
        return ""
    target_dir = thumb_dir or THUMB_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{video_id}.jpg"
    if out_path.exists() and out_path.stat().st_size > 1000:
        return str(out_path)
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 200 and len(resp.content) > 1000:
                out_path.write_bytes(resp.content)
                return str(out_path)
    except Exception:
        pass
    return ""


def _fetch_flat_playlist(channel_url: str, max_videos: int) -> dict[str, Any]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--playlist-end",
        str(max_videos),
        "--no-warnings",
        "--dump-single-json",
        channel_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"yt-dlp flat-playlist failed for {channel_url}: {proc.stderr[:300]}")
    return json.loads(proc.stdout)


def _fetch_video_metadata(video_id: str) -> dict[str, Any] | None:
    url = f"https://www.youtube.com/watch?v={video_id}"
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--no-warnings",
        "--dump-json",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout)
    except Exception:
        return None


def _build_video_record(
    info: dict[str, Any],
    niche: str,
    channel_id_fallback: str,
    download_thumbnails: bool,
    thumb_dir: Path,
) -> dict[str, Any]:
    vid = str(info.get("id") or "")
    views = int(info.get("view_count") or 0)
    likes = int(info.get("like_count") or 0)
    comments = int(info.get("comment_count") or 0)
    duration_s = float(info.get("duration") or 0.0)
    upload_date = str(info.get("upload_date") or "")
    dt = _parse_upload_date(upload_date)
    age_days = 1.0
    if dt is not None:
        age_days = max((datetime.now(timezone.utc) - dt).total_seconds() / 86400.0, 1.0)

    fmt = "shorts" if 0 < duration_s <= 65.0 else "long_form"
    thumb_url = _pick_thumbnail_url(info)
    thumb_path = _download_thumbnail(vid, thumb_url, thumb_dir) if download_thumbnails else ""

    like_rate = likes / max(views, 1)
    comment_rate = comments / max(views, 1)
    velocity_per_day = views / age_days
    desc_excerpt = str(info.get("description") or "")[:300].replace("\n", " ").strip()
    hm = parse_heatmap_metrics(info.get("heatmap"))

    return {
        "video_id": vid,
        "channel_id": str(info.get("channel_id") or channel_id_fallback),
        "niche": niche,
        "format": fmt,
        "title": str(info.get("title") or "").strip(),
        "duration_s": duration_s,
        "upload_date": upload_date,
        "view_count": views,
        "like_count": likes,
        "comment_count": comments,
        "like_rate": round(like_rate, 6),
        "comment_rate": round(comment_rate, 6),
        "velocity_per_day": round(velocity_per_day, 2),
        "outlier_score": 1.0,
        "thumbnail_url": thumb_url,
        "thumbnail_path": thumb_path,
        "transcript_excerpt": desc_excerpt,
        "heatmap_json": hm["heatmap_json"],
        "heatmap_early_retention": hm["early_retention"],
        "heatmap_sustained": hm["sustained"],
        "heatmap_tail_hold": hm["tail_hold"],
        "heatmap_peaks": hm["peaks"],
    }


def mine_channel(
    store: DuckDBStore,
    handle_or_url: str,
    niche: str = "general",
    language: str = "en",
    max_videos: int = 16,
    download_thumbnails: bool = True,
    max_workers: int = 5,
    thumb_dir: Path | None = None,
) -> dict[str, Any]:
    """Mine real videos and thumbnails from a YouTube channel into DuckDB."""
    ensure_dirs()
    tdir = thumb_dir or THUMB_DIR
    channel_url = _normalize_channel_url(handle_or_url, tab="videos")
    playlist = _fetch_flat_playlist(channel_url, max_videos=max_videos)

    entries = [e for e in (playlist.get("entries") or []) if e and e.get("id")]
    ch_id = str(playlist.get("channel_id") or playlist.get("uploader_id") or handle_or_url)
    ch_name = str(playlist.get("channel") or playlist.get("uploader") or handle_or_url)

    infos: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_video_metadata, str(e["id"])): e for e in entries}
        for fut in as_completed(futs):
            res = fut.result()
            if res and res.get("title"):
                infos.append(res)

    if not infos:
        return {"channel": ch_name, "videos_mined": 0, "channel_id": ch_id}

    follower_count = max(int(i.get("channel_follower_count") or 0) for i in infos)
    real_ch_id = str(infos[0].get("channel_id") or ch_id)

    records = [
        _build_video_record(i, niche=niche, channel_id_fallback=real_ch_id, download_thumbnails=download_thumbnails, thumb_dir=tdir)
        for i in infos
    ]

    store.upsert_channel(
        {
            "channel_id": real_ch_id,
            "handle": handle_or_url,
            "name": str(infos[0].get("channel") or ch_name),
            "niche": niche,
            "language": language,
            "follower_count": follower_count,
        }
    )
    store.upsert_videos(records)

    return {
        "channel_id": real_ch_id,
        "channel": str(infos[0].get("channel") or ch_name),
        "niche": niche,
        "videos_mined": len(records),
        "thumbnails_downloaded": sum(1 for r in records if r["thumbnail_path"]),
    }


def mine_seed_niche(
    store: DuckDBStore,
    niche_key: str | None = None,
    max_videos_per_channel: int = 14,
    download_thumbnails: bool = True,
) -> list[dict[str, Any]]:
    """Mine curated channels from configs/seed_niches.json."""
    seed = load_seed_niches()
    targets = {niche_key: seed[niche_key]} if (niche_key and niche_key in seed) else seed
    results: list[dict[str, Any]] = []
    for nkey, ncfg in targets.items():
        lang = ncfg.get("language", "en")
        for ch in ncfg.get("channels", []):
            try:
                res = mine_channel(
                    store=store,
                    handle_or_url=ch["handle"],
                    niche=nkey,
                    language=ch.get("language", lang),
                    max_videos=max_videos_per_channel,
                    download_thumbnails=download_thumbnails,
                )
                results.append(res)
            except Exception as exc:
                results.append(
                    {
                        "channel": ch["handle"],
                        "niche": nkey,
                        "videos_mined": 0,
                        "error": str(exc)[:200],
                    }
                )
    return results


def has_youtube_api_key() -> bool:
    return bool(os.environ.get("YOUTUBE_API_KEY"))
