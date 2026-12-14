"""YouTube Crowd 'Most Replayed' Heatmap parser and fetcher via yt-dlp."""

from __future__ import annotations

import json
import subprocess
from typing import Any

import numpy as np


def parse_heatmap_metrics(heatmap: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Extract early retention, sustained engagement, tail hold, and peak count from 100-bucket heatmap."""
    if not heatmap or len(heatmap) < 20:
        return {
            "has_heatmap": False,
            "heatmap_json": "",
            "early_retention": -1.0,
            "sustained": -1.0,
            "tail_hold": -1.0,
            "peaks": 0,
        }

    vals = np.array([float(b.get("value") or 0.0) for b in heatmap], dtype=np.float64)
    n = len(vals)

    # Bucket 0 is almost always normalized to 1.0 (video start); measure post-drop 2..12
    i_early_end = max(4, int(round(n * 0.12)))
    i_body_end = max(i_early_end + 5, int(round(n * 0.85)))
    i_tail_start = max(0, int(round(n * 0.80)))
    i_tail_end = max(i_tail_start + 3, int(round(n * 0.95)))

    early = float(np.mean(vals[2:i_early_end]))
    sustained = float(np.mean(vals[i_early_end:i_body_end]))
    tail_hold = float(np.mean(vals[i_tail_start:i_tail_end]))

    # Count distinct re-watch spikes (>= 0.60, separated by >= 4 buckets)
    peaks = 0
    last_peak_idx = -10
    for i in range(3, n - 2):
        if vals[i] >= 0.60 and vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1]:
            if i - last_peak_idx >= 4:
                peaks += 1
                last_peak_idx = i

    compact_vals = [round(float(v), 4) for v in vals]
    return {
        "has_heatmap": True,
        "heatmap_json": json.dumps(compact_vals),
        "early_retention": round(early, 4),
        "sustained": round(sustained, 4),
        "tail_hold": round(tail_hold, 4),
        "peaks": int(peaks),
    }


def fetch_video_heatmap(video_id: str, timeout_s: int = 22) -> dict[str, Any]:
    """Fetch full metadata via yt-dlp and extract real YouTube crowd heatmap metrics."""
    if not video_id:
        return {"video_id": video_id, **parse_heatmap_metrics(None)}
    url = f"https://www.youtube.com/watch?v={video_id}"
    cmd = ["yt-dlp", "--skip-download", "--no-warnings", "--dump-json", url]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"video_id": video_id, **parse_heatmap_metrics(None)}
        info = json.loads(proc.stdout)
        parsed = parse_heatmap_metrics(info.get("heatmap"))
        return {"video_id": video_id, **parsed}
    except Exception:
        return {"video_id": video_id, **parse_heatmap_metrics(None)}
