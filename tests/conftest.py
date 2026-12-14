"""Shared isolated DuckDB and synthetic thumbnail fixtures for yt-viral-sim tests."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("YT_SIM_DISABLE_ONNX", "1")
os.environ.setdefault("YT_SIM_DISABLE_OCR", "1")
os.environ.setdefault("YT_SIM_DISABLE_NET", "1")

import pytest
from PIL import Image, ImageDraw

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.miner.outlier import build_counterfactual_pairs


def _make_thumb(path: Path, bg_rgb: tuple[int, int, int], spot_rgb: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (320, 180), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.ellipse([195, 35, 285, 135], fill=spot_rgb)
    draw.rectangle([20, 40, 145, 75], fill=(255, 255, 255))
    img.save(path, format="JPEG")
    return str(path)


@pytest.fixture()
def populated_store(tmp_path: Path) -> DuckDBStore:
    db_path = tmp_path / "test.duckdb"
    thumb_dir = tmp_path / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    store = DuckDBStore(db_path)
    store.upsert_channel(
        {
            "channel_id": "ch_tech_1",
            "handle": "@TestTech",
            "name": "Test Tech",
            "niche": "tech_ai",
            "language": "en",
            "follower_count": 500000,
        }
    )

    samples = [
        ("v01", "Why 90% of Cloud SaaS Will Fail Against Local AI", 480000, 24000, 1800, "20260110", (15, 20, 40), (255, 60, 80)),
        ("v02", "How Local Agents Cut Costs by 75% in 48 Hours", 390000, 19000, 1400, "20260201", (10, 30, 25), (250, 210, 40)),
        ("v03", "The Hidden Flaw Breaking Modern AI Pipelines", 420000, 21000, 1500, "20260305", (20, 15, 35), (56, 189, 248)),
        ("v04", "I Tested 12 Open Source Models: Real Benchmark Proof", 350000, 17000, 1200, "20260410", (25, 25, 30), (255, 90, 30)),
        ("v05", "Weekly Software Updates and Patch Notes Episode 4", 42000, 900, 45, "20260120", (95, 95, 95), (120, 120, 120)),
        ("v06", "General Overview of Programming Concepts Part 2", 38000, 800, 35, "20260215", (100, 102, 105), (118, 118, 122)),
        ("v07", "Reviewing Random Tools Online Stream Highlights", 51000, 1100, 60, "20260318", (90, 92, 95), (115, 115, 115)),
        ("v08", "Setup Tour and Desk Gear Update 2026", 45000, 950, 40, "20260422", (88, 90, 92), (110, 112, 115)),
        ("v09", "Why Nobody Can Stop Autonomous Coding Agents", 510000, 26000, 2100, "20260512", (12, 18, 35), (255, 45, 95)),
        ("v10", "Basic Terminal Shortcuts Tutorial for Beginners", 41000, 850, 30, "20260520", (92, 95, 98), (110, 110, 112)),
    ]

    videos = []
    for vid, title, views, likes, comments, udate, bg, spot in samples:
        tpath = _make_thumb(thumb_dir / f"{vid}.jpg", bg, spot)
        videos.append(
            {
                "video_id": vid,
                "channel_id": "ch_tech_1",
                "niche": "tech_ai",
                "format": "long_form",
                "title": title,
                "duration_s": 640.0,
                "upload_date": udate,
                "view_count": views,
                "like_count": likes,
                "comment_count": comments,
                "like_rate": likes / views,
                "comment_rate": comments / views,
                "velocity_per_day": views / 30.0,
                "thumbnail_path": tpath,
            }
        )

    store.upsert_videos(videos)
    build_counterfactual_pairs(store)
    yield store
    store.close()
