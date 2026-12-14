"""Tests for zero-leakage disjoint splitting, VTT transcript parsing, and 3-tier benchmark."""

from pathlib import Path

from PIL import Image, ImageDraw

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.miner.transcript import parse_vtt_excerpt
from yt_viral_sim.models.benchmark import run_viral_benchmark
from yt_viral_sim.models.evaluator import split_disjoint_videos_and_pairs


def test_parse_vtt_excerpt_deduplicates_and_cuts_off() -> None:
    sample_vtt = """WEBVTT
Kind: captions
Language: en

00:00:00.200 --> 00:00:02.100
<c>The Draupner wave</c>

00:00:02.100 --> 00:00:05.000
The Draupner wave broke every ocean model.

00:00:05.000 --> 00:00:08.000
The Draupner wave broke every ocean model.

00:01:25.000 --> 00:01:29.000
This sentence is past 75 seconds and must be excluded.
"""
    txt = parse_vtt_excerpt(sample_vtt, max_seconds=75)
    assert "broke every ocean model" in txt
    assert "must be excluded" not in txt
    assert txt.count("broke every ocean model") == 1


def test_strict_disjoint_split_and_3tier_benchmark(populated_store: DuckDBStore, tmp_path: Path) -> None:
    # Add a second channel so Leave-Channel-Out tests both channels
    tdir = tmp_path / "thumbs2"
    tdir.mkdir(parents=True, exist_ok=True)
    populated_store.upsert_channel(
        {
            "channel_id": "ch_sci_2",
            "handle": "@TestScience",
            "name": "Test Science",
            "niche": "science_explainer",
            "language": "en",
            "follower_count": 900000,
        }
    )

    extra = [
        ("s01", "Why Quantum Physics Breaks Intuition (Real Proof)", 900000, 52000, 3100, "20260105", (10, 15, 30), (255, 70, 70), "Quantum physics proved our intuition wrong in 3 experiments. Here is the measured data."),
        ("s02", "The $1M Math Flaw Inside Encryption", 820000, 48000, 2900, "20260208", (15, 20, 40), (56, 189, 248), "We tested modern encryption and found a $1M mathematical flaw inside prime curves."),
        ("s03", "How 100 Seconds of Light Breaks Time", 780000, 44000, 2600, "20260312", (12, 18, 28), (250, 204, 21), "100 seconds of light reveals why time behaves weirdly near massive gravity wells."),
        ("s04", "General Math Definitions Episode 1", 95000, 1800, 80, "20260118", (95, 95, 95), (112, 112, 112), "Hey guys welcome back to my channel! Today we will talk about general definitions."),
        ("s05", "Channel Update and Q&A Stream Recap", 85000, 1500, 65, "20260224", (92, 94, 96), (110, 110, 110), "Before we start make sure to subscribe and hit the bell for channel updates."),
        ("s06", "Basic Calculus Notes Overview Part 3", 92000, 1700, 70, "20260401", (90, 92, 94), (108, 108, 110), "Welcome back! Let us slowly review old notes from last semester."),
    ]
    rows = []
    for vid, title, views, likes, comments, udate, bg, spot, transcript in extra:
        tp = tdir / f"{vid}.jpg"
        img = Image.new("RGB", (320, 180), bg)
        ImageDraw.Draw(img).ellipse([190, 35, 280, 130], fill=spot)
        img.save(tp, format="JPEG")
        rows.append(
            {
                "video_id": vid,
                "channel_id": "ch_sci_2",
                "niche": "science_explainer",
                "format": "long_form",
                "title": title,
                "duration_s": 720.0,
                "upload_date": udate,
                "view_count": views,
                "like_count": likes,
                "comment_count": comments,
                "like_rate": likes / views,
                "comment_rate": comments / views,
                "velocity_per_day": views / 30.0,
                "thumbnail_path": str(tp),
                "transcript_excerpt": transcript,
            }
        )
    populated_store.upsert_videos(rows)
    pairs = build_counterfactual_pairs(populated_store)
    videos = populated_store.get_videos()

    tr_v, va_v, tr_p, va_p = split_disjoint_videos_and_pairs(videos, pairs)
    assert {v["video_id"] for v in tr_v}.isdisjoint({v["video_id"] for v in va_v})
    assert len(tr_p) >= 2 and len(va_p) >= 2

    bench = run_viral_benchmark(
        populated_store,
        fetch_transcripts=False,
        case_study_pairs=4,
        out_path=tmp_path / "bench.json",
    )
    assert bench["tier2_leave_channel_out"]["n_unseen_channels_tested"] == 2
    assert bench["tier3_real_case_studies"]["n_case_studies"] >= 2
    assert bench["tier3_real_case_studies"]["transcripts_compared"] >= 1
