"""Tests for within-channel outlier normalization and counterfactual pair construction."""

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.miner.outlier import build_counterfactual_pairs


def test_within_channel_outliers_and_pairs(populated_store: DuckDBStore) -> None:
    videos = populated_store.get_videos()
    assert len(videos) == 10
    scores = {v["video_id"]: v["outlier_score"] for v in videos}
    assert scores["v09"] > 1.8
    assert scores["v06"] < 0.6

    pairs = build_counterfactual_pairs(populated_store)
    assert len(pairs) >= 12
    for p in pairs:
        assert p["pos_outlier"] > p["neg_outlier"]
        assert p["log_margin"] > 0.0
        assert p["format"] == "long_form"
