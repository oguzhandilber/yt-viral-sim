"""Tests for Feed-Context Arena, 1s Retention Hazard, Shorts physics, and Exit Interviews."""

from pathlib import Path

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.models.evaluator import train_and_evaluate
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard


def test_feed_arena_simulation(populated_store: DuckDBStore, tmp_path: Path) -> None:
    model_file = tmp_path / "ranker.joblib"
    train_and_evaluate(populated_store, model_path=str(model_file))
    ranker = PairwiseViralityRanker.load(model_file)

    sample_thumb = populated_store.get_videos(limit=1)[0]["thumbnail_path"]
    arena = simulate_feed_arena(
        store=populated_store,
        title="Why 90% of Cloud SaaS Will Collapse in 2026",
        niche="tech_ai",
        fmt="long_form",
        image_path=sample_thumb,
        ranker=ranker,
    )
    assert 0.0 <= arena["win_rate_pct"] <= 100.0
    assert 1.0 <= arena["predicted_browse_ctr_pct"] <= 15.0
    assert len(arena["competitor_grid"]) == 10
    assert arena["blink_test"]["heatmap_data_uri"].startswith("data:image/jpeg;base64,")


def test_retention_hazard_detects_slow_intro_and_shorts_loop() -> None:
    bad_script = (
        "Hey guys welcome back to my channel! Make sure to subscribe and hit the bell before we start. "
        "Today we are going to talk about general things in life for a long time without any proof."
    )
    ret = simulate_retention_hazard(
        title="Why 90% of Cloud SaaS Will Collapse",
        script=bad_script,
        fmt="long_form",
    )
    assert ret["epistemic_audit"]["passed"] is False
    assert any(ei["trigger_code"] == "SLOW_INTRO" for ei in ret["exit_interviews"])

    shorts_script = (
        "3 seconds to lose half your viewers — here is the proof we measured across 50 channels. "
        "[VISUAL: Retention graph] Fix the first frame and loop back into those 3 seconds."
    )
    s_ret = simulate_retention_hazard(
        title="3 Seconds to Lose Half Your Viewers",
        script=shorts_script,
        fmt="shorts",
    )
    assert s_ret["shorts_physics"]["viewed_vs_swiped_pct"] > 0.0
    assert s_ret["shorts_physics"]["predicted_loop_rate_pct"] > 0.0
