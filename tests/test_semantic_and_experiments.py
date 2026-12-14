"""Tests for Inverted-U duration physics, confidence tiers, storytelling retention, and experiments API."""

from pathlib import Path

from fastapi.testclient import TestClient

from yt_viral_sim.api.app import app
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.models.experiments import run_ablation_and_locked_exam
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker, classify_confidence
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard


def test_confidence_tiers_and_inverted_u_duration(populated_store: DuckDBStore) -> None:
    assert classify_confidence(0.85)["tier"] == "HIGH_CONFIDENCE"
    assert classify_confidence(0.58)["tier"] == "MODERATE"
    assert classify_confidence(0.51)["tier"] == "UNCERTAIN_EXTERNAL_SHOCK"

    videos = populated_store.get_videos()
    pairs = populated_store.get_pairs()
    ranker = PairwiseViralityRanker(
        feature_groups=("cv_core", "text_core", "duration_physics", "context"),
        objective_mode="ensemble",
    )
    ranker.fit(videos, pairs, use_nested_cv=False)

    # Normal duration (~600s) vs extreme 3-hour compilation (~10800s) vs micro 90s announcement
    sc_normal = ranker.score_package("Why Local AI Agents Win", niche="tech_ai", duration_s=640.0)
    sc_mega = ranker.score_package("Why Local AI Agents Win", niche="tech_ai", duration_s=10800.0)
    sc_micro = ranker.score_package("Why Local AI Agents Win", niche="tech_ai", duration_s=90.0)

    assert sc_normal["diagnostics"]["features"]["is_mega_compilation"] == 0.0
    assert sc_mega["diagnostics"]["features"]["is_mega_compilation"] == 1.0
    assert sc_micro["diagnostics"]["features"]["is_micro_announcement"] == 1.0
    assert "attribution" in sc_normal


def test_storytelling_cold_open_vs_slow_intro() -> None:
    story_script = (
        "The Draupner gas platform was caught between two storms in the North Sea, "
        "until a 26-meter wall of water hit the steel deck — here is the proof."
    )
    slow_script = (
        "Hey guys welcome back to my channel! Make sure to subscribe and hit the bell "
        "before we start talking about stuff today."
    )
    r_story = simulate_retention_hazard("Are Rogue Waves Real?", story_script, niche="science_explainer")
    r_slow = simulate_retention_hazard("Are Rogue Waves Real?", slow_script, niche="science_explainer")

    assert r_story["story_cold_open_detected"] is True
    assert r_story["retention_30s_pct"] > r_slow["retention_30s_pct"]


def test_experiments_runner_and_api(populated_store: DuckDBStore, tmp_path: Path) -> None:
    # Check /api/experiments endpoint works cleanly
    client = TestClient(app)
    res = client.get("/api/experiments")
    assert res.status_code == 200

    # Run lightweight ablation check on populated_store
    rep = run_ablation_and_locked_exam(populated_store, out_path=tmp_path / "exp.json")
    assert len(rep["ablations"]) >= 5
    assert "permutation_test" in rep
