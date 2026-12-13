"""Tests for PairwiseViralityRanker, chronological evaluator, and Sim-to-Real calibration."""

from pathlib import Path

from yt_viral_sim.config import SAMPLES_DIR
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.models.calibration import calibrate_from_studio
from yt_viral_sim.models.evaluator import train_and_evaluate
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker


def test_train_evaluate_and_save_load(populated_store: DuckDBStore, tmp_path: Path) -> None:
    model_file = tmp_path / "ranker.joblib"
    metrics = train_and_evaluate(populated_store, model_path=str(model_file))
    assert 0.0 <= metrics["pairwise_accuracy"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert model_file.exists()

    loaded = PairwiseViralityRanker.load(model_file)
    assert loaded is not None and loaded.is_trained

    strong = loaded.score_package(
        title="Why 90% of Cloud SaaS Will Fail Against Local AI",
        niche="tech_ai",
    )
    spam = loaded.score_package(
        title="YOU WON'T BELIEVE THIS INSANE TRICK!!!",
        niche="tech_ai",
    )
    assert spam["regret_risk"] > strong["regret_risk"]


def test_sim_to_real_calibration(populated_store: DuckDBStore, tmp_path: Path) -> None:
    res = calibrate_from_studio(
        populated_store,
        studio_csv_path=SAMPLES_DIR / "studio_analytics_sample.csv",
        ab_json_path=SAMPLES_DIR / "test_compare_sample.json",
        retrain=False,
    )
    assert res["imported_studio_rows"] >= 8
    assert res["imported_ab_tests"] >= 3
    assert "theta_shift" in res["persona_calibration"]
