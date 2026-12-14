"""Tests for v1 upgrades: Heatmap parser, External Demand query, OCR info-gain, VLM Judge, and Official Studio CSV."""

from pathlib import Path

import sys

from fastapi.testclient import TestClient

from yt_viral_sim.api.app import app
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.external_demand import extract_search_query
from yt_viral_sim.features.thumbnail_ocr import compute_ocr_title_info_gain
from yt_viral_sim.features.vlm_judge import judge_package_pair
from yt_viral_sim.miner.heatmap import parse_heatmap_metrics
from yt_viral_sim.models.calibration import import_studio_csv


def test_parse_heatmap_metrics() -> None:
    buckets = [{"start_time": i * 10.0, "end_time": (i + 1) * 10.0, "value": 0.45} for i in range(100)]
    buckets[0]["value"] = 1.0
    buckets[25]["value"] = 0.85
    buckets[60]["value"] = 0.72
    parsed = parse_heatmap_metrics(buckets)
    assert parsed["has_heatmap"] is True
    assert 0.40 <= parsed["sustained"] <= 0.55
    assert parsed["peaks"] == 2


def test_external_demand_query_and_ocr_info_gain() -> None:
    q = extract_search_query("Why the NVIDIA Scandal Goes Deeper Than You Think")
    assert "NVIDIA" in q
    assert "why" not in q.lower().split()

    gain_redundant = compute_ocr_title_info_gain("NVIDIA Scandal", "NVIDIA Scandal Explained")
    gain_novel = compute_ocr_title_info_gain("90% COLLAPSE", "Why Local AI Agents Are Replacing Cloud SaaS")
    assert gain_novel > gain_redundant


def test_vlm_judge_position_consistent_offline() -> None:
    pkg_a = {"title": "Strong Package", "ocr_text": "72% CHEAPER", "ocr_info_gain": 0.9, "blink_pct": 80.0, "wiki_tam": 9.0, "ranker_utility": 1.2, "regret_pct": 18.0}
    pkg_b = {"title": "Weak Package", "ocr_text": "", "ocr_info_gain": 0.0, "blink_pct": 35.0, "wiki_tam": 1.0, "ranker_utility": -0.8, "regret_pct": 65.0}
    res = judge_package_pair(pkg_a, pkg_b, niche="tech_ai")
    assert res["winner"] == "A"
    assert res["position_consistent"] is True
    assert res["prob_a_wins"] > 0.7


def test_official_studio_table_data_csv(populated_store: DuckDBStore, tmp_path: Path) -> None:
    csv_file = tmp_path / "Table data.csv"
    csv_file.write_text(
        "Content,Video title,Views,Impressions,Impressions click-through rate (%),Average view duration,Duration,RPM (USD)\n"
        "Total,,50000,600000,7.5%,5:00,10:00,12.5\n"
        "vid_001,Why Local AI Agents Win,42000,500000,8.2%,6:15,10:20,14.80\n",
        encoding="utf-8",
    )
    rows = import_studio_csv(populated_store, csv_file)
    assert len(rows) == 1
    assert rows[0]["video_id"] == "vid_001"
    assert abs(rows[0]["browse_ctr"] - 0.082) < 1e-4
    assert rows[0]["avd_s"] == 375.0


def test_v1_api_endpoints(populated_store: DuckDBStore, monkeypatch) -> None:
    api_mod = sys.modules["yt_viral_sim.api.app"]
    monkeypatch.setattr(api_mod, "_get_store", lambda: DuckDBStore(populated_store.db_path))
    client = TestClient(app)
    assert client.get("/api/demand?q=NVIDIA").status_code == 200
    assert client.get("/api/heatmap/model").status_code == 200
    r = client.post(
        "/api/vlm/judge",
        data={"title_a": "Why 90% of Cloud SaaS Fails", "title_b": "Cloud SaaS Overview", "niche": "tech_ai"},
    )
    assert r.status_code == 200
    assert r.json()["winner"] in ("A", "B", "TIE")
