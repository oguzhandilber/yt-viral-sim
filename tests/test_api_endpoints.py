"""FastAPI endpoint integration tests using TestClient on isolated DuckDB."""

import sys

from fastapi.testclient import TestClient

from yt_viral_sim.api.app import app
from yt_viral_sim.db.store import DuckDBStore


def test_api_endpoints(populated_store: DuckDBStore, monkeypatch) -> None:
    api_mod = sys.modules["yt_viral_sim.api.app"]
    monkeypatch.setattr(api_mod, "_get_store", lambda: DuckDBStore(populated_store.db_path))
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    st = client.get("/api/stats").json()
    assert st["videos"] == 10

    ret = client.post(
        "/api/retention/simulate",
        json={"title": "Test Title", "script": "Here is the proof with 50% data gain.", "niche": "tech_ai", "format": "long_form"},
    )
    assert ret.status_code == 200
    assert "retention" in ret.json()

    tourn = client.post(
        "/api/tournament/run",
        json={"topic": "Yapay Zeka Ajanları", "niche": "turkish_edu_tech", "language": "tr"},
    )
    assert tourn.status_code == 200
    assert tourn.json()["language"] == "tr"

    port = client.get("/api/portfolio")
    assert port.status_code == 200
    assert len(port.json()["bandit"]["channels"]) >= 5

    bench = client.get("/api/benchmark")
    assert bench.status_code == 200
