"""Sim-to-Real calibration flywheel: ingest YouTube Studio CSV & Test & Compare A/B results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from yt_viral_sim.config import PERSONA_CALIBRATION_PATH, ensure_dirs
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.models.evaluator import train_and_evaluate
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker


def import_studio_csv(store: DuckDBStore, csv_path: Path | str) -> list[dict[str, Any]]:
    """Parse YouTube Studio Analytics CSV and upsert into DuckDB."""
    p = Path(csv_path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "video_id": r["video_id"].strip(),
                    "channel_name": r.get("channel_name", "").strip(),
                    "title": r.get("title", "").strip(),
                    "niche": r.get("niche", "general").strip(),
                    "format": r.get("format", "long_form").strip(),
                    "impressions": int(float(r.get("impressions") or 0)),
                    "browse_ctr": float(r.get("browse_ctr") or 0.0),
                    "suggested_ctr": float(r.get("suggested_ctr") or 0.0),
                    "avd_s": float(r.get("avg_view_duration_s") or 0.0),
                    "duration_s": float(r.get("duration_s") or 0.0),
                    "retention_30s": float(r.get("retention_30s") or 0.0),
                    "like_rate": float(r.get("like_rate") or 0.0),
                    "subs_per_1k": float(r.get("subs_per_1k") or 0.0),
                    "rpm_usd": float(r.get("rpm_usd") or 0.0),
                    "views_72h": int(float(r.get("views_72h") or 0)),
                }
            )
    store.upsert_studio_telemetry(rows)
    return rows


def import_ab_json(store: DuckDBStore, json_path: Path | str) -> list[dict[str, Any]]:
    """Parse YouTube Test & Compare A/B thumbnail JSON and upsert into DuckDB."""
    p = Path(json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else [data]
    store.upsert_ab_results(rows)
    return rows


def calibrate_persona_priors(
    studio_rows: list[dict[str, Any]],
    ranker: PairwiseViralityRanker | None,
    calibration_path: Path | None = None,
) -> dict[str, Any]:
    """Calibrate baseline click threshold theta_bias and temperature tau against real Studio Browse CTR."""
    ensure_dirs()
    out_path = Path(calibration_path) if calibration_path else PERSONA_CALIBRATION_PATH
    long_rows = [r for r in studio_rows if r.get("format", "long_form") == "long_form" and r.get("browse_ctr", 0.0) > 0]
    shorts_rows = [r for r in studio_rows if r.get("format") == "shorts" and r.get("retention_30s", 0.0) > 0]

    theta_shift = 0.0
    temp_scale = 1.0
    ctr_mae = 0.0

    if long_rows and ranker is not None:
        utilities = np.array(
            [
                ranker.score_package(
                    title=r.get("title", ""),
                    niche=r.get("niche", "general"),
                    fmt="long_form",
                    duration_s=float(r.get("duration_s") or 600.0),
                )["utility"]
                for r in long_rows
            ],
            dtype=np.float64,
        )
        actual_ctrs = np.array([float(r["browse_ctr"]) for r in long_rows], dtype=np.float64)

        def loss_fn(params: np.ndarray) -> float:
            shift, scale = params[0], max(0.35, params[1])
            # Calibrated logit -> realistic YouTube Browse CTR (1.5% - 14%)
            pred_ctr = 0.015 + 0.125 / (1.0 + np.exp(-np.clip((utilities - shift) / scale, -8.0, 8.0)))
            return float(np.mean((pred_ctr - actual_ctrs) ** 2))

        res = minimize(loss_fn, x0=np.array([0.0, 1.0]), method="Nelder-Mead", options={"maxiter": 150})
        theta_shift = float(np.clip(res.x[0], -2.0, 2.0))
        temp_scale = float(np.clip(res.x[1], 0.4, 2.5))
        pred_final = 0.015 + 0.125 / (1.0 + np.exp(-np.clip((utilities - theta_shift) / temp_scale, -8.0, 8.0)))
        ctr_mae = float(np.mean(np.abs(pred_final - actual_ctrs)))

    ret30_mean = float(np.mean([r["retention_30s"] for r in long_rows])) if long_rows else 0.58
    shorts_ret_mean = float(np.mean([r["retention_30s"] for r in shorts_rows])) if shorts_rows else 0.72

    payload = {
        "theta_shift": round(theta_shift, 4),
        "temp_scale": round(temp_scale, 4),
        "calibrated_ctr_mae": round(ctr_mae, 4),
        "studio_samples": len(studio_rows),
        "target_ret30_baseline": round(ret30_mean, 4),
        "target_shorts_viewed_baseline": round(shorts_ret_mean, 4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def calibrate_from_studio(
    store: DuckDBStore,
    studio_csv_path: Path | str | None = None,
    ab_json_path: Path | str | None = None,
    retrain: bool = True,
) -> dict[str, Any]:
    """Run full Sim-to-Real flywheel: ingest telemetry & A/B winners, calibrate personas, warm-start retrain."""
    imported_studio = 0
    imported_ab = 0

    if studio_csv_path:
        imported_studio = len(import_studio_csv(store, studio_csv_path))
    if ab_json_path:
        imported_ab = len(import_ab_json(store, ab_json_path))

    # Also register high-performing Studio videos as real niche signal if pairs exist
    retrain_metrics: dict[str, Any] | None = None
    if retrain and len(store.get_videos()) >= 4:
        retrain_metrics = train_and_evaluate(store)

    ranker = PairwiseViralityRanker.load()
    studio_rows = store.get_studio_telemetry()
    persona_cal = calibrate_persona_priors(studio_rows, ranker)

    return {
        "imported_studio_rows": imported_studio,
        "imported_ab_tests": imported_ab,
        "persona_calibration": persona_cal,
        "retrain_metrics": retrain_metrics,
    }
