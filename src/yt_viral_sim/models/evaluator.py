"""Strict chronological out-of-time evaluator, metrics (Tau/Brier/ECE), and trap logging."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import brier_score_loss

from yt_viral_sim.config import LATEST_MODEL_PATH
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    """Expected Calibration Error across probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (float(np.sum(mask)) / len(y_true)) * abs(acc - conf)
    return round(float(ece), 4)


def train_and_evaluate(
    store: DuckDBStore,
    model_path: str | None = None,
) -> dict[str, Any]:
    """Build counterfactual pairs, run strict chronological split evaluation, then fit final production ranker."""
    videos = store.get_videos()
    if len(videos) < 4:
        raise ValueError("Need at least 4 mined videos in DuckDB before training. Run `yt-sim mine` first.")

    pairs = build_counterfactual_pairs(store)
    if len(pairs) < 4:
        raise ValueError("Need at least 4 counterfactual pairs to run train/validation split.")

    ab_results = store.get_ab_results()
    video_map = {v["video_id"]: v for v in videos}

    # Strict chronological split by max_upload_date (oldest 75% train, newest 25% val)
    pairs_sorted = sorted(pairs, key=lambda p: p.get("max_upload_date") or "")
    split_idx = max(2, min(len(pairs_sorted) - 2, int(len(pairs_sorted) * 0.75)))
    train_pairs = pairs_sorted[:split_idx]
    val_pairs = pairs_sorted[split_idx:]

    train_vids = set()
    for p in train_pairs:
        train_vids.add(p["pos_video_id"])
        train_vids.add(p["neg_video_id"])
    train_video_list = [video_map[vid] for vid in train_vids if vid in video_map]
    if len(train_video_list) < 4:
        train_video_list = videos

    eval_ranker = PairwiseViralityRanker()
    eval_ranker.fit(train_video_list, train_pairs, extra_ab_pairs=ab_results)

    # Evaluate on held-out chronological validation pairs
    y_true: list[int] = []
    y_prob: list[float] = []
    val_video_scores: dict[str, tuple[float, float]] = {}  # vid -> (pred_utility, actual_outlier)
    traps: list[dict[str, Any]] = []

    for p in val_pairs:
        vp = video_map.get(p["pos_video_id"])
        vn = video_map.get(p["neg_video_id"])
        if not vp or not vn:
            continue
        vec_p, _ = eval_ranker.pipeline.extract_vector(
            title=vp["title"],
            niche=vp["niche"],
            fmt=vp["format"],
            duration_s=float(vp.get("duration_s") or 600.0),
            image_path=vp.get("thumbnail_path") or None,
            video_id=vp["video_id"],
        )
        vec_n, _ = eval_ranker.pipeline.extract_vector(
            title=vn["title"],
            niche=vn["niche"],
            fmt=vn["format"],
            duration_s=float(vn.get("duration_s") or 600.0),
            image_path=vn.get("thumbnail_path") or None,
            video_id=vn["video_id"],
        )
        prob_pos = eval_ranker.predict_pair_prob(vec_p, vec_n)
        y_true.extend([1, 0])
        y_prob.extend([prob_pos, 1.0 - prob_pos])

        sp = eval_ranker.score_package(
            title=vp["title"],
            niche=vp["niche"],
            fmt=vp["format"],
            duration_s=float(vp.get("duration_s") or 600.0),
            image_path=vp.get("thumbnail_path") or None,
        )["utility"]
        sn = eval_ranker.score_package(
            title=vn["title"],
            niche=vn["niche"],
            fmt=vn["format"],
            duration_s=float(vn.get("duration_s") or 600.0),
            image_path=vn.get("thumbnail_path") or None,
        )["utility"]
        val_video_scores[vp["video_id"]] = (sp, float(vp["outlier_score"]))
        val_video_scores[vn["video_id"]] = (sn, float(vn["outlier_score"]))

        # Record false-positive traps: model strongly favored the underperformer (prob_pos < 0.38)
        if prob_pos < 0.38 and len(traps) < 12:
            traps.append(
                {
                    "trap_id": str(uuid.uuid4())[:12],
                    "title": vn["title"],
                    "niche": vn["niche"],
                    "predicted_score": round(1.0 - prob_pos, 4),
                    "actual_outcome": float(vn["outlier_score"]),
                    "failure_reason": f"Simülasyon '{vn['title'][:55]}' paketini tuttu ama gerçek outlier {vn['outlier_score']}x kaldı (kazanan: {vp['outlier_score']}x).",
                }
            )

    y_true_arr = np.array(y_true, dtype=np.int32)
    y_prob_arr = np.array(y_prob, dtype=np.float64)
    pairwise_acc = float(np.mean((y_prob_arr >= 0.5) == (y_true_arr == 1))) if len(y_true_arr) else 0.5
    brier = float(brier_score_loss(y_true_arr, y_prob_arr)) if len(y_true_arr) else 0.25
    ece = compute_ece(y_true_arr, y_prob_arr)

    if len(val_video_scores) >= 3:
        preds = [v[0] for v in val_video_scores.values()]
        acts = [v[1] for v in val_video_scores.values()]
        tau_val, _ = kendalltau(preds, acts)
        kendall_val = 0.0 if np.isnan(tau_val) else float(tau_val)
    else:
        kendall_val = 0.0

    # Now train final model on ALL videos + pairs + gold A/B pairs
    final_ranker = PairwiseViralityRanker()
    fit_info = final_ranker.fit(videos, pairs, extra_ab_pairs=ab_results)
    saved_path = final_ranker.save(model_path or LATEST_MODEL_PATH)

    store.replace_false_positive_traps(traps)

    run_record = {
        "run_id": f"run_{uuid.uuid4().hex[:10]}",
        "n_videos": len(videos),
        "n_pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "pairwise_accuracy": round(pairwise_acc, 4),
        "kendall_tau": round(kendall_val, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "regret_r2": fit_info.get("regret_r2", 0.0),
        "feature_importance": final_ranker.feature_importances,
        "model_path": str(saved_path),
    }
    store.insert_model_run(run_record)
    return {
        **run_record,
        "backend": fit_info["backend"],
        "traps_logged": len(traps),
    }
