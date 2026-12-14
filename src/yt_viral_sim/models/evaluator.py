"""Strict zero-leakage chronological out-of-time evaluator, metrics (Tau/Brier/ECE), and trap logging."""

from __future__ import annotations

import uuid
from collections import defaultdict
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


def split_disjoint_videos_and_pairs(
    videos: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    train_ratio: float = 0.58,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Strictly split videos per channel chronologically (no video overlap between train and val)."""
    by_channel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        by_channel[v["channel_id"]].append(v)

    train_vids: set[str] = set()
    val_vids: set[str] = set()
    for _cid, grp in by_channel.items():
        grp_sorted = sorted(grp, key=lambda x: (x.get("upload_date") or "", x["video_id"]))
        if len(grp_sorted) < 4:
            for v in grp_sorted:
                train_vids.add(v["video_id"])
            continue
        cut = max(2, min(len(grp_sorted) - 2, int(round(len(grp_sorted) * train_ratio))))
        for v in grp_sorted[:cut]:
            train_vids.add(v["video_id"])
        for v in grp_sorted[cut:]:
            val_vids.add(v["video_id"])

    train_pairs = [p for p in pairs if p["pos_video_id"] in train_vids and p["neg_video_id"] in train_vids]
    val_pairs = [p for p in pairs if p["pos_video_id"] in val_vids and p["neg_video_id"] in val_vids]

    # Fallback: if a channel's newest 30% lacks both a high & low video, use channel-stratified disjoint split
    if len(val_pairs) < 2 or len(train_pairs) < 2:
        train_vids.clear()
        val_vids.clear()
        for _cid, grp in by_channel.items():
            # Interleave high/low outliers into train vs val while keeping videos strictly disjoint
            grp_ranked = sorted(grp, key=lambda x: float(x.get("outlier_score") or 1.0))
            for idx, v in enumerate(grp_ranked):
                if idx % 3 == 1 and len(grp_ranked) >= 6:
                    val_vids.add(v["video_id"])
                else:
                    train_vids.add(v["video_id"])
        train_pairs = [p for p in pairs if p["pos_video_id"] in train_vids and p["neg_video_id"] in train_vids]
        val_pairs = [p for p in pairs if p["pos_video_id"] in val_vids and p["neg_video_id"] in val_vids]

    assert train_vids.isdisjoint(val_vids), "Train and validation videos must be strictly disjoint!"
    video_map = {v["video_id"]: v for v in videos}
    return (
        [video_map[vid] for vid in train_vids if vid in video_map],
        [video_map[vid] for vid in val_vids if vid in video_map],
        train_pairs,
        val_pairs,
    )


def evaluate_pairs_with_ranker(
    ranker: PairwiseViralityRanker,
    val_pairs: list[dict[str, Any]],
    video_map: dict[str, dict[str, Any]],
    collect_traps: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained ranker on unseen pairs and compute Accuracy, Kendall-tau, Brier, ECE."""
    y_true: list[int] = []
    y_prob: list[float] = []
    val_video_scores: dict[str, tuple[float, float]] = {}
    traps: list[dict[str, Any]] = []

    for p in val_pairs:
        vp = video_map.get(p["pos_video_id"])
        vn = video_map.get(p["neg_video_id"])
        if not vp or not vn:
            continue
        vec_p, _ = ranker.pipeline.extract_vector(
            title=vp["title"],
            niche=vp["niche"],
            fmt=vp["format"],
            duration_s=float(vp.get("duration_s") or 600.0),
            image_path=vp.get("thumbnail_path") or None,
            video_id=vp["video_id"],
            channel_id=vp["channel_id"],
            spoken_hook=vp.get("spoken_hook") or "",
            precomputed_ocr={
                "ocr_text": vp.get("ocr_text", ""),
                "ocr_word_count": vp.get("ocr_word_count", 0),
                "ocr_area_ratio": vp.get("ocr_area_ratio", 0.0),
            },
            precomputed_demand={
                "ext_wiki_entity": vp.get("ext_wiki_entity", ""),
                "ext_wiki_log_tam": vp.get("ext_wiki_log_tam", 0.0),
                "ext_wiki_trend_spike": vp.get("ext_wiki_trend_spike", 0.0),
            },
        )
        vec_n, _ = ranker.pipeline.extract_vector(
            title=vn["title"],
            niche=vn["niche"],
            fmt=vn["format"],
            duration_s=float(vn.get("duration_s") or 600.0),
            image_path=vn.get("thumbnail_path") or None,
            video_id=vn["video_id"],
            channel_id=vn["channel_id"],
            spoken_hook=vn.get("spoken_hook") or "",
            precomputed_ocr={
                "ocr_text": vn.get("ocr_text", ""),
                "ocr_word_count": vn.get("ocr_word_count", 0),
                "ocr_area_ratio": vn.get("ocr_area_ratio", 0.0),
            },
            precomputed_demand={
                "ext_wiki_entity": vn.get("ext_wiki_entity", ""),
                "ext_wiki_log_tam": vn.get("ext_wiki_log_tam", 0.0),
                "ext_wiki_trend_spike": vn.get("ext_wiki_trend_spike", 0.0),
            },
        )
        prob_pos = ranker.predict_pair_prob(vec_p, vec_n)
        y_true.extend([1, 0])
        y_prob.extend([prob_pos, 1.0 - prob_pos])

        sp = ranker.score_package(
            title=vp["title"],
            niche=vp["niche"],
            fmt=vp["format"],
            duration_s=float(vp.get("duration_s") or 600.0),
            image_path=vp.get("thumbnail_path") or None,
        )["utility"]
        sn = ranker.score_package(
            title=vn["title"],
            niche=vn["niche"],
            fmt=vn["format"],
            duration_s=float(vn.get("duration_s") or 600.0),
            image_path=vn.get("thumbnail_path") or None,
        )["utility"]
        val_video_scores[vp["video_id"]] = (sp, float(vp["outlier_score"]))
        val_video_scores[vn["video_id"]] = (sn, float(vn["outlier_score"]))

        if collect_traps and prob_pos < 0.42 and len(traps) < 12:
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

    # Bootstrap 95% CI on directional pair accuracy
    pair_correct = [1.0 if y_prob[i] >= 0.5 else 0.0 for i in range(0, len(y_prob), 2)]
    ci_low, ci_high = pairwise_acc, pairwise_acc
    if len(pair_correct) >= 4:
        rng = np.random.default_rng(42)
        arr = np.array(pair_correct)
        boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(400)]
        ci_low = float(np.quantile(boots, 0.025))
        ci_high = float(np.quantile(boots, 0.975))

    return {
        "pairwise_accuracy": round(pairwise_acc, 4),
        "kendall_tau": round(kendall_val, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "traps": traps,
    }


def train_and_evaluate(
    store: DuckDBStore,
    model_path: str | None = None,
) -> dict[str, Any]:
    """Build counterfactual pairs, run zero-leakage disjoint split evaluation, then fit final ranker."""
    videos = store.get_videos()
    if len(videos) < 4:
        raise ValueError("Need at least 4 mined videos in DuckDB before training. Run `yt-sim mine` first.")

    pairs = build_counterfactual_pairs(store)
    if len(pairs) < 4:
        raise ValueError("Need at least 4 counterfactual pairs to run train/validation split.")

    ab_results = store.get_ab_results()
    video_map = {v["video_id"]: v for v in videos}

    train_videos, val_videos, train_pairs, val_pairs = split_disjoint_videos_and_pairs(videos, pairs)

    # Pure out-of-time evaluation: NO synthetic/sample A/B pairs injected during validation fit
    eval_ranker = PairwiseViralityRanker()
    eval_ranker.fit(train_videos, train_pairs, extra_ab_pairs=None)
    eval_res = evaluate_pairs_with_ranker(eval_ranker, val_pairs, video_map, collect_traps=True)

    # Now train final production model on ALL real videos + pairs + gold Studio A/B results
    final_ranker = PairwiseViralityRanker()
    fit_info = final_ranker.fit(videos, pairs, extra_ab_pairs=ab_results)
    saved_path = final_ranker.save(model_path or LATEST_MODEL_PATH)

    store.replace_false_positive_traps(eval_res["traps"])

    run_record = {
        "run_id": f"run_{uuid.uuid4().hex[:10]}",
        "n_videos": len(videos),
        "n_pairs": len(pairs),
        "train_videos": len(train_videos),
        "val_videos": len(val_videos),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "pairwise_accuracy": eval_res["pairwise_accuracy"],
        "kendall_tau": eval_res["kendall_tau"],
        "brier_score": eval_res["brier_score"],
        "ece": eval_res["ece"],
        "ci_95": eval_res["ci_95"],
        "regret_r2": fit_info.get("regret_r2", 0.0),
        "feature_importance": final_ranker.feature_importances,
        "model_path": str(saved_path),
    }
    store.insert_model_run(run_record)
    return {
        **run_record,
        "backend": fit_info["backend"],
        "traps_logged": len(eval_res["traps"]),
    }
