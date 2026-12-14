"""Controlled Scientific Ablations, Permutation Significance Test, and Sacred 5-Channel Locked Final Exam."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from yt_viral_sim.config import ABLATION_RESULTS_PATH, LOCKED_TEST_HANDLES, ensure_dirs
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.models.evaluator import compute_ece
from yt_viral_sim.models.heatmap_retention import CrowdHeatmapRetentionModel
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard


def _eval_lco_predictions(
    pairs_subset: list[dict[str, Any]],
    probs_dir: list[float],
) -> dict[str, Any]:
    """Compute directional accuracy, AUC, Brier, ECE, and Selective Confidence Curve."""
    if not pairs_subset:
        return {
            "n_pairs": 0,
            "micro_accuracy": 0.5,
            "macro_accuracy": 0.5,
            "auc_roc": 0.5,
            "brier_score": 0.25,
            "ece": 0.0,
            "acc_top_60_pct": 0.5,
            "acc_top_40_pct": 0.5,
            "high_conf_acc": 0.5,
            "high_conf_coverage": 0.0,
        }

    probs_arr = np.array(probs_dir, dtype=np.float64)
    # Mirrored symmetric labels for AUC, Brier, ECE
    y_sym = np.array([1] * len(probs_dir) + [0] * len(probs_dir), dtype=np.int32)
    p_sym = np.concatenate([probs_arr, 1.0 - probs_arr])

    correct = (probs_arr >= 0.5).astype(np.float64)
    micro_acc = float(np.mean(correct))

    by_ch: dict[str, list[float]] = defaultdict(list)
    for pair, corr in zip(pairs_subset, correct):
        by_ch[pair["channel_id"]].append(float(corr))
    macro_acc = float(np.mean([np.mean(v) for v in by_ch.values()])) if by_ch else micro_acc

    auc = float(roc_auc_score(y_sym, p_sym)) if len(np.unique(p_sym)) > 1 else 0.5
    brier = float(brier_score_loss(y_sym, p_sym))
    ece = compute_ece(y_sym, p_sym)

    margins = np.abs(probs_arr - 0.5)
    order = np.argsort(-margins)
    k60 = max(1, int(round(len(order) * 0.60)))
    k40 = max(1, int(round(len(order) * 0.40)))
    acc_top_60 = float(np.mean(correct[order[:k60]]))
    acc_top_40 = float(np.mean(correct[order[:k40]]))

    hc_mask = margins >= 0.14
    hc_cov = float(np.mean(hc_mask))
    hc_acc = float(np.mean(correct[hc_mask])) if np.any(hc_mask) else acc_top_40

    return {
        "n_pairs": len(pairs_subset),
        "micro_accuracy": round(micro_acc, 4),
        "macro_accuracy": round(macro_acc, 4),
        "auc_roc": round(auc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "acc_top_60_pct": round(acc_top_60, 4),
        "acc_top_40_pct": round(acc_top_40, 4),
        "high_conf_acc": round(hc_acc, 4),
        "high_conf_coverage": round(hc_cov, 4),
    }


def _run_dev_lco(
    dev_videos: list[dict[str, Any]],
    dev_pairs: list[dict[str, Any]],
    feature_groups: tuple[str, ...],
    objective_mode: str = "ensemble",
    use_nested_cv: bool = True,
    disable_onnx: bool = False,
    pair_filter_fn: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[float], dict[str, Any]]:
    """Run strict Leave-Channel-Out CV across dev channels only."""
    prev_flag = os.environ.get("YT_SIM_DISABLE_ONNX")
    if disable_onnx:
        os.environ["YT_SIM_DISABLE_ONNX"] = "1"
    else:
        os.environ.pop("YT_SIM_DISABLE_ONNX", None)

    try:
        video_map = {v["video_id"]: v for v in dev_videos}
        by_ch: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in dev_pairs:
            if pair_filter_fn is None or pair_filter_fn(p, video_map):
                by_ch[p["channel_id"]].append(p)

        eval_pairs: list[dict[str, Any]] = []
        eval_probs: list[float] = []
        per_channel: dict[str, dict[str, Any]] = {}

        for held_cid, ch_pairs in sorted(by_ch.items()):
            tr_v = [v for v in dev_videos if v["channel_id"] != held_cid]
            tr_p = [p for p in dev_pairs if p["channel_id"] != held_cid]
            if len(tr_v) < 4 or len(tr_p) < 2:
                continue
            ranker = PairwiseViralityRanker(feature_groups=feature_groups, objective_mode=objective_mode)
            ranker.fit(tr_v, tr_p, extra_ab_pairs=None, use_nested_cv=use_nested_cv)

            ch_probs: list[float] = []
            for p in ch_pairs:
                vp = video_map[p["pos_video_id"]]
                vn = video_map[p["neg_video_id"]]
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
                prob = ranker.predict_pair_prob(vec_p, vec_n)
                eval_pairs.append(p)
                eval_probs.append(prob)
                ch_probs.append(prob)

            ch_acc = float(np.mean(np.array(ch_probs) >= 0.5))
            per_channel[held_cid] = {"n_pairs": len(ch_pairs), "accuracy": round(ch_acc, 4)}

        summary = _eval_lco_predictions(eval_pairs, eval_probs)
        return summary, eval_pairs, eval_probs, per_channel
    finally:
        if prev_flag is None:
            os.environ.pop("YT_SIM_DISABLE_ONNX", None)
        else:
            os.environ["YT_SIM_DISABLE_ONNX"] = prev_flag


def _permutation_test(probs_dir: list[float], n_perms: int = 300) -> dict[str, Any]:
    """Randomly flip pair orientations to compute exact empirical p-value against chance."""
    if not probs_dir:
        return {"n_permutations": n_perms, "observed_acc": 0.5, "null_mean": 0.5, "p_value": 1.0}
    probs = np.array(probs_dir, dtype=np.float64)
    obs_acc = float(np.mean(probs >= 0.5))
    rng = np.random.default_rng(42)
    null_accs = []
    exceeds = 0
    for _ in range(n_perms):
        signs = rng.choice([-1.0, 1.0], size=len(probs))
        # Flipping label flips p -> 1 - p when sign == -1
        perm_p = np.where(signs > 0, probs, 1.0 - probs)
        acc = float(np.mean(perm_p >= 0.5))
        null_accs.append(acc)
        if acc >= obs_acc:
            exceeds += 1
    p_val = (exceeds + 1) / (n_perms + 1)
    return {
        "n_permutations": n_perms,
        "observed_acc": round(obs_acc, 4),
        "null_mean": round(float(np.mean(null_accs)), 4),
        "null_max": round(float(np.max(null_accs)), 4),
        "p_value": round(float(p_val), 5),
    }


def _evaluate_retention_before_after(
    videos: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare old lexical-only promise match vs new storytelling-aware semantic retention on real VTT hooks."""
    vmap = {v["video_id"]: v for v in videos}
    with_hooks = [
        p
        for p in pairs
        if len((vmap.get(p["pos_video_id"], {}).get("spoken_hook") or "").split()) >= 15
        and len((vmap.get(p["neg_video_id"], {}).get("spoken_hook") or "").split()) >= 15
    ]
    if not with_hooks:
        return {"pairs_tested": 0, "old_win_rate": None, "new_win_rate": None}

    # Pick up to 15 highest-margin pairs with distinct videos for clean evaluation
    with_hooks.sort(key=lambda x: x["log_margin"], reverse=True)
    sample_pairs = with_hooks[:15]

    old_wins = 0
    new_wins = 0
    prev_flag = os.environ.get("YT_SIM_DISABLE_ONNX")
    try:
        os.environ["YT_SIM_DISABLE_ONNX"] = "1"
        for p in sample_pairs:
            vp, vn = vmap[p["pos_video_id"]], vmap[p["neg_video_id"]]
            rv = simulate_retention_hazard(vp["title"], vp["spoken_hook"], vp["niche"], vp["format"])
            rn = simulate_retention_hazard(vn["title"], vn["spoken_hook"], vn["niche"], vn["format"])
            if rv["retention_30s_pct"] >= rn["retention_30s_pct"]:
                old_wins += 1

        os.environ.pop("YT_SIM_DISABLE_ONNX", None)
        for p in sample_pairs:
            vp, vn = vmap[p["pos_video_id"]], vmap[p["neg_video_id"]]
            rv = simulate_retention_hazard(vp["title"], vp["spoken_hook"], vp["niche"], vp["format"])
            rn = simulate_retention_hazard(vn["title"], vn["spoken_hook"], vn["niche"], vn["format"])
            if rv["retention_30s_pct"] >= rn["retention_30s_pct"]:
                new_wins += 1
    finally:
        if prev_flag is None:
            os.environ.pop("YT_SIM_DISABLE_ONNX", None)
        else:
            os.environ["YT_SIM_DISABLE_ONNX"] = prev_flag

    n = len(sample_pairs)
    return {
        "pairs_tested": n,
        "old_lexical_win_rate": round(old_wins / n, 4),
        "new_story_semantic_win_rate": round(new_wins / n, 4),
    }


def run_ablation_and_locked_exam(
    store: DuckDBStore,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Exp 0..5 on 10 Dev channels, Permutation Test, then 1-shot Final Exam on 5 Locked channels."""
    ensure_dirs()
    channels = store.get_channels()
    locked_handles_lower = {h.lower() for h, _, _ in LOCKED_TEST_HANDLES}
    locked_cids = {c["channel_id"] for c in channels if (c.get("handle") or "").lower() in locked_handles_lower}
    dev_cids = {c["channel_id"] for c in channels if c["channel_id"] not in locked_cids}
    assert dev_cids.isdisjoint(locked_cids), "Dev and Locked channels must never overlap!"

    all_videos = store.get_videos()
    dev_videos = [v for v in all_videos if v["channel_id"] in dev_cids]
    locked_videos = [v for v in all_videos if v["channel_id"] in locked_cids]

    # Build counterfactual pairs separately (fresh-day=0 for Exp 0, fresh-day=7 for Exp 1..6)
    all_pairs_raw = build_counterfactual_pairs(store, exclude_fresh_days=0)
    dev_pairs_raw = [p for p in all_pairs_raw if p["channel_id"] in dev_cids]

    all_pairs_clean = build_counterfactual_pairs(store, exclude_fresh_days=7)
    dev_pairs_clean = [p for p in all_pairs_clean if p["channel_id"] in dev_cids]
    locked_pairs_clean = [p for p in all_pairs_clean if p["channel_id"] in locked_cids]

    dev_map = {v["video_id"]: v for v in dev_videos}
    experiments: list[dict[str, Any]] = []

    # Exp 0: Old v0 Baseline (no ONNX, monotonic duration, raw labels, noisy context)
    s0, _, _, _ = _run_dev_lco(
        dev_videos,
        dev_pairs_raw,
        feature_groups=("cv_core", "text_core", "legacy_duration", "context"),
        objective_mode="bt_only",
        use_nested_cv=False,
        disable_onnx=True,
    )
    experiments.append({"id": "Exp 0", "name": "v0 Baseline (El Yapımı + Monoton Süre)", **s0})

    # Exp 1: Clean <7g Labels + Symmetric Inverted-U Duration + Pruned Core
    groups_1 = ("cv_compact", "text_compact", "duration_physics")
    s1, _, _, _ = _run_dev_lco(
        dev_videos,
        dev_pairs_clean,
        feature_groups=groups_1,
        objective_mode="bt_only",
        use_nested_cv=False,
        disable_onnx=True,
    )
    experiments.append({"id": "Exp 1", "name": "+ Etiket Hijyeni (<7g) & Ters-U Süre Fiziği", **s1})

    # Exp 2: + Real RapidOCR Thumbnail Text & Non-Redundant Info Gain
    groups_2 = ("cv_compact", "text_compact", "duration_physics", "ocr_visual")
    s2, _, _, _ = _run_dev_lco(
        dev_videos,
        dev_pairs_clean,
        feature_groups=groups_2,
        objective_mode="bt_only",
        use_nested_cv=False,
        disable_onnx=False,
    )
    experiments.append({"id": "Exp 2", "name": "+ RapidOCR Thumbnail Metin & Bilgi Kazancı", **s2})

    # Exp 3: + Zero-Leakage Pre-Upload Wikipedia TAM & Trend Spike
    groups_3 = ("cv_compact", "text_compact", "duration_physics", "ocr_visual", "external_demand")
    s3, _, _, _ = _run_dev_lco(
        dev_videos,
        dev_pairs_clean,
        feature_groups=groups_3,
        objective_mode="bt_only",
        use_nested_cv=False,
        disable_onnx=False,
    )
    experiments.append({"id": "Exp 3", "name": "+ Tarihsel Dış Talep (Wiki TAM & Trend)", **s3})

    # Exp 4: + Contrastive Multilingual MiniLM Semantics
    groups_4 = ("cv_compact", "text_compact", "duration_physics", "ocr_visual", "external_demand", "semantic_contrastive")
    s4, _, _, _ = _run_dev_lco(
        dev_videos,
        dev_pairs_clean,
        feature_groups=groups_4,
        objective_mode="bt_only",
        use_nested_cv=False,
        disable_onnx=False,
    )
    experiments.append({"id": "Exp 4", "name": "+ Kontrastif Çok Dilli MiniLM Semantiği", **s4})

    # Exp 5: Full v1 Pruned Multimodal + External Demand + Nested-CV Monotonic Ensemble
    s5, dev_eval_pairs, dev_eval_probs, dev_per_ch = _run_dev_lco(
        dev_videos,
        dev_pairs_clean,
        feature_groups=groups_4,
        objective_mode="ensemble",
        use_nested_cv=True,
        disable_onnx=False,
    )
    experiments.append({"id": "Exp 5", "name": "v1 Tam Sistem (Nested-CV Kalibre Ensemble)", **s5})

    # Select winning Dev configuration strictly from Dev LCO (Exp 1..5)
    cand_models = [
        ("Exp 1", groups_1, "bt_only", False, True, s1),
        ("Exp 2", groups_2, "bt_only", False, False, s2),
        ("Exp 3", groups_3, "bt_only", False, False, s3),
        ("Exp 4", groups_4, "bt_only", False, False, s4),
        ("Exp 5", groups_4, "ensemble", True, False, s5),
    ]
    winner_id, best_groups, winner_obj, winner_nested, winner_no_onnx, _ = max(
        cand_models, key=lambda x: 0.6 * x[5]["auc_roc"] + 0.4 * x[5]["micro_accuracy"] - 0.3 * x[5]["brier_score"]
    )
    if winner_id != "Exp 5":
        _, dev_eval_pairs, dev_eval_probs, dev_per_ch = _run_dev_lco(
            dev_videos,
            dev_pairs_clean,
            feature_groups=best_groups,
            objective_mode=winner_obj,
            use_nested_cv=winner_nested,
            disable_onnx=winner_no_onnx,
        )
    perm_res = _permutation_test(dev_eval_probs, n_perms=300)

    # --- EXP 6: THE SACRED 5-CHANNEL LOCKED FINAL EXAM (TOUCHED EXACTLY ONCE!) ---
    if winner_no_onnx:
        os.environ["YT_SIM_DISABLE_ONNX"] = "1"
    else:
        os.environ.pop("YT_SIM_DISABLE_ONNX", None)
    locked_summary: dict[str, Any] = {}
    if locked_videos and locked_pairs_clean:
        frozen_ranker = PairwiseViralityRanker(feature_groups=best_groups, objective_mode=winner_obj)
        frozen_ranker.fit(dev_videos, dev_pairs_clean, extra_ab_pairs=None, use_nested_cv=winner_nested)

        locked_map = {v["video_id"]: v for v in locked_videos}
        ch_meta = {c["channel_id"]: c for c in channels}
        l_probs: list[float] = []
        l_by_ch: dict[str, list[float]] = defaultdict(list)
        for p in locked_pairs_clean:
            vp, vn = locked_map[p["pos_video_id"]], locked_map[p["neg_video_id"]]
            vec_p, _ = frozen_ranker.pipeline.extract_vector(
                title=vp["title"], niche=vp["niche"], fmt=vp["format"],
                duration_s=float(vp.get("duration_s") or 600.0),
                image_path=vp.get("thumbnail_path") or None,
                video_id=vp["video_id"], channel_id=vp["channel_id"],
                precomputed_ocr={"ocr_text": vp.get("ocr_text", ""), "ocr_word_count": vp.get("ocr_word_count", 0), "ocr_area_ratio": vp.get("ocr_area_ratio", 0.0)},
                precomputed_demand={"ext_wiki_entity": vp.get("ext_wiki_entity", ""), "ext_wiki_log_tam": vp.get("ext_wiki_log_tam", 0.0), "ext_wiki_trend_spike": vp.get("ext_wiki_trend_spike", 0.0)},
            )
            vec_n, _ = frozen_ranker.pipeline.extract_vector(
                title=vn["title"], niche=vn["niche"], fmt=vn["format"],
                duration_s=float(vn.get("duration_s") or 600.0),
                image_path=vn.get("thumbnail_path") or None,
                video_id=vn["video_id"], channel_id=vn["channel_id"],
                precomputed_ocr={"ocr_text": vn.get("ocr_text", ""), "ocr_word_count": vn.get("ocr_word_count", 0), "ocr_area_ratio": vn.get("ocr_area_ratio", 0.0)},
                precomputed_demand={"ext_wiki_entity": vn.get("ext_wiki_entity", ""), "ext_wiki_log_tam": vn.get("ext_wiki_log_tam", 0.0), "ext_wiki_trend_spike": vn.get("ext_wiki_trend_spike", 0.0)},
            )
            prob = frozen_ranker.predict_pair_prob(vec_p, vec_n)
            l_probs.append(prob)
            l_by_ch[p["channel_id"]].append(prob)

        locked_eval = _eval_lco_predictions(locked_pairs_clean, l_probs)
        locked_per_ch = [
            {
                "channel_name": ch_meta.get(cid, {}).get("name", cid),
                "niche": ch_meta.get(cid, {}).get("niche", ""),
                "n_pairs": len(ps),
                "zero_shot_accuracy": round(float(np.mean(np.array(ps) >= 0.5)), 4),
            }
            for cid, ps in sorted(l_by_ch.items(), key=lambda x: len(x[1]), reverse=True)
        ]

        # Head-to-head real viral vs flop case studies on the 5 locked channels (2 per channel = 10 cases)
        by_locked_v = defaultdict(list)
        for v in locked_videos:
            by_locked_v[v["channel_id"]].append(v)
        locked_cases: list[dict[str, Any]] = []
        for cid, grp in by_locked_v.items():
            if len(grp) < 4:
                continue
            grp_s = sorted(grp, key=lambda x: float(x.get("outlier_score") or 1.0), reverse=True)
            for idx_pair in ((0, -1), (1, -2)):
                if len(grp_s) < 6 and idx_pair[0] == 1:
                    continue
                vv, ff = grp_s[idx_pair[0]], grp_s[idx_pair[1]]
                av = simulate_feed_arena(store, vv["title"], vv["niche"], vv["format"], float(vv.get("duration_s") or 600.0), vv.get("thumbnail_path") or None, ranker=frozen_ranker, include_heatmap=False)
                af = simulate_feed_arena(store, ff["title"], ff["niche"], ff["format"], float(ff.get("duration_s") or 600.0), ff.get("thumbnail_path") or None, ranker=frozen_ranker, include_heatmap=False)
                vp_vec, _ = frozen_ranker.pipeline.extract_vector(
                    vv["title"], vv["niche"], vv["format"], float(vv.get("duration_s") or 600.0),
                    vv.get("thumbnail_path") or None, video_id=vv["video_id"], channel_id=vv["channel_id"],
                    precomputed_ocr={"ocr_text": vv.get("ocr_text", ""), "ocr_word_count": vv.get("ocr_word_count", 0), "ocr_area_ratio": vv.get("ocr_area_ratio", 0.0)},
                    precomputed_demand={"ext_wiki_entity": vv.get("ext_wiki_entity", ""), "ext_wiki_log_tam": vv.get("ext_wiki_log_tam", 0.0), "ext_wiki_trend_spike": vv.get("ext_wiki_trend_spike", 0.0)},
                )
                fn_vec, _ = frozen_ranker.pipeline.extract_vector(
                    ff["title"], ff["niche"], ff["format"], float(ff.get("duration_s") or 600.0),
                    ff.get("thumbnail_path") or None, video_id=ff["video_id"], channel_id=ff["channel_id"],
                    precomputed_ocr={"ocr_text": ff.get("ocr_text", ""), "ocr_word_count": ff.get("ocr_word_count", 0), "ocr_area_ratio": ff.get("ocr_area_ratio", 0.0)},
                    precomputed_demand={"ext_wiki_entity": ff.get("ext_wiki_entity", ""), "ext_wiki_log_tam": ff.get("ext_wiki_log_tam", 0.0), "ext_wiki_trend_spike": ff.get("ext_wiki_trend_spike", 0.0)},
                )
                det = frozen_ranker.predict_pair_detail(vp_vec, fn_vec)
                locked_cases.append(
                    {
                        "channel_name": ch_meta.get(cid, {}).get("name", cid),
                        "niche": vv["niche"],
                        "viral_title": vv["title"],
                        "viral_views": int(vv["view_count"]),
                        "viral_outlier": float(vv["outlier_score"]),
                        "flop_title": ff["title"],
                        "flop_views": int(ff["view_count"]),
                        "flop_outlier": float(ff["outlier_score"]),
                        "prob_viral_wins": det["prob_a_beats_b"],
                        "confidence_tier": det["tier"],
                        "confidence_label_tr": det["label_tr"],
                        "correct": det["prob_a_beats_b"] >= 0.5,
                        "arena_win_v": av["win_rate_pct"],
                        "arena_win_f": af["win_rate_pct"],
                    }
                )

        locked_acc_cases = round(sum(1 for c in locked_cases if c["correct"]) / max(len(locked_cases), 1), 4)
        locked_summary = {
            "n_locked_channels": len(locked_cids),
            "n_locked_videos": len(locked_videos),
            "frozen_objective_from_dev": winner_obj,
            **locked_eval,
            "per_channel": locked_per_ch,
            "case_studies_accuracy": locked_acc_cases,
            "case_studies": locked_cases,
        }

    ret_ablation = _evaluate_retention_before_after(all_videos, all_pairs_clean)
    hm_loaded = CrowdHeatmapRetentionModel.load()
    heatmap_cv = hm_loaded.cv_metrics if hm_loaded is not None else {}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dev_dataset": {
            "n_channels": len(dev_cids),
            "n_videos": len(dev_videos),
            "n_pairs_raw": len(dev_pairs_raw),
            "n_pairs_clean": len(dev_pairs_clean),
        },
        "winning_dev_config": {"id": winner_id, "feature_groups": list(best_groups), "objective": winner_obj},
        "ablations": experiments,
        "permutation_test": perm_res,
        "retention_vtt_ablation": ret_ablation,
        "heatmap_retention_cv": heatmap_cv,
        "locked_final_exam": locked_summary,
    }

    target = Path(out_path) if out_path else ABLATION_RESULTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_ablation_results(path: Path | None = None) -> dict[str, Any] | None:
    target = Path(path) if path else ABLATION_RESULTS_PATH
    if target.exists():
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None
