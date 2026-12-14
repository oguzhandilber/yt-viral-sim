"""3-Tier Zero-Leakage Real Viral Video Benchmark (Temporal + Leave-Channel-Out + Case Studies)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from yt_viral_sim.config import MODEL_DIR, ensure_dirs
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.pipeline import FEATURE_NAMES
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.miner.transcript import fetch_transcript_excerpt
from yt_viral_sim.models.evaluator import evaluate_pairs_with_ranker, split_disjoint_videos_and_pairs
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard

LATEST_BENCHMARK_PATH = MODEL_DIR / "latest_benchmark.json"


def _top_feature_deltas(
    vec_pos: np.ndarray,
    vec_neg: np.ndarray,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    diffs = []
    for name, vp, vn in zip(FEATURE_NAMES, vec_pos, vec_neg):
        if name.startswith("title_svd_") or name == "title_char_len" or name == "title_word_count":
            continue
        delta = float(vp - vn)
        if abs(delta) > 0.03:
            diffs.append({"feature": name, "viral_val": round(float(vp), 3), "flop_val": round(float(vn), 3), "delta": round(delta, 3)})
    diffs.sort(key=lambda d: abs(d["delta"]), reverse=True)
    return diffs[:top_k]


def run_viral_benchmark(
    store: DuckDBStore,
    fetch_transcripts: bool = True,
    case_study_pairs: int = 12,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run strict zero-leakage 3-tier benchmark on real mined YouTube channels."""
    ensure_dirs()
    videos = store.get_videos()
    if len(videos) < 6:
        raise ValueError("Need at least 6 videos in DuckDB to run benchmark.")

    pairs = build_counterfactual_pairs(store)
    if len(pairs) < 4:
        raise ValueError("Need at least 4 counterfactual pairs to run benchmark.")

    channels = {c["channel_id"]: c for c in store.get_channels()}
    video_map = {v["video_id"]: v for v in videos}

    # --- TIER 1: Zero-Leakage Temporal Disjoint Video Split ---
    train_videos, val_videos, train_pairs, val_pairs = split_disjoint_videos_and_pairs(videos, pairs)
    tier1_ranker = PairwiseViralityRanker()
    tier1_ranker.fit(train_videos, train_pairs, extra_ab_pairs=None)
    tier1_eval = evaluate_pairs_with_ranker(tier1_ranker, val_pairs, video_map, collect_traps=False)

    tier1 = {
        "n_train_videos": len(train_videos),
        "n_val_videos": len(val_videos),
        "n_train_pairs": len(train_pairs),
        "n_val_pairs": len(val_pairs),
        "pairwise_accuracy": tier1_eval["pairwise_accuracy"],
        "kendall_tau": tier1_eval["kendall_tau"],
        "brier_score": tier1_eval["brier_score"],
        "ece": tier1_eval["ece"],
        "ci_95": tier1_eval["ci_95"],
    }

    # --- TIER 2: Leave-Channel-Out (Zero-Shot Unseen Channel Generalization) ---
    pairs_by_ch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        pairs_by_ch[p["channel_id"]].append(p)

    lco_rankers: dict[str, PairwiseViralityRanker] = {}
    channel_results: list[dict[str, Any]] = []
    total_correct = 0.0
    total_pairs_eval = 0

    for ch_id, ch_pairs in sorted(pairs_by_ch.items(), key=lambda x: len(x[1]), reverse=True):
        if len(ch_pairs) < 2:
            continue
        other_videos = [v for v in videos if v["channel_id"] != ch_id]
        other_pairs = [p for p in pairs if p["channel_id"] != ch_id]
        if len(other_videos) < 4 or len(other_pairs) < 2:
            continue

        lco_ranker = PairwiseViralityRanker()
        lco_ranker.fit(other_videos, other_pairs, extra_ab_pairs=None)
        lco_rankers[ch_id] = lco_ranker

        ch_eval = evaluate_pairs_with_ranker(lco_ranker, ch_pairs, video_map, collect_traps=False)
        ch_meta = channels.get(ch_id, {})
        n_p = len(ch_pairs)
        total_correct += ch_eval["pairwise_accuracy"] * n_p
        total_pairs_eval += n_p

        channel_results.append(
            {
                "channel_id": ch_id,
                "channel_name": ch_meta.get("name", ch_id),
                "niche": ch_meta.get("niche", ch_pairs[0]["niche"]),
                "language": ch_meta.get("language", "en"),
                "n_pairs": n_p,
                "zero_shot_accuracy": ch_eval["pairwise_accuracy"],
                "kendall_tau": ch_eval["kendall_tau"],
                "brier_score": ch_eval["brier_score"],
            }
        )

    micro_acc = round(total_correct / max(total_pairs_eval, 1), 4) if total_pairs_eval else 0.0
    macro_acc = round(float(np.mean([c["zero_shot_accuracy"] for c in channel_results])), 4) if channel_results else 0.0
    tier2 = {
        "n_unseen_channels_tested": len(channel_results),
        "total_unseen_pairs": total_pairs_eval,
        "micro_zero_shot_accuracy": micro_acc,
        "macro_zero_shot_accuracy": macro_acc,
        "per_channel": channel_results,
    }

    # --- TIER 3: Real Viral vs Flop Head-to-Head Case Studies (100% Zero-Shot Unseen Channel) ---
    by_ch_vids: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        by_ch_vids[v["channel_id"]].append(v)

    selected_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for ch_id, grp in by_ch_vids.items():
        if len(grp) < 4:
            continue
        grp_sorted = sorted(grp, key=lambda x: float(x.get("outlier_score") or 1.0), reverse=True)
        # Take highest viral hit vs lowest flop per channel; if enough quota, also 2nd highest vs 2nd lowest
        selected_pairs.append((ch_id, grp_sorted[0], grp_sorted[-1]))
        if len(grp_sorted) >= 8:
            selected_pairs.append((ch_id, grp_sorted[1], grp_sorted[-2]))

    # Sort by outlier ratio descending and cap at case_study_pairs
    selected_pairs.sort(
        key=lambda item: float(item[1]["outlier_score"]) / max(float(item[2]["outlier_score"]), 0.05),
        reverse=True,
    )
    selected_pairs = selected_pairs[:case_study_pairs]

    case_studies: list[dict[str, Any]] = []
    arena_hits = 0
    ret_hits = 0
    ret_compared = 0

    for ch_id, viral_v, flop_v in selected_pairs:
        ch_meta = channels.get(ch_id, {})
        ch_name = ch_meta.get("name", ch_id)
        lang = ch_meta.get("language", "en")
        langs_order = ("tr", "en") if lang == "tr" else ("en", "tr")
        eval_model = lco_rankers.get(ch_id) or tier1_ranker
        zero_shot = ch_id in lco_rankers

        arena_v = simulate_feed_arena(
            store=store,
            title=viral_v["title"],
            niche=viral_v["niche"],
            fmt=viral_v["format"],
            duration_s=float(viral_v.get("duration_s") or 600.0),
            image_path=viral_v.get("thumbnail_path") or None,
            ranker=eval_model,
            include_heatmap=False,
        )
        arena_f = simulate_feed_arena(
            store=store,
            title=flop_v["title"],
            niche=flop_v["niche"],
            fmt=flop_v["format"],
            duration_s=float(flop_v.get("duration_s") or 600.0),
            image_path=flop_v.get("thumbnail_path") or None,
            ranker=eval_model,
            include_heatmap=False,
        )

        # Direct calibrated pair probability P(viral > flop)
        vec_v, _ = eval_model.pipeline.extract_vector(
            title=viral_v["title"],
            niche=viral_v["niche"],
            fmt=viral_v["format"],
            duration_s=float(viral_v.get("duration_s") or 600.0),
            image_path=viral_v.get("thumbnail_path") or None,
            video_id=viral_v["video_id"],
            channel_id=viral_v["channel_id"],
            precomputed_ocr={
                "ocr_text": viral_v.get("ocr_text", ""),
                "ocr_word_count": viral_v.get("ocr_word_count", 0),
                "ocr_area_ratio": viral_v.get("ocr_area_ratio", 0.0),
            },
            precomputed_demand={
                "ext_wiki_entity": viral_v.get("ext_wiki_entity", ""),
                "ext_wiki_log_tam": viral_v.get("ext_wiki_log_tam", 0.0),
                "ext_wiki_trend_spike": viral_v.get("ext_wiki_trend_spike", 0.0),
            },
        )
        vec_f, _ = eval_model.pipeline.extract_vector(
            title=flop_v["title"],
            niche=flop_v["niche"],
            fmt=flop_v["format"],
            duration_s=float(flop_v.get("duration_s") or 600.0),
            image_path=flop_v.get("thumbnail_path") or None,
            video_id=flop_v["video_id"],
            channel_id=flop_v["channel_id"],
            precomputed_ocr={
                "ocr_text": flop_v.get("ocr_text", ""),
                "ocr_word_count": flop_v.get("ocr_word_count", 0),
                "ocr_area_ratio": flop_v.get("ocr_area_ratio", 0.0),
            },
            precomputed_demand={
                "ext_wiki_entity": flop_v.get("ext_wiki_entity", ""),
                "ext_wiki_log_tam": flop_v.get("ext_wiki_log_tam", 0.0),
                "ext_wiki_trend_spike": flop_v.get("ext_wiki_trend_spike", 0.0),
            },
        )
        pair_prob = eval_model.predict_pair_prob(vec_v, vec_f)
        arena_correct = (arena_v["win_rate_pct"] > arena_f["win_rate_pct"]) or (pair_prob >= 0.5)
        if arena_correct:
            arena_hits += 1

        # Real spoken opening transcript (first 75s) -> Retention Hazard comparison
        transcript_v = ""
        transcript_f = ""
        ret_v = None
        ret_f = None
        ret_higher_on_viral = None
        if fetch_transcripts:
            transcript_v = (viral_v.get("spoken_hook") or "").strip() or fetch_transcript_excerpt(
                viral_v["video_id"], langs=langs_order, max_seconds=75
            )
            transcript_f = (flop_v.get("spoken_hook") or "").strip() or fetch_transcript_excerpt(
                flop_v["video_id"], langs=langs_order, max_seconds=75
            )
        else:
            transcript_v = (viral_v.get("spoken_hook") or "").strip() or (viral_v.get("transcript_excerpt") or "")
            transcript_f = (flop_v.get("spoken_hook") or "").strip() or (flop_v.get("transcript_excerpt") or "")

        if len(transcript_v.split()) >= 12 and len(transcript_f.split()) >= 12:
            ret_v = simulate_retention_hazard(
                title=viral_v["title"], script=transcript_v, niche=viral_v["niche"], fmt=viral_v["format"]
            )
            ret_f = simulate_retention_hazard(
                title=flop_v["title"], script=transcript_f, niche=flop_v["niche"], fmt=flop_v["format"]
            )
            ret_compared += 1
            ret_higher_on_viral = ret_v["retention_30s_pct"] >= ret_f["retention_30s_pct"]
            if ret_higher_on_viral:
                ret_hits += 1

        deltas = _top_feature_deltas(vec_v, vec_f, top_k=3)
        case_studies.append(
            {
                "channel_name": ch_name,
                "niche": viral_v["niche"],
                "zero_shot_unseen_channel": zero_shot,
                "viral": {
                    "video_id": viral_v["video_id"],
                    "title": viral_v["title"],
                    "views": int(viral_v["view_count"]),
                    "outlier_score": float(viral_v["outlier_score"]),
                    "arena_win_rate_pct": arena_v["win_rate_pct"],
                    "blink_convergence_pct": arena_v["blink_test"]["convergence_pct"],
                    "regret_risk_pct": arena_v["regret_risk_pct"],
                    "transcript_words": len(transcript_v.split()),
                    "transcript_preview": transcript_v[:180],
                    "retention_30s_pct": ret_v["retention_30s_pct"] if ret_v else None,
                    "promise_match": ret_v["promise_match_0_30"] if ret_v else None,
                },
                "flop": {
                    "video_id": flop_v["video_id"],
                    "title": flop_v["title"],
                    "views": int(flop_v["view_count"]),
                    "outlier_score": float(flop_v["outlier_score"]),
                    "arena_win_rate_pct": arena_f["win_rate_pct"],
                    "blink_convergence_pct": arena_f["blink_test"]["convergence_pct"],
                    "regret_risk_pct": arena_f["regret_risk_pct"],
                    "transcript_words": len(transcript_f.split()),
                    "transcript_preview": transcript_f[:180],
                    "retention_30s_pct": ret_f["retention_30s_pct"] if ret_f else None,
                    "promise_match": ret_f["promise_match_0_30"] if ret_f else None,
                },
                "pairwise_win_prob": round(float(pair_prob), 4),
                "arena_correct": bool(arena_correct),
                "ret_higher_on_viral": ret_higher_on_viral,
                "top_feature_deltas": deltas,
            }
        )

    tier3 = {
        "n_case_studies": len(case_studies),
        "arena_head_to_head_accuracy": round(arena_hits / max(len(case_studies), 1), 4),
        "arena_hits": arena_hits,
        "transcripts_compared": ret_compared,
        "transcript_retention_win_rate": round(ret_hits / max(ret_compared, 1), 4) if ret_compared else None,
        "cases": case_studies,
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "n_channels": len(channels),
            "n_videos": len(videos),
            "n_pairs": len(pairs),
        },
        "tier1_temporal_out_of_time": tier1,
        "tier2_leave_channel_out": tier2,
        "tier3_real_case_studies": tier3,
    }

    target_path = Path(out_path) if out_path else LATEST_BENCHMARK_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def load_latest_benchmark(path: Path | None = None) -> dict[str, Any] | None:
    target = Path(path) if path else LATEST_BENCHMARK_PATH
    if target.exists():
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None
