"""Within-channel outlier normalization and counterfactual pair construction."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from statistics import median
from typing import Any

from yt_viral_sim.db.store import DuckDBStore


def _parse_date(date_str: str | None) -> datetime:
    if date_str and len(date_str) == 8:
        try:
            return datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            pass
    return datetime(2025, 1, 1)


def compute_channel_outliers(store: DuckDBStore) -> dict[str, Any]:
    """Compute per-(channel, format) median views and normalize each video's outlier score."""
    videos = store.get_videos()
    if not videos:
        return {"videos_updated": 0, "channels": 0}

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        grouped[(v["channel_id"], v["format"])].append(v)

    updates: list[tuple[float, str]] = []
    channel_medians: dict[str, float] = {}

    for (cid, _fmt), grp in grouped.items():
        # Use up to 30 most recent videos for channel baseline median
        grp_sorted = sorted(grp, key=lambda x: x.get("upload_date") or "", reverse=True)[:30]
        views_list = [max(int(x.get("view_count") or 0), 1) for x in grp_sorted]
        med = float(median(views_list))
        channel_medians[cid] = max(channel_medians.get(cid, 0.0), med)
        for v in grp:
            score = round(max(int(v.get("view_count") or 0), 1) / max(med, 1.0), 4)
            v["outlier_score"] = score
            updates.append((score, v["video_id"]))

    store.update_video_outliers(updates, channel_medians)
    return {"videos_updated": len(updates), "channels": len(channel_medians)}


def build_counterfactual_pairs(
    store: DuckDBStore,
    pos_threshold: float = 1.5,
    neg_threshold: float = 0.85,
    max_days_apart: int = 240,
    min_ratio: float = 1.65,
    exclude_fresh_days: int = 7,
) -> list[dict[str, Any]]:
    """Build strictly within-channel, same-format counterfactual pairs with fresh-video label hygiene."""
    compute_channel_outliers(store)
    videos = store.get_videos()
    now_dt = datetime.now()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        grouped[(v["channel_id"], v["format"])].append(v)

    pairs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for (cid, fmt), grp in grouped.items():
        if len(grp) < 2:
            continue

        # Exclude ultra-fresh (<7d) videos from being falsely labeled as flops before browse tail finishes
        def _is_mature_for_neg(v: dict[str, Any]) -> bool:
            if exclude_fresh_days <= 0 or not v.get("upload_date"):
                return True
            age_d = (now_dt - _parse_date(v.get("upload_date"))).days
            return age_d >= exclude_fresh_days

        positives = [v for v in grp if float(v["outlier_score"]) >= pos_threshold]
        negatives = [v for v in grp if float(v["outlier_score"]) <= neg_threshold and _is_mature_for_neg(v)]

        # Quantile fallback if a channel has tight variance
        if not positives or not negatives:
            by_score = sorted(grp, key=lambda x: float(x["outlier_score"]))
            k = max(1, len(by_score) // 3)
            negatives = [v for v in by_score[:k] if _is_mature_for_neg(v)] or by_score[:k]
            positives = by_score[-k:]

        for pos in positives:
            pos_dt = _parse_date(pos.get("upload_date"))
            pos_score = max(float(pos["outlier_score"]), 1e-4)
            for neg in negatives:
                if pos["video_id"] == neg["video_id"]:
                    continue
                neg_score = max(float(neg["outlier_score"]), 1e-4)
                ratio = pos_score / neg_score
                if ratio < min_ratio:
                    continue
                neg_dt = _parse_date(neg.get("upload_date"))
                days_apart = abs((pos_dt - neg_dt).days)
                if days_apart > max_days_apart:
                    continue
                pid = f"{pos['video_id']}__{neg['video_id']}"
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                max_date = max(pos.get("upload_date") or "", neg.get("upload_date") or "")
                pairs.append(
                    {
                        "pair_id": pid,
                        "channel_id": cid,
                        "niche": pos.get("niche") or "general",
                        "format": fmt,
                        "pos_video_id": pos["video_id"],
                        "neg_video_id": neg["video_id"],
                        "pos_outlier": round(pos_score, 4),
                        "neg_outlier": round(neg_score, 4),
                        "log_margin": round(math.log(ratio), 4),
                        "days_apart": days_apart,
                        "max_upload_date": max_date,
                    }
                )

    store.replace_pairs(pairs)
    return pairs
