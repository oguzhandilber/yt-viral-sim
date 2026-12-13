"""RPM x Virality Pareto Frontier & Cross-Niche Viral DNA Transfer."""

from __future__ import annotations

from typing import Any

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.text_nlp import extract_text_features


def compute_pareto_frontier(channels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Net Channel Value and mark Pareto-optimal (RPM x Virality) channels."""
    enriched: list[dict[str, Any]] = []
    for ch in channels:
        pubs = max(1, int(ch.get("videos_published") or 1))
        win_prob = float(ch.get("alpha_wins") or 1.0) / max(float(ch.get("alpha_wins") or 1.0) + float(ch.get("beta_losses") or 1.0), 1.0)
        # Expected views per video proxy from CTR/Retention or Shorts Viewed Rate
        if ch.get("format") == "shorts":
            est_views = 18000.0 + 95000.0 * max(0.0, float(ch.get("avg_viewed_rate") or 0.5) - 0.45)
        else:
            est_views = 8000.0 + 140000.0 * win_prob * max(0.3, float(ch.get("avg_retention_30s") or 0.45))

        total_erpm = float(ch.get("avg_rpm_usd") or 0.0) + float(ch.get("sponsor_erpm_usd") or 0.0)
        prod_cost = float(ch.get("prod_cost_usd") or 0.0)
        net_per_video = (est_views / 1000.0) * total_erpm - prod_cost
        roi_pct = ((net_per_video / max(prod_cost, 1.0)) * 100.0) if prod_cost > 0 else 0.0

        enriched.append(
            {
                "channel_key": ch["channel_key"],
                "name": ch["name"],
                "niche": ch["niche"],
                "format": ch.get("format", "long_form"),
                "role": ch.get("role", "asset"),
                "est_views_per_video": int(est_views),
                "total_erpm_usd": round(total_erpm, 2),
                "prod_cost_usd": round(prod_cost, 2),
                "net_value_per_video_usd": round(net_per_video, 2),
                "roi_pct": round(roi_pct, 1),
                "is_pareto": False,
            }
        )

    # Mark non-dominated points on (est_views_per_video, total_erpm_usd)
    for i, a in enumerate(enriched):
        dominated = False
        for j, b in enumerate(enriched):
            if i == j:
                continue
            if (
                b["est_views_per_video"] >= a["est_views_per_video"]
                and b["total_erpm_usd"] >= a["total_erpm_usd"]
                and (b["est_views_per_video"] > a["est_views_per_video"] or b["total_erpm_usd"] > a["total_erpm_usd"])
            ):
                dominated = True
                break
        a["is_pareto"] = not dominated

    return sorted(enriched, key=lambda x: x["net_value_per_video_usd"], reverse=True)


def extract_viral_dna_transfer(
    store: DuckDBStore,
    source_niche: str | None = None,
    target_niche: str = "business_finance",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Abstract structural DNA from top outlier videos and emit cross-niche transfer blueprints."""
    vids = store.get_videos(niche=source_niche, limit=40) if source_niche else store.get_videos(limit=50)
    outliers = [v for v in vids if float(v.get("outlier_score") or 1.0) >= 1.5][:limit]
    if not outliers:
        outliers = vids[:limit]

    blueprints: list[dict[str, Any]] = []
    for v in outliers:
        feats = extract_text_features(v["title"])
        patterns = []
        if feats["title_contradiction_score"] >= 0.4:
            patterns.append("Karşıt Tez / Mit Yıkımı")
        if feats["title_curiosity_gap_score"] >= 0.35:
            patterns.append("Açık Merak Boşluğu")
        if feats["title_specificity_score"] >= 0.4:
            patterns.append("Sayısal Somutluk ($, %, gün)")
        if feats["title_urgency_negative_score"] >= 0.4:
            patterns.append("Kayıp / Risk Uyarısı")
        if not patterns:
            patterns.append("Anlatısal Vaka Merakı")

        blueprints.append(
            {
                "source_video_id": v["video_id"],
                "source_niche": v["niche"],
                "source_title": v["title"],
                "outlier_score": v["outlier_score"],
                "extracted_dna": patterns,
                "target_niche": target_niche,
                "transfer_template": (
                    f"[{target_niche}] için '{' + '.join(patterns)}' yapısını uyarla: "
                    f"İlk 15sn'de yüksek-RPM vaka verisi sun, 45–60 karakterlik merak boşluğu kur."
                ),
            }
        )
    return blueprints
