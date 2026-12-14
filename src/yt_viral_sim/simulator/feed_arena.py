"""Feed-Context Arena: 400ms saccade competition + 200ms mobile blink-saliency gate + Latin-square grid."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.external_demand import ExternalDemandClient
from yt_viral_sim.features.thumbnail_cv import render_saliency_overlay_b64
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker
from yt_viral_sim.simulator.personas import get_calibrated_personas


def _select_competitors(store: DuckDBStore, niche: str, fmt: str, count: int = 11) -> list[dict[str, Any]]:
    """Select real niche competitors (high-performing & typical mix) from DuckDB."""
    niche_vids = store.get_videos(niche=niche, fmt=fmt, limit=40)
    if len(niche_vids) < count:
        # Broaden across formats or all niches if niche is sparse
        niche_vids = store.get_videos(niche=niche, limit=40)
    if len(niche_vids) < count:
        niche_vids = store.get_videos(limit=50)

    if not niche_vids:
        return []

    # Sample evenly across outlier spectrum so feed resembles real YouTube Home grid
    niche_vids_sorted = sorted(niche_vids, key=lambda x: float(x.get("outlier_score") or 1.0), reverse=True)
    if len(niche_vids_sorted) <= count:
        return niche_vids_sorted
    indices = np.linspace(0, len(niche_vids_sorted) - 1, count, dtype=int)
    return [niche_vids_sorted[int(i)] for i in indices]


def _saccade_salience(feats: dict[str, float]) -> float:
    """Phase 1 (0-250ms pre-attentive saccade) visual pop score."""
    return (
        0.26 * feats.get("thumb_rms_contrast", 0.3)
        + 0.22 * feats.get("thumb_center_surround_delta", 0.3)
        + 0.24 * feats.get("thumb_blink_convergence", 0.4)
        + 0.14 * feats.get("ctx_visual_novelty", 0.4)
        + 0.14 * feats.get("thumb_saturation_pop", 0.2)
    )


def _persona_utility(
    base_utility: float,
    feats: dict[str, float],
    persona_id: str,
    novelty_pref: float,
    alpha_skepticism: float,
) -> float:
    u = base_utility + novelty_pref * 0.35 * (feats.get("ctx_visual_novelty", 0.5) - 0.5)
    overkill = feats.get("title_clickbait_overkill", 0.0)
    specificity = feats.get("title_specificity_score", 0.0)

    if persona_id == "niche_expert":
        u += 0.45 * specificity - 0.70 * overkill
    elif persona_id == "late_night_scroller":
        u += 0.50 * feats.get("thumb_blink_convergence", 0.5) + 0.35 * feats.get("title_curiosity_gap_score", 0.3)
    elif persona_id == "skeptical_nonsub":
        u += 0.35 * specificity - 0.65 * overkill * alpha_skepticism
    elif persona_id == "binge_watcher":
        u += 0.25 * feats.get("title_optimal_len_score", 0.5)
    return float(u)


def simulate_feed_arena(
    store: DuckDBStore,
    title: str,
    niche: str = "tech_ai",
    fmt: str = "long_form",
    duration_s: float = 600.0,
    image_path: str | None = None,
    image_bytes: bytes | None = None,
    ranker: PairwiseViralityRanker | None = None,
    include_heatmap: bool = True,
) -> dict[str, Any]:
    """Run 400ms Feed-Context Arena against 11 real competitors across Latin-square positions."""
    active_ranker = ranker or PairwiseViralityRanker.load() or PairwiseViralityRanker()
    personas, cal = get_calibrated_personas(niche=niche)
    competitors = _select_competitors(store, niche=niche, fmt=fmt, count=11)

    cand_scored = active_ranker.score_package(
        title=title,
        niche=niche,
        fmt=fmt,
        duration_s=duration_s,
        image_path=image_path,
        image_bytes=image_bytes,
        live_external_demand=include_heatmap,
    )
    cand_feats = cand_scored["diagnostics"]["features"]
    cand_saccade = _saccade_salience(cand_feats)

    comp_scored_list = []
    for comp in competitors:
        sc = active_ranker.score_package(
            title=comp["title"],
            niche=comp.get("niche") or niche,
            fmt=comp.get("format") or fmt,
            duration_s=float(comp.get("duration_s") or 600.0),
            image_path=comp.get("thumbnail_path") or None,
            precomputed_ocr={
                "ocr_text": comp.get("ocr_text", ""),
                "ocr_word_count": comp.get("ocr_word_count", 0),
                "ocr_area_ratio": comp.get("ocr_area_ratio", 0.0),
            },
            precomputed_demand={
                "ext_wiki_entity": comp.get("ext_wiki_entity", ""),
                "ext_wiki_log_tam": comp.get("ext_wiki_log_tam", 0.0),
                "ext_wiki_trend_spike": comp.get("ext_wiki_trend_spike", 0.0),
            },
        )
        comp_feats = sc["diagnostics"]["features"]
        comp_scored_list.append(
            {
                "video_id": comp["video_id"],
                "title": comp["title"],
                "outlier_score": float(comp.get("outlier_score") or 1.0),
                "view_count": int(comp.get("view_count") or 0),
                "thumbnail_url": comp.get("thumbnail_url") or "",
                "thumbnail_path": comp.get("thumbnail_path") or "",
                "utility": sc["utility"],
                "saccade": _saccade_salience(comp_feats),
                "features": comp_feats,
            }
        )

    # Phase 1: Pre-attentive saccade rank inside the 12-card grid (0-250ms)
    all_saccades = [cand_saccade] + [c["saccade"] for c in comp_scored_list]
    saccade_rank = 1 + sum(1 for s in all_saccades[1:] if s > cand_saccade)
    # Probability candidate lands inside top-3 foveal attention slots with slight position noise across 12 Latin-square grids
    position_biases = np.linspace(0.14, -0.10, 12)
    foveal_capture_hits = 0
    for pos_b in position_biases:
        noisy_cand_sac = cand_saccade + float(pos_b)
        rank_here = 1 + sum(1 for c in comp_scored_list if c["saccade"] > noisy_cand_sac)
        if rank_here <= 4:
            foveal_capture_hits += 1
    foveal_capture_prob = round(foveal_capture_hits / 12.0, 4)

    # Phase 2: 250-400ms Competitive Softmax per persona across Latin-square grids
    persona_results: list[dict[str, Any]] = []
    weighted_click_prob = 0.0
    weighted_win_vs_comp = 0.0

    for p in personas:
        u_cand = _persona_utility(
            cand_scored["utility"], cand_feats, p.id, p.novelty_pref, p.alpha_skepticism
        )
        comp_us = [
            _persona_utility(c["utility"], c["features"], p.id, p.novelty_pref, p.alpha_skepticism)
            for c in comp_scored_list
        ]

        # Competitive softmax with explicit "skip feed" threshold exp(theta_click)
        exp_cand = math.exp(np.clip(u_cand / p.tau_temp, -12.0, 12.0))
        exp_skip = math.exp(np.clip(p.theta_click / p.tau_temp, -12.0, 12.0))
        exp_comps = sum(math.exp(np.clip(u / p.tau_temp, -12.0, 12.0)) for u in comp_us)

        # Modulate by Phase-1 attention capture (if no thumbnail provided, assume baseline visual capture 0.55)
        attn_gate = (0.45 + 0.55 * foveal_capture_prob) if cand_scored["diagnostics"]["has_image"] else 0.55
        p_click_grid = (exp_cand / max(exp_skip + exp_cand + exp_comps, 1e-8)) * attn_gate

        # Pairwise win share vs competitors in the arena
        if comp_us:
            win_share = float(np.mean([1.0 / (1.0 + math.exp(np.clip(-(u_cand - cu) / p.tau_temp, -10.0, 10.0))) for cu in comp_us]))
        else:
            win_share = float(1.0 / (1.0 + math.exp(np.clip(-(u_cand - p.theta_click), -10.0, 10.0))))

        weighted_click_prob += p.weight * p_click_grid
        weighted_win_vs_comp += p.weight * win_share

        persona_results.append(
            {
                "id": p.id,
                "name": p.name,
                "label_tr": p.label_tr,
                "weight": p.weight,
                "utility": round(u_cand, 3),
                "grid_click_share": round(p_click_grid * 100, 2),
                "win_rate_pct": round(win_share * 100, 1),
            }
        )

    # Convert 12-card arena share into realistic YouTube Browse CTR (1.8% - 14.5%)
    avg_grid_share = weighted_click_prob
    if fmt == "shorts":
        # Shorts doesn't use Browse CTR; maps utility into Scroll-Stop & Viewed%
        predicted_ctr_pct = 0.0
        predicted_scroll_stop_pct = round(float(np.clip(58.0 + 26.0 * (weighted_win_vs_comp - 0.5), 32.0, 89.0)), 1)
    else:
        predicted_scroll_stop_pct = 0.0
        predicted_ctr_pct = round(float(np.clip(1.8 + avg_grid_share * 62.0, 1.5, 14.5)), 2)

    blink_conv = cand_feats["thumb_blink_convergence"]
    blink_pass = bool(cand_feats["thumb_blink_pass"] >= 0.5) if cand_scored["diagnostics"]["has_image"] else None
    crowding = cand_feats["ctx_crowding_index"]
    novelty = cand_feats["ctx_visual_novelty"]

    heatmap_b64 = ""
    if include_heatmap and cand_scored["diagnostics"]["has_image"]:
        heatmap_b64 = render_saliency_overlay_b64(image_path=image_path, image_bytes=image_bytes)

    # Build diagnostic recommendations (Turkish)
    alerts: list[str] = []
    if not cand_scored["diagnostics"]["has_image"] and fmt == "long_form":
        alerts.append("Thumbnail görseli yüklenmediği için görsel saliency/200ms Blink-Testi varsayılan modda çalıştı; gerçek thumbnail ekle.")
    if cand_scored["diagnostics"]["has_image"] and not blink_pass:
        alerts.append(f"200ms Blink-Testi Uyarısı: Odak yakınsaması %{round(blink_conv*100)} (hedef >= %62). Görseldeki öğe sayısını azaltıp tek odak noktası yarat.")
    if crowding > 0.78:
        alerts.append(f"Kalabalıklaşma Cezası (Crowding={crowding:.2f}): Son 30 günde nişte çok benzer thumbnail/kompozisyonlar birikmiş; renk veya kadrajı ayrıştır.")
    if cand_feats["title_clickbait_overkill"] > 0.35:
        alerts.append("Goodhart / Clickbait Aşırılığı: Aşırı büyük harf veya ünlem kullanımı İzleme Sonrası Pişmanlık (Regret) riskini yükseltiyor.")
    if cand_feats["title_curiosity_gap_score"] < 0.25:
        alerts.append("Merak Boşluğu Zayıf: Başlıkta açık bir soru, zıtlık veya somut sayısal iddia ('neden', 'aslında', '%', '$') ekle.")
    if not alerts:
        alerts.append("Paket Dengeli: 200ms görsel odak, niş ayrışması ve merak boşluğu eşiklerini geçiyor.")

    grid_competitors = [
        {
            "video_id": c["video_id"],
            "title": c["title"],
            "outlier_score": c["outlier_score"],
            "view_count": c["view_count"],
            "thumbnail_url": c["thumbnail_url"],
            "thumbnail_local": f"/thumbnails/{c['video_id']}.jpg" if c["thumbnail_path"] else "",
            "utility": round(c["utility"], 3),
            "saccade_score": round(c["saccade"], 3),
            "is_candidate": False,
        }
        for c in comp_scored_list
    ]

    ext_dem = dict(cand_scored["diagnostics"].get("external_demand") or {})
    if include_heatmap:
        lang = "tr" if niche.startswith("turkish") or any(c in title for c in "ğüşöçıİĞÜŞÖÇ") else "en"
        yt_sug = ExternalDemandClient.get().fetch_yt_autocomplete_demand(title, lang=lang)
        ext_dem["yt_autocomplete"] = yt_sug

    return {
        "title": title,
        "niche": niche,
        "format": fmt,
        "model_trained": cand_scored["trained"],
        "calibration": cal,
        "win_rate_pct": round(weighted_win_vs_comp * 100, 1),
        "predicted_browse_ctr_pct": predicted_ctr_pct,
        "predicted_scroll_stop_pct": predicted_scroll_stop_pct,
        "regret_risk_pct": round(cand_scored["regret_risk"] * 100, 1),
        "utility": cand_scored["utility"],
        "confidence": cand_scored.get("confidence", {"tier": "MODERATE", "label_tr": "Orta Güven", "color": "amber"}),
        "attribution": cand_scored.get("attribution", {}),
        "ocr": cand_scored["diagnostics"].get("ocr", {}),
        "external_demand": ext_dem,
        "saccade_rank": saccade_rank,
        "foveal_capture_prob": round(foveal_capture_prob * 100, 1),
        "blink_test": {
            "has_image": cand_scored["diagnostics"]["has_image"],
            "convergence_pct": round(blink_conv * 100, 1),
            "passed": blink_pass,
            "heatmap_data_uri": heatmap_b64,
        },
        "context_signals": {
            "visual_novelty": novelty,
            "crowding_index": crowding,
            "curiosity_gap": cand_feats["title_curiosity_gap_score"],
            "specificity": cand_feats["title_specificity_score"],
            "clickbait_overkill": cand_feats["title_clickbait_overkill"],
        },
        "persona_breakdown": persona_results,
        "alerts": alerts,
        "competitor_grid": grid_competitors,
    }
