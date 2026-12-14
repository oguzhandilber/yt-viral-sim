"""Concurrent v1 backfill: RapidOCR thumbnails, Pre-Upload Wikipedia Demand, and YouTube Heatmaps."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.external_demand import ExternalDemandClient
from yt_viral_sim.features.thumbnail_ocr import ThumbnailOCREngine
from yt_viral_sim.miner.heatmap import fetch_video_heatmap
from yt_viral_sim.miner.outlier import compute_channel_outliers


def backfill_v1_signals(
    store: DuckDBStore,
    run_ocr: bool = True,
    run_wiki: bool = True,
    run_heatmaps: bool = True,
    heatmap_per_channel_side: int = 5,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Backfill RapidOCR, pre-upload Wikipedia demand, and YouTube crowd heatmaps into DuckDB."""
    compute_channel_outliers(store)
    videos = store.get_videos()
    channels = {c["channel_id"]: c for c in store.get_channels()}

    ocr_done = 0
    wiki_done = 0
    wiki_hits = 0
    hm_done = 0
    hm_hits = 0

    if run_ocr:
        ocr_eng = ThumbnailOCREngine.get()
        ocr_rows: list[dict[str, Any]] = []
        for v in videos:
            if (v.get("ocr_text") or "").strip() or float(v.get("ocr_area_ratio") or 0.0) > 0.0:
                continue
            tp = v.get("thumbnail_path") or None
            if not tp:
                continue
            res = ocr_eng.extract(image_path=tp, cache_key=v["video_id"])
            ocr_rows.append({"video_id": v["video_id"], **res})
        store.update_video_ocr(ocr_rows)
        ocr_eng.save_cache()
        ocr_done = len(ocr_rows)

    if run_wiki:
        import random
        import time

        demand_cli = ExternalDemandClient.get()
        wiki_targets = [
            (v, channels.get(v["channel_id"], {}).get("language", "en"))
            for v in videos
            if float(v.get("ext_wiki_log_tam") or 0.0) == 0.0 and not (v.get("ext_wiki_entity") or "").strip()
        ]
        # Shuffle order so rate limits can never correlate with outlier_score!
        random.Random(42).shuffle(wiki_targets)
        wiki_rows: list[dict[str, Any]] = []
        for v, lang in wiki_targets:
            d = demand_cli.fetch_wiki_historical_demand(
                v["title"],
                v.get("upload_date") or None,
                lang,
            )
            if d.get("entity"):
                wiki_hits += 1
            wiki_rows.append(
                {
                    "video_id": v["video_id"],
                    "ext_wiki_entity": d.get("entity", ""),
                    "ext_wiki_log_tam": d.get("ext_wiki_log_tam", 0.0),
                    "ext_wiki_trend_spike": d.get("ext_wiki_trend_spike", 0.0),
                }
            )
            time.sleep(0.08)
        store.update_video_external_demand(wiki_rows)
        demand_cli.save_cache()
        wiki_done = len(wiki_rows)

    if run_heatmaps:
        by_ch: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in videos:
            by_ch[v["channel_id"]].append(v)

        hm_targets: list[str] = []
        seen: set[str] = set()
        for _cid, grp in by_ch.items():
            grp_s = sorted(grp, key=lambda x: float(x.get("outlier_score") or 1.0), reverse=True)
            picks = grp_s[:heatmap_per_channel_side] + grp_s[-heatmap_per_channel_side:]
            for v in picks:
                vid = v["video_id"]
                if vid not in seen and float(v.get("heatmap_sustained") or -1.0) < 0.0:
                    seen.add(vid)
                    hm_targets.append(vid)

        hm_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(fetch_video_heatmap, vid): vid for vid in hm_targets}
            for fut in as_completed(futs):
                res = fut.result()
                if res.get("has_heatmap"):
                    hm_hits += 1
                hm_rows.append(res)
        store.update_video_heatmaps(hm_rows)
        hm_done = len(hm_rows)

    return {
        "total_videos": len(videos),
        "ocr_processed": ocr_done,
        "wiki_processed": wiki_done,
        "wiki_entities_matched": wiki_hits,
        "heatmaps_queried": hm_done,
        "heatmaps_available": hm_hits,
    }
