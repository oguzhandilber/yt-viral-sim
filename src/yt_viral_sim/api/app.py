"""FastAPI backend for yt-viral-sim Web Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from yt_viral_sim.config import SAMPLES_DIR, THUMB_DIR, detect_providers, ensure_dirs, load_seed_niches
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.external_demand import ExternalDemandClient
from yt_viral_sim.features.vlm_judge import judge_package_pair
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.miner.youtube_miner import mine_channel, mine_seed_niche
from yt_viral_sim.models.benchmark import load_latest_benchmark, run_viral_benchmark
from yt_viral_sim.models.calibration import calibrate_from_studio
from yt_viral_sim.models.experiments import load_ablation_results, run_ablation_and_locked_exam
from yt_viral_sim.models.heatmap_retention import CrowdHeatmapRetentionModel
from yt_viral_sim.models.evaluator import train_and_evaluate
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker
from yt_viral_sim.portfolio.bandit import evaluate_portfolio_bandit, seed_demo_portfolio
from yt_viral_sim.portfolio.pareto import compute_pareto_frontier, extract_viral_dna_transfer
from yt_viral_sim.portfolio.policy_guard import audit_portfolio_policy
from yt_viral_sim.simulator.comment_debate import simulate_comment_debate
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard
from yt_viral_sim.simulator.self_play import run_self_play_tournament

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

ensure_dirs()
app = FastAPI(title="yt-viral-sim Studio API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if THUMB_DIR.exists():
    app.mount("/thumbnails", StaticFiles(directory=str(THUMB_DIR)), name="thumbnails")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _get_store() -> DuckDBStore:
    return DuckDBStore()


class MineRequest(BaseModel):
    handle_or_url: str | None = None
    niche: str = "tech_ai"
    language: str = "en"
    max_videos: int = 12


class RetentionRequest(BaseModel):
    title: str
    script: str
    niche: str = "tech_ai"
    format: str = "long_form"


class TournamentRequest(BaseModel):
    topic: str
    niche: str = "tech_ai"
    format: str = "long_form"
    language: str = "auto"


class PortfolioChannelRequest(BaseModel):
    channel_key: str
    name: str
    role: str = "asset"
    niche: str = "tech_ai"
    language: str = "en"
    format: str = "long_form"
    adsense_cluster: str = "cluster_alpha"
    videos_published: int = 8
    avg_ctr: float = 0.06
    avg_retention_30s: float = 0.58
    avg_viewed_rate: float = 0.0
    avg_rpm_usd: float = 12.0
    sponsor_erpm_usd: float = 10.0
    prod_cost_usd: float = 80.0
    alpha_wins: float = 5.0
    beta_losses: float = 3.0


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    prov = detect_providers()
    return {
        "status": "ok",
        "providers": {
            "youtube_api": prov.youtube_api,
            "gemini_api": prov.gemini_api,
            "openai_api": prov.openai_api,
            "anthropic_api": prov.anthropic_api,
            "offline_ready": True,
        },
    }


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    store = _get_store()
    try:
        st = store.get_stats()
        st["latest_model"] = store.get_latest_model_run()
        return st
    finally:
        store.close()


@app.get("/api/niches")
def niches() -> dict[str, Any]:
    return load_seed_niches()


@app.get("/api/videos")
def list_videos(niche: str | None = None, limit: int = 40) -> dict[str, Any]:
    store = _get_store()
    try:
        vids = store.get_videos(niche=niche, limit=limit)
        for v in vids:
            v["thumbnail_local"] = f"/thumbnails/{v['video_id']}.jpg" if v.get("thumbnail_path") else ""
        return {"videos": vids, "channels": store.get_channels()}
    finally:
        store.close()


@app.post("/api/mine")
def api_mine(req: MineRequest) -> dict[str, Any]:
    store = _get_store()
    try:
        if req.handle_or_url:
            res = [
                mine_channel(
                    store=store,
                    handle_or_url=req.handle_or_url,
                    niche=req.niche,
                    language=req.language,
                    max_videos=req.max_videos,
                )
            ]
        else:
            res = mine_seed_niche(store=store, niche_key=req.niche, max_videos_per_channel=req.max_videos)
        pairs = build_counterfactual_pairs(store)
        return {"mined": res, "total_pairs": len(pairs)}
    finally:
        store.close()


@app.post("/api/train")
def api_train() -> dict[str, Any]:
    store = _get_store()
    try:
        return train_and_evaluate(store)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        store.close()


@app.get("/api/model/latest")
def api_latest_model() -> dict[str, Any]:
    store = _get_store()
    try:
        run = store.get_latest_model_run()
        traps = store.get_false_positive_traps()
        return {"model_run": run, "false_positive_traps": traps}
    finally:
        store.close()


@app.get("/api/benchmark")
def api_get_benchmark() -> dict[str, Any]:
    return {"benchmark": load_latest_benchmark()}


@app.get("/api/experiments")
def api_get_experiments() -> dict[str, Any]:
    return {"experiments": load_ablation_results()}


@app.get("/api/heatmap/model")
def api_heatmap_model() -> dict[str, Any]:
    m = CrowdHeatmapRetentionModel.load()
    return {"trained": m is not None, "cv_metrics": m.cv_metrics if m is not None else None}


@app.get("/api/demand")
def api_demand(q: str, lang: str = "en") -> dict[str, Any]:
    cli = ExternalDemandClient.get()
    return {
        "youtube_autocomplete": cli.fetch_yt_autocomplete_demand(q, lang=lang),
        "wikipedia_tam": cli.fetch_wiki_historical_demand(q, lang=lang),
    }


@app.post("/api/vlm/judge")
async def api_vlm_judge(
    title_a: str = Form(...),
    title_b: str = Form(...),
    niche: str = Form("tech_ai"),
    sample_video_id: str = Form(""),
    thumbnail_a: UploadFile | None = File(None),
    thumbnail_b: UploadFile | None = File(None),
) -> dict[str, Any]:
    store = _get_store()
    try:
        bytes_a = await thumbnail_a.read() if thumbnail_a is not None else None
        bytes_b = await thumbnail_b.read() if thumbnail_b is not None else None
        path_a = str(THUMB_DIR / f"{sample_video_id}.jpg") if (not bytes_a and sample_video_id and (THUMB_DIR / f"{sample_video_id}.jpg").exists()) else None
        path_b = path_a if (not bytes_b and path_a) else None

        ranker = PairwiseViralityRanker.load()
        ar_a = simulate_feed_arena(store, title_a, niche=niche, image_path=path_a, image_bytes=bytes_a, ranker=ranker, include_heatmap=True)
        ar_b = simulate_feed_arena(store, title_b, niche=niche, image_path=path_b, image_bytes=bytes_b, ranker=ranker, include_heatmap=True)
        pkg_a = {
            "title": title_a, "image_path": path_a, "image_bytes": bytes_a,
            "ocr_text": ar_a["ocr"].get("ocr_text", ""), "ocr_info_gain": ar_a["ocr"].get("ocr_title_info_gain", 0.0),
            "blink_pct": ar_a["blink_test"].get("convergence_pct", 50.0),
            "wiki_tam": ar_a["external_demand"].get("ext_wiki_log_tam", 0.0),
            "ranker_utility": ar_a["utility"], "regret_pct": ar_a["regret_risk_pct"],
        }
        pkg_b = {
            "title": title_b, "image_path": path_b, "image_bytes": bytes_b,
            "ocr_text": ar_b["ocr"].get("ocr_text", ""), "ocr_info_gain": ar_b["ocr"].get("ocr_title_info_gain", 0.0),
            "blink_pct": ar_b["blink_test"].get("convergence_pct", 50.0),
            "wiki_tam": ar_b["external_demand"].get("ext_wiki_log_tam", 0.0),
            "ranker_utility": ar_b["utility"], "regret_pct": ar_b["regret_risk_pct"],
        }
        return judge_package_pair(pkg_a, pkg_b, niche=niche)
    finally:
        store.close()


@app.post("/api/experiments/run")
def api_run_experiments() -> dict[str, Any]:
    store = _get_store()
    try:
        return {"experiments": run_ablation_and_locked_exam(store)}
    finally:
        store.close()


@app.post("/api/benchmark/run")
def api_run_benchmark(fetch_transcripts: bool = False, pairs: int = 10) -> dict[str, Any]:
    store = _get_store()
    try:
        rep = run_viral_benchmark(store, fetch_transcripts=fetch_transcripts, case_study_pairs=pairs)
        return {"benchmark": rep}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        store.close()


@app.post("/api/arena/simulate")
async def api_arena_simulate(
    title: str = Form(...),
    title_b: str = Form(""),
    niche: str = Form("tech_ai"),
    format: str = Form("long_form"),
    duration_s: float = Form(600.0),
    sample_video_id: str = Form(""),
    thumbnail: UploadFile | None = File(None),
) -> dict[str, Any]:
    store = _get_store()
    try:
        img_bytes = await thumbnail.read() if thumbnail is not None else None
        img_path = None
        if not img_bytes and sample_video_id:
            cand_p = THUMB_DIR / f"{sample_video_id}.jpg"
            if cand_p.exists():
                img_path = str(cand_p)

        ranker = PairwiseViralityRanker.load()
        res_a = simulate_feed_arena(
            store=store,
            title=title,
            niche=niche,
            fmt=format,
            duration_s=duration_s,
            image_path=img_path,
            image_bytes=img_bytes,
            ranker=ranker,
            include_heatmap=True,
        )
        res_b = None
        if title_b.strip():
            res_b = simulate_feed_arena(
                store=store,
                title=title_b.strip(),
                niche=niche,
                fmt=format,
                duration_s=duration_s,
                image_path=img_path,
                image_bytes=img_bytes,
                ranker=ranker,
                include_heatmap=False,
            )
        return {"variant_a": res_a, "variant_b": res_b}
    finally:
        store.close()


@app.post("/api/retention/simulate")
def api_retention_simulate(req: RetentionRequest) -> dict[str, Any]:
    ret = simulate_retention_hazard(
        title=req.title, script=req.script, niche=req.niche, fmt=req.format
    )
    debate = simulate_comment_debate(title=req.title, script=req.script)
    return {"retention": ret, "comment_debate": debate}


@app.post("/api/tournament/run")
def api_tournament(req: TournamentRequest) -> dict[str, Any]:
    store = _get_store()
    try:
        return run_self_play_tournament(
            store=store,
            topic=req.topic,
            niche=req.niche,
            fmt=req.format,
            language=req.language,
        )
    finally:
        store.close()


@app.post("/api/calibrate/sample")
def api_calibrate_sample() -> dict[str, Any]:
    store = _get_store()
    try:
        return calibrate_from_studio(
            store=store,
            studio_csv_path=SAMPLES_DIR / "studio_analytics_sample.csv",
            ab_json_path=SAMPLES_DIR / "test_compare_sample.json",
            retrain=True,
        )
    finally:
        store.close()


@app.post("/api/calibrate/studio")
async def api_calibrate_studio(studio_csv: UploadFile = File(...)) -> dict[str, Any]:
    store = _get_store()
    try:
        tmp = SAMPLES_DIR / "_uploaded_studio.csv"
        tmp.write_bytes(await studio_csv.read())
        return calibrate_from_studio(store=store, studio_csv_path=tmp, retrain=True)
    finally:
        store.close()


@app.get("/api/portfolio")
def api_portfolio() -> dict[str, Any]:
    store = _get_store()
    try:
        bandit = evaluate_portfolio_bandit(store, seed_if_empty=True)
        pareto = compute_pareto_frontier(bandit["channels"])
        policy = audit_portfolio_policy(bandit["channels"])
        dna = extract_viral_dna_transfer(store, target_niche="business_finance", limit=4)
        return {
            "bandit": bandit,
            "pareto": pareto,
            "policy": policy,
            "dna_transfer": dna,
        }
    finally:
        store.close()


@app.post("/api/portfolio/channels")
def api_add_portfolio_channel(req: PortfolioChannelRequest) -> dict[str, Any]:
    store = _get_store()
    try:
        store.upsert_portfolio_channel(req.model_dump())
        return api_portfolio()
    finally:
        store.close()


@app.post("/api/portfolio/seed-demo")
def api_seed_portfolio() -> dict[str, Any]:
    store = _get_store()
    try:
        seed_demo_portfolio(store)
        return api_portfolio()
    finally:
        store.close()
