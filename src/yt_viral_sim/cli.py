"""Typer + Rich CLI for yt-viral-sim (`yt-sim`)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from yt_viral_sim.config import SAMPLES_DIR, ensure_dirs
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.external_demand import ExternalDemandClient
from yt_viral_sim.features.thumbnail_ocr import ThumbnailOCREngine, compute_ocr_title_info_gain
from yt_viral_sim.features.vlm_judge import judge_package_pair
from yt_viral_sim.miner.backfill import backfill_v1_signals
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.miner.youtube_miner import mine_channel, mine_seed_niche
from yt_viral_sim.models.benchmark import run_viral_benchmark
from yt_viral_sim.models.calibration import calibrate_from_studio
from yt_viral_sim.models.experiments import run_ablation_and_locked_exam
from yt_viral_sim.models.heatmap_retention import CrowdHeatmapRetentionModel
from yt_viral_sim.models.evaluator import train_and_evaluate
from yt_viral_sim.portfolio.bandit import evaluate_portfolio_bandit
from yt_viral_sim.portfolio.pareto import compute_pareto_frontier
from yt_viral_sim.portfolio.policy_guard import audit_portfolio_policy
from yt_viral_sim.simulator.comment_debate import simulate_comment_debate
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard
from yt_viral_sim.simulator.self_play import run_self_play_tournament

app = typer.Typer(name="yt-sim", help="Eğitilebilir YouTube Viralite Simülatörü & Portföy Stüdyosu")
console = Console()


@app.command()
def mine(
    niche: Optional[str] = typer.Option(None, help="Seed niche key (science_explainer, tech_ai, business_finance, turkish_edu_tech)"),
    channel: Optional[str] = typer.Option(None, help="Single YouTube handle or URL, e.g. @veritasium"),
    max_videos: int = typer.Option(14, help="Max videos per channel"),
    no_thumbs: bool = typer.Option(False, help="Skip thumbnail downloads"),
) -> None:
    """Mine real YouTube channels, thumbnails, and build within-channel counterfactual pairs."""
    ensure_dirs()
    store = DuckDBStore()
    try:
        if channel:
            res = mine_channel(
                store=store,
                handle_or_url=channel,
                niche=niche or "general",
                max_videos=max_videos,
                download_thumbnails=not no_thumbs,
            )
            results = [res]
        else:
            results = mine_seed_niche(
                store=store,
                niche_key=niche,
                max_videos_per_channel=max_videos,
                download_thumbnails=not no_thumbs,
            )
        pairs = build_counterfactual_pairs(store)

        table = Table(title="YouTube Madencilik Özeti")
        table.add_column("Kanal", style="cyan")
        table.add_column("Niş", style="magenta")
        table.add_column("Video", justify="right", style="green")
        table.add_column("Thumbnail", justify="right")
        for r in results:
            table.add_row(
                str(r.get("channel", "")),
                str(r.get("niche", "")),
                str(r.get("videos_mined", 0)),
                str(r.get("thumbnails_downloaded", 0)),
            )
        console.print(table)
        console.print(f"[bold green]Toplam counterfactual çift sayısı:[/bold green] {len(pairs)}")
    finally:
        store.close()


@app.command()
def train() -> None:
    """Train Bradley-Terry + GBDT Pairwise Ranker and run strict chronological evaluation."""
    store = DuckDBStore()
    try:
        metrics = train_and_evaluate(store)
        table = Table(title="Pairwise Virality Ranker — Out-of-Time Doğrulama")
        table.add_column("Metrik", style="cyan")
        table.add_column("Değer", style="green")
        for k in (
            "run_id",
            "backend",
            "n_videos",
            "n_pairs",
            "train_pairs",
            "val_pairs",
            "pairwise_accuracy",
            "kendall_tau",
            "brier_score",
            "ece",
            "regret_r2",
            "traps_logged",
        ):
            table.add_row(k, str(metrics.get(k)))
        console.print(table)
    finally:
        store.close()


@app.command()
def arena(
    title: str = typer.Option(..., help="Candidate video title"),
    thumb: Optional[Path] = typer.Option(None, help="Optional path to thumbnail image"),
    niche: str = typer.Option("tech_ai", help="Target niche"),
    fmt: str = typer.Option("long_form", help="long_form or shorts"),
) -> None:
    """Simulate 400ms Feed-Context Arena & 200ms Blink-Saliency Gate."""
    store = DuckDBStore()
    try:
        res = simulate_feed_arena(
            store=store,
            title=title,
            niche=niche,
            fmt=fmt,
            image_path=str(thumb) if thumb else None,
            include_heatmap=False,
        )
        console.print(f"[bold cyan]Başlık:[/bold cyan] {res['title']}")
        console.print(
            f"[bold green]Arena Win-Rate:[/bold green] %{res['win_rate_pct']} | "
            f"[bold yellow]Tahmini Browse CTR:[/bold yellow] %{res['predicted_browse_ctr_pct']} | "
            f"[bold red]Pişmanlık Riski:[/bold red] %{res['regret_risk_pct']}"
        )
        for alert in res["alerts"]:
            console.print(f"  • {alert}")
    finally:
        store.close()


@app.command()
def retention(
    title: str = typer.Option(..., help="Video title"),
    script_file: Optional[Path] = typer.Option(None, help="Path to script .txt file"),
    script: Optional[str] = typer.Option(None, help="Inline script text"),
    niche: str = typer.Option("tech_ai", help="Target niche"),
    fmt: str = typer.Option("long_form", help="long_form or shorts"),
) -> None:
    """Simulate 1-second Retention Hazard Curve & Synthetic Exit Interviews."""
    text = script_file.read_text(encoding="utf-8") if script_file else (script or "")
    res = simulate_retention_hazard(title=title, script=text, niche=niche, fmt=fmt)
    debate = simulate_comment_debate(title=title, script=text)
    console.print(
        f"[bold cyan]30sn Retention:[/bold cyan] %{res['retention_30s_pct']} | "
        f"[bold green]Ort. İzlenme:[/bold green] %{res['avg_percentage_viewed']} ({res['estimated_avd_s']}sn) | "
        f"[bold magenta]Yorum Hızı:[/bold magenta] {debate['predicted_comments_per_1k']}/1k"
    )
    console.print(f"[bold]Epistemik Denetim:[/bold] {res['epistemic_audit']['verdict_tr']}")
    for ei in res["exit_interviews"]:
        console.print(f"  [yellow]@{ei['t_exit_s']}s [{ei['persona_label']} | {ei['trigger_code']}]:[/yellow] {ei['quote']}")


@app.command()
def tournament(
    topic: str = typer.Option(..., help="Core video topic"),
    niche: str = typer.Option("tech_ai", help="Target niche"),
    fmt: str = typer.Option("long_form", help="long_form or shorts"),
) -> None:
    """Run Adversarial Self-Play Tournament across packaging & hook mutations."""
    store = DuckDBStore()
    try:
        res = run_self_play_tournament(store=store, topic=topic, niche=niche, fmt=fmt)
        table = Table(title=f"Adversarial Self-Play Turnuvası: {topic}")
        table.add_column("Arketip", style="cyan")
        table.add_column("Başlık", style="white")
        table.add_column("Kritik Skor", justify="right", style="green")
        table.add_column("Win%", justify="right")
        table.add_column("Ret30%", justify="right")
        table.add_column("Regret%", justify="right", style="red")
        for c in res["candidates"]:
            table.add_row(
                c["archetype"],
                c["title"][:48],
                str(c["critic_score"]),
                str(c["arena_win_rate_pct"]),
                str(c["retention_30s_pct"]),
                str(c["regret_risk_pct"]),
            )
        console.print(table)
    finally:
        store.close()


@app.command()
def calibrate(
    studio_csv: Optional[Path] = typer.Option(None, help="YouTube Studio analytics CSV path"),
    ab_json: Optional[Path] = typer.Option(None, help="YouTube Test & Compare A/B JSON path"),
) -> None:
    """Run Sim-to-Real calibration from Studio CSV and Test & Compare A/B winners."""
    store = DuckDBStore()
    try:
        csv_p = studio_csv or (SAMPLES_DIR / "studio_analytics_sample.csv")
        ab_p = ab_json or (SAMPLES_DIR / "test_compare_sample.json")
        res = calibrate_from_studio(store, studio_csv_path=csv_p, ab_json_path=ab_p, retrain=True)
        console.print(f"[bold green]Sim-to-Real Kalibrasyon Tamamlandı:[/bold green] {res['persona_calibration']}")
        if res.get("retrain_metrics"):
            m = res["retrain_metrics"]
            console.print(
                f"Yeniden Eğitim -> Pairwise Acc: [cyan]{m['pairwise_accuracy']}[/cyan], "
                f"Kendall-tau: [cyan]{m['kendall_tau']}[/cyan], Brier: [cyan]{m['brier_score']}[/cyan]"
            )
    finally:
        store.close()


@app.command()
def portfolio(seed: bool = typer.Option(True, help="Seed demo channels if portfolio is empty")) -> None:
    """Evaluate Multi-Armed Bandit allocations, Kill-Gates, Pareto frontier & Policy Guard."""
    store = DuckDBStore()
    try:
        bandit = evaluate_portfolio_bandit(store, seed_if_empty=seed)
        pareto = compute_pareto_frontier(bandit["channels"])
        policy = audit_portfolio_policy(bandit["channels"])

        table = Table(title="Çoklu Kanal MAB Portföyü")
        table.add_column("Kanal", style="cyan")
        table.add_column("Rol/Format")
        table.add_column("Karar", style="bold")
        table.add_column("Kapasite%", justify="right", style="green")
        table.add_column("eRPM ($)", justify="right")
        pareto_map = {p["channel_key"]: p for p in pareto}
        for ch in bandit["channels"]:
            p_info = pareto_map.get(ch["channel_key"], {})
            table.add_row(
                ch["name"],
                f"{ch['role']}/{ch['format']}",
                ch["gate_decision"],
                f"%{ch['recommended_capacity_pct']}",
                f"${p_info.get('total_erpm_usd', 0)}",
            )
        console.print(table)
        console.print(f"[bold]Politika Risk Seviyesi:[/bold] {policy['risk_level']}")
        for w in policy["warnings"]:
            console.print(f"  [{w['severity']}] {w['message']}")
    finally:
        store.close()


@app.command()
def benchmark(
    pairs: int = typer.Option(12, help="Number of real viral-vs-flop head-to-head case studies"),
    no_transcripts: bool = typer.Option(False, help="Skip fetching real spoken VTT transcripts via yt-dlp"),
) -> None:
    """Run 3-Tier Zero-Leakage Real Viral Video Benchmark (Temporal + Leave-Channel-Out + Case Studies)."""
    store = DuckDBStore()
    try:
        rep = run_viral_benchmark(store, fetch_transcripts=not no_transcripts, case_study_pairs=pairs)
        t1 = rep["tier1_temporal_out_of_time"]
        t2 = rep["tier2_leave_channel_out"]
        t3 = rep["tier3_real_case_studies"]

        console.print(
            f"[bold cyan]Veri Seti:[/bold cyan] {rep['dataset']['n_channels']} kanal · "
            f"{rep['dataset']['n_videos']} video · {rep['dataset']['n_pairs']} counterfactual çift"
        )
        console.print(
            f"[bold green]Tier 1 (Sızıntısız Temporal Out-of-Time):[/bold green] "
            f"Pairwise Acc: %{t1['pairwise_accuracy']*100:.1f} (95% CI {t1['ci_95']}) | "
            f"Kendall-τ: {t1['kendall_tau']} | Brier: {t1['brier_score']} "
            f"[{t1['n_train_videos']} eğitim / {t1['n_val_videos']} test video]"
        )
        console.print(
            f"[bold yellow]Tier 2 (Leave-Channel-Out Zero-Shot — Görülmemiş Kanal):[/bold yellow] "
            f"Micro Acc: %{t2['micro_zero_shot_accuracy']*100:.1f} | Macro Acc: %{t2['macro_zero_shot_accuracy']*100:.1f} "
            f"({t2['n_unseen_channels_tested']} kanal, {t2['total_unseen_pairs']} çift)"
        )

        tbl_ch = Table(title="Tier 2 — Görülmemiş Kanal (Zero-Shot) Performansı")
        tbl_ch.add_column("Kanal", style="cyan")
        tbl_ch.add_column("Niş")
        tbl_ch.add_column("Çift", justify="right")
        tbl_ch.add_column("Zero-Shot Acc", justify="right", style="green")
        tbl_ch.add_column("Kendall-τ", justify="right")
        tbl_ch.add_column("Brier", justify="right")
        for c in t2["per_channel"]:
            tbl_ch.add_row(
                c["channel_name"],
                c["niche"],
                str(c["n_pairs"]),
                f"%{c['zero_shot_accuracy']*100:.1f}",
                str(c["kendall_tau"]),
                str(c["brier_score"]),
            )
        console.print(tbl_ch)

        tbl_cs = Table(
            title=f"Tier 3 — Gerçek Viral vs Flop Vaka Testleri (Arena Acc: %{t3['arena_head_to_head_accuracy']*100:.1f})"
        )
        tbl_cs.add_column("Kanal", style="cyan")
        tbl_cs.add_column("Gerçek Viral (Outlier)")
        tbl_cs.add_column("Gerçek Flop (Outlier)")
        tbl_cs.add_column("P(V>F)", justify="right")
        tbl_cs.add_column("Ret30 V/F", justify="right")
        tbl_cs.add_column("Karar", style="bold")
        for cs in t3["cases"]:
            v_ret = f"{cs['viral']['retention_30s_pct']}%" if cs["viral"]["retention_30s_pct"] is not None else "-"
            f_ret = f"{cs['flop']['retention_30s_pct']}%" if cs["flop"]["retention_30s_pct"] is not None else "-"
            verdict = "[green]DOĞRU[/green]" if cs["arena_correct"] else "[red]YANILDI[/red]"
            tbl_cs.add_row(
                cs["channel_name"],
                f"{cs['viral']['title'][:34]} ({cs['viral']['outlier_score']}x)",
                f"{cs['flop']['title'][:34]} ({cs['flop']['outlier_score']}x)",
                f"%{cs['pairwise_win_prob']*100:.1f}",
                f"{v_ret} / {f_ret}",
                verdict,
            )
        console.print(tbl_cs)
    finally:
        store.close()


@app.command()
def experiments() -> None:
    """Run controlled Dev ablations (Exp 0-5), Permutation Test, and 5-Channel Locked Final Exam."""
    store = DuckDBStore()
    try:
        rep = run_ablation_and_locked_exam(store)
        tbl = Table(title="Bilimsel Ablasyon Deneyleri (10 Dev Kanalı — Leave-Channel-Out CV)")
        tbl.add_column("Deney", style="cyan")
        tbl.add_column("Açıklama")
        tbl.add_column("Micro Acc", justify="right", style="green")
        tbl.add_column("AUC", justify="right")
        tbl.add_column("Brier", justify="right")
        tbl.add_column("Yüksek Güven Acc", justify="right", style="yellow")
        for e in rep["ablations"]:
            tbl.add_row(
                e["id"],
                e["name"],
                f"%{e['micro_accuracy']*100:.1f}",
                f"{e['auc_roc']:.3f}",
                f"{e['brier_score']:.3f}",
                f"%{e['high_conf_acc']*100:.1f} (%{e['high_conf_coverage']*100:.0f} kap.)",
            )
        console.print(tbl)
        p = rep["permutation_test"]
        console.print(
            f"[bold magenta]Permütasyon Testi (n={p['n_permutations']}):[/bold magenta] "
            f"Gözlenen: %{p['observed_acc']*100:.1f} vs Rastgele Ort: %{p['null_mean']*100:.1f} | "
            f"[bold green]p-value = {p['p_value']}[/bold green]"
        )
        lf = rep.get("locked_final_exam") or {}
        if lf:
            console.print(
                f"[bold cyan]5 KİLİTLİ GÖRÜLMEMİŞ KANAL FİNAL SINAVI ({lf['n_locked_channels']} kanal, {lf['n_pairs']} çift):[/bold cyan] "
                f"Zero-Shot Acc: [bold green]%{lf['micro_accuracy']*100:.1f}[/bold green] | "
                f"AUC: {lf['auc_roc']:.3f} | Brier: {lf['brier_score']:.3f} | "
                f"Yüksek Güven Acc: [bold yellow]%{lf['high_conf_acc']*100:.1f}[/bold yellow] | "
                f"Vaka Testi: %{lf['case_studies_accuracy']*100:.1f}"
            )
    finally:
        store.close()


@app.command("backfill-v1")
def backfill_v1(
    no_ocr: bool = typer.Option(False, help="Skip RapidOCR"),
    no_wiki: bool = typer.Option(False, help="Skip Wikipedia historical demand"),
    no_heatmaps: bool = typer.Option(False, help="Skip YouTube heatmap mining"),
) -> None:
    """Backfill RapidOCR, pre-upload Wikipedia demand, and YouTube crowd heatmaps into DuckDB."""
    store = DuckDBStore()
    try:
        res = backfill_v1_signals(
            store, run_ocr=not no_ocr, run_wiki=not no_wiki, run_heatmaps=not no_heatmaps
        )
        console.print(f"[bold green]v1 Backfill Tamamlandı:[/bold green] {res}")
    finally:
        store.close()


@app.command("heatmap-train")
def heatmap_train() -> None:
    """Train supervised Crowd-Heatmap Retention model on real Most-Replayed YouTube curves."""
    store = DuckDBStore()
    try:
        m = CrowdHeatmapRetentionModel()
        cv = m.fit_and_evaluate(store)
        console.print(f"[bold green]Crowd-Heatmap Retention Model LCO-CV:[/bold green] {cv}")
    finally:
        store.close()


@app.command()
def demand(
    topic: str = typer.Option(..., help="Topic or candidate title"),
    lang: str = typer.Option("en", help="Language (en or tr)"),
) -> None:
    """Inspect live YouTube Autocomplete & Wikipedia TAM external demand signals."""
    cli = ExternalDemandClient.get()
    yt = cli.fetch_yt_autocomplete_demand(topic, lang=lang)
    wk = cli.fetch_wiki_historical_demand(topic, lang=lang)
    console.print(f"[bold cyan]Arama Kökü:[/bold cyan] {yt['query']}")
    console.print(f"[bold green]YouTube Autocomplete ({yt['suggestion_count']} öneri · Skor {yt['demand_score']}):[/bold green] {yt['suggestions']}")
    console.print(f"[bold yellow]Wikipedia TAM:[/bold yellow] {wk}")


@app.command("vlm-judge")
def vlm_judge_cmd(
    title_a: str = typer.Option(..., help="Variant A title"),
    title_b: str = typer.Option(..., help="Variant B title"),
    thumb_a: Optional[Path] = typer.Option(None, help="Optional Variant A thumbnail"),
    thumb_b: Optional[Path] = typer.Option(None, help="Optional Variant B thumbnail"),
    niche: str = typer.Option("tech_ai", help="Target niche"),
) -> None:
    """Run Position-Swapped Pairwise VLM/Ollama Packaging Judge comparing Variant A vs B."""
    store = DuckDBStore()
    try:
        ar_a = simulate_feed_arena(store, title_a, niche=niche, image_path=str(thumb_a) if thumb_a else None, include_heatmap=True)
        ar_b = simulate_feed_arena(store, title_b, niche=niche, image_path=str(thumb_b) if thumb_b else None, include_heatmap=True)
        pkg_a = {
            "title": title_a,
            "image_path": str(thumb_a) if thumb_a else None,
            "ocr_text": ar_a["ocr"].get("ocr_text", ""),
            "ocr_info_gain": ar_a["ocr"].get("ocr_title_info_gain", 0.0),
            "blink_pct": ar_a["blink_test"].get("convergence_pct", 50.0),
            "wiki_tam": ar_a["external_demand"].get("ext_wiki_log_tam", 0.0),
            "ranker_utility": ar_a["utility"],
            "regret_pct": ar_a["regret_risk_pct"],
        }
        pkg_b = {
            "title": title_b,
            "image_path": str(thumb_b) if thumb_b else None,
            "ocr_text": ar_b["ocr"].get("ocr_text", ""),
            "ocr_info_gain": ar_b["ocr"].get("ocr_title_info_gain", 0.0),
            "blink_pct": ar_b["blink_test"].get("convergence_pct", 50.0),
            "wiki_tam": ar_b["external_demand"].get("ext_wiki_log_tam", 0.0),
            "ranker_utility": ar_b["utility"],
            "regret_pct": ar_b["regret_risk_pct"],
        }
        res = judge_package_pair(pkg_a, pkg_b, niche=niche)
        console.print(f"[bold cyan]Hakem Motoru:[/bold cyan] {res['judge_backend']} | Pozisyon Tutarlı: {res['position_consistent']}")
        console.print(f"[bold green]Kazanan: {res['winner']} (P(A>B) = %{res['prob_a_wins']*100:.1f})[/bold green]")
        console.print(f"Gerekçe: {res['reasoning_tr']}")
    finally:
        store.close()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8765, help="Bind port"),
) -> None:
    """Launch the FastAPI + Web Studio server."""
    console.print(f"[bold green]yt-viral-sim Studio başlatılıyor:[/bold green] http://{host}:{port}")
    uvicorn.run("yt_viral_sim.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
