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
from yt_viral_sim.miner.outlier import build_counterfactual_pairs
from yt_viral_sim.miner.youtube_miner import mine_channel, mine_seed_niche
from yt_viral_sim.models.calibration import calibrate_from_studio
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
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8765, help="Bind port"),
) -> None:
    """Launch the FastAPI + Web Studio server."""
    console.print(f"[bold green]yt-viral-sim Studio başlatılıyor:[/bold green] http://{host}:{port}")
    uvicorn.run("yt_viral_sim.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
