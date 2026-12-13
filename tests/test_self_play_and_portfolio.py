"""Tests for Adversarial Self-Play Tournament, MAB Portfolio, Pareto, and Policy Guard."""

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.portfolio.bandit import evaluate_portfolio_bandit
from yt_viral_sim.portfolio.pareto import compute_pareto_frontier, extract_viral_dna_transfer
from yt_viral_sim.portfolio.policy_guard import audit_portfolio_policy
from yt_viral_sim.simulator.self_play import run_self_play_tournament


def test_self_play_penalizes_clickbait_slop(populated_store: DuckDBStore) -> None:
    res = run_self_play_tournament(
        store=populated_store,
        topic="Local AI Agents",
        niche="tech_ai",
        language="en",
    )
    cands = res["candidates"]
    assert len(cands) >= 6
    slop = next(c for c in cands if c["archetype"] == "Clickbait Slop Control")
    assert res["winner"]["critic_score"] > slop["critic_score"]
    assert slop["epistemic_passed"] is False


def test_portfolio_bandit_pareto_and_policy(populated_store: DuckDBStore) -> None:
    bandit = evaluate_portfolio_bandit(populated_store, seed_if_empty=True)
    channels = bandit["channels"]
    assert len(channels) >= 5
    gates = {c["channel_key"]: c["gate_decision"] for c in channels}
    assert gates["generic_news_probe"] == "KILL"
    assert gates["ai_agents_en"] == "SCALE"

    pareto = compute_pareto_frontier(channels)
    assert any(p["is_pareto"] for p in pareto)

    policy = audit_portfolio_policy(channels)
    assert policy["risk_level"] in ("LOW", "MEDIUM", "HIGH")

    dna = extract_viral_dna_transfer(populated_store, target_niche="business_finance")
    assert len(dna) >= 1
