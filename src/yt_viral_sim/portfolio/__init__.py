"""Multi-channel portfolio optimization, Thompson Sampling MAB, Pareto frontier, and Policy Guard."""

from yt_viral_sim.portfolio.bandit import evaluate_portfolio_bandit, seed_demo_portfolio
from yt_viral_sim.portfolio.pareto import compute_pareto_frontier, extract_viral_dna_transfer
from yt_viral_sim.portfolio.policy_guard import audit_portfolio_policy

__all__ = [
    "audit_portfolio_policy",
    "compute_pareto_frontier",
    "evaluate_portfolio_bandit",
    "extract_viral_dna_transfer",
    "seed_demo_portfolio",
]
