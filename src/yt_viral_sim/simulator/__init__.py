"""Simulation engines: Personas, Feed-Context Arena, Retention Hazard, Comment Debate, and Self-Play."""

from yt_viral_sim.simulator.comment_debate import simulate_comment_debate
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.personas import PersonaAgent, get_calibrated_personas
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard
from yt_viral_sim.simulator.self_play import run_self_play_tournament

__all__ = [
    "PersonaAgent",
    "get_calibrated_personas",
    "run_self_play_tournament",
    "simulate_comment_debate",
    "simulate_feed_arena",
    "simulate_retention_hazard",
]
