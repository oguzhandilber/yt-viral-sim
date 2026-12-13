"""Multi-Armed Bandit (Thompson Sampling + CUSUM Drift) & Automated Kill-Gates for Channel Portfolio."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from yt_viral_sim.db.store import DuckDBStore

DEFAULT_DEMO_CHANNELS = [
    {
        "channel_key": "ai_agents_en",
        "name": "Local AI & Agents Lab",
        "role": "asset",
        "niche": "tech_ai",
        "language": "en",
        "format": "long_form",
        "adsense_cluster": "cluster_alpha",
        "videos_published": 18,
        "avg_ctr": 0.078,
        "avg_retention_30s": 0.67,
        "avg_viewed_rate": 0.0,
        "avg_rpm_usd": 14.8,
        "sponsor_erpm_usd": 22.0,
        "prod_cost_usd": 110.0,
        "alpha_wins": 14.0,
        "beta_losses": 5.0,
        "status": "scale",
    },
    {
        "channel_key": "finance_math_en",
        "name": "Quant & Wealth Mechanics",
        "role": "asset",
        "niche": "business_finance",
        "language": "en",
        "format": "long_form",
        "adsense_cluster": "cluster_alpha",
        "videos_published": 14,
        "avg_ctr": 0.064,
        "avg_retention_30s": 0.61,
        "avg_viewed_rate": 0.0,
        "avg_rpm_usd": 19.5,
        "sponsor_erpm_usd": 28.0,
        "prod_cost_usd": 135.0,
        "alpha_wins": 10.0,
        "beta_losses": 5.0,
        "status": "scale",
    },
    {
        "channel_key": "science_deep_en",
        "name": "Visual Paradoxes",
        "role": "asset",
        "niche": "science_explainer",
        "language": "en",
        "format": "long_form",
        "adsense_cluster": "cluster_beta",
        "videos_published": 11,
        "avg_ctr": 0.052,
        "avg_retention_30s": 0.56,
        "avg_viewed_rate": 0.0,
        "avg_rpm_usd": 8.9,
        "sponsor_erpm_usd": 9.5,
        "prod_cost_usd": 145.0,
        "alpha_wins": 6.0,
        "beta_losses": 6.0,
        "status": "mutate",
    },
    {
        "channel_key": "shorts_radar_tech",
        "name": "AI Radar Shorts #1",
        "role": "radar",
        "niche": "tech_ai",
        "language": "en",
        "format": "shorts",
        "adsense_cluster": "cluster_radar_1",
        "videos_published": 24,
        "avg_ctr": 0.0,
        "avg_retention_30s": 0.0,
        "avg_viewed_rate": 0.74,
        "avg_rpm_usd": 0.14,
        "sponsor_erpm_usd": 0.0,
        "prod_cost_usd": 12.0,
        "alpha_wins": 17.0,
        "beta_losses": 8.0,
        "status": "sensor_active",
    },
    {
        "channel_key": "tr_tech_studio",
        "name": "Otonom Sistemler TR",
        "role": "asset",
        "niche": "turkish_edu_tech",
        "language": "tr",
        "format": "long_form",
        "adsense_cluster": "cluster_beta",
        "videos_published": 9,
        "avg_ctr": 0.069,
        "avg_retention_30s": 0.63,
        "avg_viewed_rate": 0.0,
        "avg_rpm_usd": 2.6,
        "sponsor_erpm_usd": 6.0,
        "prod_cost_usd": 45.0,
        "alpha_wins": 6.0,
        "beta_losses": 4.0,
        "status": "mutate",
    },
    {
        "channel_key": "generic_news_probe",
        "name": "Daily Recap Probe",
        "role": "probe",
        "niche": "tech_ai",
        "language": "en",
        "format": "long_form",
        "adsense_cluster": "cluster_alpha",
        "videos_published": 10,
        "avg_ctr": 0.028,
        "avg_retention_30s": 0.37,
        "avg_viewed_rate": 0.0,
        "avg_rpm_usd": 5.2,
        "sponsor_erpm_usd": 0.0,
        "prod_cost_usd": 75.0,
        "alpha_wins": 2.0,
        "beta_losses": 9.0,
        "status": "kill",
    },
]


def seed_demo_portfolio(store: DuckDBStore) -> list[dict[str, Any]]:
    """Populate realistic starter channels (Radar + Asset + Probe) if empty."""
    for ch in DEFAULT_DEMO_CHANNELS:
        store.upsert_portfolio_channel(ch)
    return store.get_portfolio_channels()


def evaluate_kill_gate(ch: dict[str, Any]) -> tuple[str, str]:
    """Apply hard Kill-Gate rules to prevent sunk-cost traps."""
    pubs = int(ch.get("videos_published") or 0)
    fmt = ch.get("format", "long_form")
    role = ch.get("role", "asset")

    if pubs < 6:
        return "PROBE", f"Henüz erken aşama ({pubs}/8 probe videosu); veri birikiyor."

    if fmt == "shorts" or role == "radar":
        viewed = float(ch.get("avg_viewed_rate") or 0.0)
        if viewed < 0.68:
            return "KILL", f"Shorts Viewed Rate %{viewed*100:.1f} < %68 eşiği — formatı dondur."
        return "SCALE" if viewed >= 0.73 else "MUTATE", f"Shorts Sensörü güçlü (Viewed %{viewed*100:.1f})."

    ctr = float(ch.get("avg_ctr") or 0.0)
    ret30 = float(ch.get("avg_retention_30s") or 0.0)
    if ctr < 0.035 or ret30 < 0.45:
        return "KILL", f"Kill-Gate tetiklendi: CTR %{ctr*100:.1f} (<%3.5) veya 30sn Ret %{ret30*100:.1f} (<%45)."
    if ctr >= 0.065 and ret30 >= 0.58:
        return "SCALE", f"Exploit adayı: CTR %{ctr*100:.1f}, 30sn Ret %{ret30*100:.1f} — prodüksiyon bütçesini artır."
    return "MUTATE", f"Orta performans (CTR %{ctr*100:.1f}): Thumbnail/hook mutasyonlarıyla iyileştir."


def compute_cusum_drift(store: DuckDBStore) -> dict[str, Any]:
    """Detect prediction drift in recent experiments to dynamically expand Explore budget."""
    exps = store.get_experiments(limit=30)
    errors = []
    for e in exps:
        if e.get("actual_ctr") is not None and e.get("sim_win_rate") is not None:
            # Expected CTR proxy from win rate
            exp_ctr = 0.02 + 0.09 * (float(e["sim_win_rate"]) / 100.0)
            errors.append(abs(float(e["actual_ctr"]) - exp_ctr))
    if not errors:
        return {"drift_detected": False, "cusum_score": 0.0, "recommended_explore_pct": 10}

    mean_err = float(np.mean(errors))
    cusum = 0.0
    for err in errors:
        cusum = max(0.0, cusum + (err - 0.022))
    drift = cusum > 0.08 or mean_err > 0.035
    return {
        "drift_detected": drift,
        "cusum_score": round(cusum, 4),
        "recommended_explore_pct": 20 if drift else 10,
    }


def evaluate_portfolio_bandit(store: DuckDBStore, seed_if_empty: bool = False) -> dict[str, Any]:
    """Run Thompson Sampling + UCB1 + Kill-Gate evaluation across all portfolio channels."""
    channels = store.get_portfolio_channels()
    if not channels and seed_if_empty:
        channels = seed_demo_portfolio(store)

    cusum = compute_cusum_drift(store)
    rng = np.random.default_rng(42)

    evaluated: list[dict[str, Any]] = []
    total_pubs = sum(max(1, int(c.get("videos_published") or 0)) for c in channels) + 1

    for ch in channels:
        gate, gate_reason = evaluate_kill_gate(ch)
        a = max(1.0, float(ch.get("alpha_wins") or 1.0))
        b = max(1.0, float(ch.get("beta_losses") or 1.0))
        mean_win = a / (a + b)
        # Monte Carlo Thompson Sampling expectation + UCB1 bonus
        ts_sample = float(np.mean(rng.beta(a, b, size=200)))
        n_c = max(1, int(ch.get("videos_published") or 1))
        ucb_bonus = math.sqrt(2.0 * math.log(total_pubs) / n_c) * 0.15

        # Economic multiplier: combined RPM + sponsor eRPM vs prod cost
        total_erpm = float(ch.get("avg_rpm_usd") or 0.0) + float(ch.get("sponsor_erpm_usd") or 0.0)
        econ_factor = math.log1p(max(total_erpm, 0.2)) / math.log1p(25.0)
        bandit_score = 0.0 if gate == "KILL" else round((ts_sample + ucb_bonus) * (0.55 + 0.45 * econ_factor), 4)

        if gate == "KILL":
            bucket = "FREEZE"
        elif gate == "SCALE":
            bucket = "EXPLOIT_70"
        elif gate == "MUTATE":
            bucket = "MUTATE_20"
        else:
            bucket = "EXPLORE_10"

        evaluated.append(
            {
                **ch,
                "gate_decision": gate,
                "gate_reason": gate_reason,
                "thompson_mean": round(mean_win, 3),
                "bandit_score": bandit_score,
                "allocation_bucket": bucket,
            }
        )

    active_sum = sum(e["bandit_score"] for e in evaluated) or 1.0
    for e in evaluated:
        e["recommended_capacity_pct"] = round((e["bandit_score"] / active_sum) * 100.0, 1)

    evaluated.sort(key=lambda x: x["recommended_capacity_pct"], reverse=True)
    return {
        "channels": evaluated,
        "cusum_drift": cusum,
        "target_split": {
            "exploit_pct": 70 - (cusum["recommended_explore_pct"] - 10),
            "mutate_pct": 20,
            "explore_pct": cusum["recommended_explore_pct"],
        },
    }
