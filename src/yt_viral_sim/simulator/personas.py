"""Heterogeneous viewer personas with calibrated thresholds and micro-audience twin adjustments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yt_viral_sim.config import PERSONA_CALIBRATION_PATH


@dataclass
class PersonaAgent:
    """Heterogeneous viewer archetype with explicit attention budget & click/exit parameters."""

    id: str
    name: str
    label_tr: str
    theta_click: float
    tau_temp: float
    attention_budget_s: int
    lambda_fatigue: float
    alpha_skepticism: float
    min_pacing_beats_per_min: float
    novelty_pref: float
    weight: float
    description_tr: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_PERSONAS: list[PersonaAgent] = [
    PersonaAgent(
        id="niche_expert",
        name="NicheExpert",
        label_tr="Niş Uzmanı",
        theta_click=0.45,
        tau_temp=0.75,
        attention_budget_s=720,
        lambda_fatigue=0.14,
        alpha_skepticism=1.35,
        min_pacing_beats_per_min=3.0,
        novelty_pref=0.85,
        weight=0.22,
        description_tr="Yüksek eşik; ilk 15sn temel bilgi tekrarı görürse anında çıkar, derinlik ve özgünlük arar.",
    ),
    PersonaAgent(
        id="late_night_scroller",
        name="LateNightScroller",
        label_tr="Gece Kaydırıcısı",
        theta_click=0.15,
        tau_temp=1.05,
        attention_budget_s=240,
        lambda_fatigue=0.32,
        alpha_skepticism=0.95,
        min_pacing_beats_per_min=5.0,
        novelty_pref=0.65,
        weight=0.33,
        description_tr="Düşük dikkat bütçesi; 200ms görsel kontrast ve yüksek tempo ister, yavaş geçişte terk eder.",
    ),
    PersonaAgent(
        id="skeptical_nonsub",
        name="SkepticalNonSub",
        label_tr="Şüpheci Yeni İzleyici",
        theta_click=0.55,
        tau_temp=0.85,
        attention_budget_s=360,
        lambda_fatigue=0.22,
        alpha_skepticism=1.55,
        min_pacing_beats_per_min=4.0,
        novelty_pref=0.55,
        weight=0.27,
        description_tr="Kanal güveni sıfır; ilk 10-20sn'de kanıt ve vaat-ödül eşleşmesi yoksa clickbait diye kapatır.",
    ),
    PersonaAgent(
        id="binge_watcher",
        name="BingeWatcher",
        label_tr="Oturum Uzatıcı (Binge)",
        theta_click=0.05,
        tau_temp=1.10,
        attention_budget_s=900,
        lambda_fatigue=0.10,
        alpha_skepticism=0.80,
        min_pacing_beats_per_min=2.5,
        novelty_pref=0.45,
        weight=0.18,
        description_tr="Geniş dikkat bütçesi; yapılandırılmış anlatı ve bölüm akışında yüksek session-time üretir.",
    ),
]


def load_persona_calibration(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else PERSONA_CALIBRATION_PATH
    if target.exists():
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"theta_shift": 0.0, "temp_scale": 1.0, "calibrated_ctr_mae": None, "studio_samples": 0}


def get_calibrated_personas(
    niche: str = "general",
    calibration_path: Path | None = None,
) -> tuple[list[PersonaAgent], dict[str, Any]]:
    """Return persona swarm adjusted by Sim-to-Real Studio calibration and niche micro-priors."""
    cal = load_persona_calibration(calibration_path)
    shift = float(cal.get("theta_shift") or 0.0)
    t_scale = float(cal.get("temp_scale") or 1.0)

    # Micro-audience shift: tech/science skews slightly more skeptical/expert
    expert_boost = 0.06 if niche in ("tech_ai", "science_explainer") else 0.0
    scroller_boost = 0.05 if niche in ("business_finance", "turkish_edu_tech") else 0.0

    personas: list[PersonaAgent] = []
    for p in DEFAULT_PERSONAS:
        w = p.weight
        if p.id == "niche_expert":
            w += expert_boost
        elif p.id == "late_night_scroller":
            w += scroller_boost
        personas.append(
            PersonaAgent(
                id=p.id,
                name=p.name,
                label_tr=p.label_tr,
                theta_click=round(p.theta_click + shift, 4),
                tau_temp=round(max(0.4, p.tau_temp * t_scale), 4),
                attention_budget_s=p.attention_budget_s,
                lambda_fatigue=p.lambda_fatigue,
                alpha_skepticism=p.alpha_skepticism,
                min_pacing_beats_per_min=p.min_pacing_beats_per_min,
                novelty_pref=p.novelty_pref,
                weight=w,
                description_tr=p.description_tr,
            )
        )

    total_w = sum(p.weight for p in personas)
    for p in personas:
        p.weight = round(p.weight / total_w, 4)

    return personas, cal
