"""Moonshot: Comment-Section Polarization & Productive Epistemic Tension Simulator."""

from __future__ import annotations

import re
from typing import Any

DEBATE_TRIGGERS = (
    "myth",
    "wrong",
    "unpopular",
    "mistake",
    "better than",
    "replacing",
    "vs",
    "actually",
    "debate",
    "agree",
    "disagree",
    "yanlış",
    "abartılıyor",
    "yerini alacak",
    "sizce",
    "hangisi",
    "aslında",
    "tartışma",
    "hatalı",
    "karşılaştırma",
)

TRADEOFF_MARKERS = (
    "however",
    "on the other hand",
    "trade-off",
    "pros and cons",
    "depends",
    "but",
    "ancak",
    "öte yandan",
    "bedeli",
    "dezavantaj",
    "ama",
    "karşılığında",
)

TOXIC_RISK_MARKERS = (
    "hate",
    "stupid",
    "idiot",
    "scam all",
    "kill",
    "nefret",
    "aptal",
    "dolandırıcı",
    "linç",
)


def simulate_comment_debate(title: str, script: str = "") -> dict[str, Any]:
    """Predict comment velocity & reply-chain depth from Productive Epistemic Tension safely."""
    combined = f"{title} {script}".lower()
    words = re.findall(r"[\w']+", combined)

    debate_hits = sum(1 for tok in DEBATE_TRIGGERS if tok in combined)
    tradeoff_hits = sum(1 for tok in TRADEOFF_MARKERS if tok in combined)
    question_marks = combined.count("?")
    toxic_hits = sum(1 for tok in TOXIC_RISK_MARKERS if tok in combined)

    tension_score = min(
        1.0,
        0.22 * min(debate_hits, 3) + 0.18 * min(tradeoff_hits, 2) + 0.12 * min(question_marks, 2),
    )
    brand_safety = max(0.0, 1.0 - 0.35 * toxic_hits)

    # Realistic comments per 1,000 views benchmark (1.2 - 11.5)
    predicted_comments_per_1k = round(1.4 + 8.5 * tension_score * brand_safety, 2)

    if tension_score >= 0.60 and brand_safety >= 0.8:
        tier = "HIGH_DEBATE_VELOCITY"
        verdict = "Yüksek Tartışma Hızı: İki savunulabilir tez arası gerilim uzun yanıt zincirleri üretir."
    elif tension_score >= 0.35:
        tier = "MODERATE_DISCUSSION"
        verdict = "Orta Etkileşim: İzleyiciyi fikrini yazmaya iten 1-2 açık soru daha eklenebilir."
    else:
        tier = "PASSIVE_CONSUMPTION"
        verdict = "Pasif İzleme Riski: Yorum başlatacak karşıt iddia veya net taraf seçimi sorusu eksik."

    suggested_prompts = [
        "Videonun ortasında izleyiciden net seçim iste: 'Sizce hangisi uzun vadede kazanır — A mı B mi? Nedenini yoruma yazın.'",
        "Karşıt tezi dürüstçe savun ('Bunun en büyük karşı argümanı şu...') — uzman izleyicileri tartışmaya çeker.",
    ]

    return {
        "epistemic_tension_score": round(tension_score, 3),
        "brand_safety_score": round(brand_safety, 3),
        "predicted_comments_per_1k": predicted_comments_per_1k,
        "velocity_tier": tier,
        "verdict_tr": verdict,
        "suggested_debate_hooks": suggested_prompts,
    }
