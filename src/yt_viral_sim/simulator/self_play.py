"""Moonshot: Adversarial Self-Play Arena — Creator Mutator vs. Anti-Goodhart Critic."""

from __future__ import annotations

import os
from typing import Any

from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.models.pairwise_ranker import PairwiseViralityRanker
from yt_viral_sim.simulator.comment_debate import simulate_comment_debate
from yt_viral_sim.simulator.feed_arena import simulate_feed_arena
from yt_viral_sim.simulator.retention_hazard import simulate_retention_hazard

MUTATION_TEMPLATES_EN = [
    ("Curiosity Mechanism", "Why {topic} Is Quietly Changing Everything", "{topic} breaks every old rule — and here is the exact mechanism nobody talks about. Look at the data from our first test."),
    ("Contrarian Debate", "Stop Doing {topic} Like This (The Data Proves Why)", "Everyone tells you to follow the standard {topic} playbook, which is wrong. We tested both approaches side by side — the numbers tell a different story."),
    ("Specificity + Stakes", "I Tested {topic} for 30 Days: The 3x Outlier Formula", "Instead of guessing, we measured {topic} across 50 real runs and found a 3x difference. Here are the exact 3 levers that worked."),
    ("Hidden Flaw Warning", "The Hidden Flaw Inside {topic} (Before You Waste Time)", "Most people miss the critical failure mode in {topic} until it is too late. Let us break down the real risk and how to fix it."),
    ("Clickbait Slop Control", "YOU WON'T BELIEVE WHAT HAPPENED WITH {topic}!!!", "Hey guys welcome back to my channel! Make sure to subscribe and hit the bell before we talk about {topic} today."),
    ("Plain Baseline Control", "An Overview and Guide to {topic}", "Today we will review basic concepts of {topic}. First let us look at the history and general definitions."),
]

MUTATION_TEMPLATES_TR = [
    ("Merak Mekanizması", "{topic} Aslında Nasıl Çalışıyor? (Kimsenin Görmediği Detay)", "{topic} bildiğiniz bütün kuralları sessizce değiştiriyor. İşte ilk testlerden çıkan somut veri ve mekanizma."),
    ("Karşıt Tez & Tartışma", "{topic} Hakkında Herkesin Yanıldığı 3 Kritik Gerçek", "Standart {topic} tavsiyeleri neden işe yaramıyor? İki yöntemi yan yana ölçtük; sonuçlar herkesi şaşırttı."),
    ("Sayısal İspat + Vaka", "30 Gün Boyunca {topic} Test Ettim: 3 Kat Fark Yaratan Formül", "Tahmin yürütmek yerine {topic} üzerine gerçek veri topladık ve %300 performans farkı yaratan yapıyı bulduk."),
    ("Kayıp & Tuzak Uyarısı", "{topic} Tuzağına Düşmeyin: Gizli Risk ve Çözümü", "Çoğu kişi {topic} konusunda aynı kritik hatayı yapıyor. Rakamlarla gerçek riski ve çözümünü inceleyelim."),
    ("Clickbait Tuzak Kontrolü", "{topic} İLE ŞOK OLACAKSINIZ SAKIN İZLEMEYİN!!!", "Merhaba arkadaşlar kanalıma hoş geldiniz! Videoya geçmeden önce abone olmayı unutmayın, bugün biraz sohbet edeceğiz."),
    ("Düz Başlık Kontrolü", "{topic} Nedir ve Genel Bakış Rehberi", "Bugün sizlerle {topic} hakkında genel bir inceleme yapacağız. Önce temel tanımlarla başlayalım."),
]


def _maybe_llm_mutations(topic: str, niche: str, language: str) -> list[tuple[str, str, str]]:
    """Optionally enrich candidates via Gemini/OpenAI if key is set; gracefully empty if offline."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return []
    # Keep fast & optional without forcing extra dependencies
    return []


def run_self_play_tournament(
    store: DuckDBStore,
    topic: str,
    niche: str = "tech_ai",
    fmt: str = "long_form",
    language: str = "auto",
    image_path: str | None = None,
    image_bytes: bytes | None = None,
    ranker: PairwiseViralityRanker | None = None,
) -> dict[str, Any]:
    """Generate packaging+hook mutations and pit them against Feed Arena + Anti-Goodhart Critic."""
    active_ranker = ranker or PairwiseViralityRanker.load() or PairwiseViralityRanker()
    traps = store.get_false_positive_traps(niche=niche)

    if language == "auto":
        is_tr = niche.startswith("turkish") or any(c in topic for c in "ğüşöçıİĞÜŞÖÇ")
        lang = "tr" if is_tr else "en"
    else:
        lang = language

    templates = MUTATION_TEMPLATES_TR if lang == "tr" else MUTATION_TEMPLATES_EN
    candidates = [
        (archetype, t_tmpl.format(topic=topic.strip()), h_tmpl.format(topic=topic.strip()))
        for archetype, t_tmpl, h_tmpl in templates
    ]
    candidates.extend(_maybe_llm_mutations(topic, niche, lang))

    leaderboard: list[dict[str, Any]] = []
    for archetype, cand_title, cand_hook in candidates:
        arena = simulate_feed_arena(
            store=store,
            title=cand_title,
            niche=niche,
            fmt=fmt,
            image_path=image_path,
            image_bytes=image_bytes,
            ranker=active_ranker,
            include_heatmap=False,
        )
        ret = simulate_retention_hazard(title=cand_title, script=cand_hook, niche=niche, fmt=fmt)
        debate = simulate_comment_debate(title=cand_title, script=cand_hook)

        # False-positive trap penalty if title overlaps with known failed hype traps
        trap_penalty = 0.0
        cand_words = set(cand_title.lower().split())
        for tr in traps:
            tr_words = set(tr["title"].lower().split())
            if cand_words and tr_words:
                overlap = len(cand_words & tr_words) / max(len(cand_words | tr_words), 1)
                if overlap > 0.45:
                    trap_penalty = max(trap_penalty, 12.0)

        # Critic Composite Score (rewards win-rate + retention + epistemic value + safe debate; penalizes regret & traps)
        win_rate = arena["win_rate_pct"]
        ret_30 = ret["retention_30s_pct"]
        regret_pct = arena["regret_risk_pct"]
        epistemic_bonus = 8.0 if ret["epistemic_audit"]["passed"] else -14.0
        debate_bonus = debate["epistemic_tension_score"] * 10.0 * debate["brand_safety_score"]

        critic_score = round(
            0.42 * win_rate
            + 0.38 * ret_30
            + epistemic_bonus
            + debate_bonus
            - 0.45 * regret_pct
            - trap_penalty,
            2,
        )

        penalties: list[str] = []
        if not ret["epistemic_audit"]["passed"]:
            penalties.append("Epistemic Value Veto (-14)")
        if regret_pct > 45.0:
            penalties.append(f"Yüksek Pişmanlık Riski (-{round(0.45 * regret_pct, 1)})")
        if trap_penalty > 0:
            penalties.append(f"False-Positive Tuzak Cezası (-{trap_penalty})")

        leaderboard.append(
            {
                "archetype": archetype,
                "title": cand_title,
                "opening_hook": cand_hook,
                "critic_score": critic_score,
                "arena_win_rate_pct": win_rate,
                "predicted_browse_ctr_pct": arena["predicted_browse_ctr_pct"],
                "retention_30s_pct": ret_30,
                "regret_risk_pct": regret_pct,
                "epistemic_passed": ret["epistemic_audit"]["passed"],
                "comment_velocity_tier": debate["velocity_tier"],
                "penalties": penalties,
            }
        )

    leaderboard.sort(key=lambda x: x["critic_score"], reverse=True)
    return {
        "topic": topic,
        "niche": niche,
        "format": fmt,
        "language": lang,
        "winner": leaderboard[0] if leaderboard else None,
        "candidates": leaderboard,
    }
