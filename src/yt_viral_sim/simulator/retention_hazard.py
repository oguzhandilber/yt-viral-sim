"""1-Second Discrete-Time Retention Hazard Simulator & Synthetic Viewer Exit Interviews."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from yt_viral_sim.features.semantic_onnx import SemanticONNXEngine
from yt_viral_sim.features.text_nlp import TitleSemanticEmbedder
from yt_viral_sim.models.heatmap_retention import CrowdHeatmapRetentionModel
from yt_viral_sim.simulator.personas import get_calibrated_personas

SLOW_INTRO_PATTERNS = (
    "hey guys",
    "welcome back to my channel",
    "before we start",
    "make sure to subscribe",
    "hit the bell",
    "today we are going to talk about",
    "merhaba arkadaşlar",
    "kanalıma hoş geldiniz",
    "abone olmayı unutmayın",
    "bugün sizlerle",
    "videoya geçmeden önce",
    "beğenip yorum yapmayı",
)

REHOOK_MARKERS = (
    "?",
    "but here's the catch",
    "however",
    "until",
    "plot twist",
    "what happened next",
    "proof",
    "data",
    "experiment",
    "ama işin sırrı",
    "ancak",
    "ta ki",
    "fakat",
    "işte kanıt",
    "deney",
    "rakamlar",
    "neden mi",
    "aslında",
)

EVIDENCE_MARKERS = (
    "%",
    "$",
    "data",
    "study",
    "test",
    "proof",
    "measured",
    "chart",
    "result",
    "ispat",
    "veri",
    "deney",
    "test",
    "sonuç",
    "ölçtük",
    "milyon",
    "bin",
)


def _split_script_into_slices(script: str, fmt: str = "long_form") -> list[dict[str, Any]]:
    """Convert raw script (with optional [0:15] or [VISUAL:] cues) into 1-second slices (~2.5 words/sec)."""
    raw = (script or "").strip()
    if not raw:
        raw = "No script provided."

    # Normalize lines and extract visual cues
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
    slices: list[dict[str, Any]] = []
    t = 0
    for sent in sentences:
        has_visual_cue = bool(re.search(r"\[.*?(VISUAL|CUT|B-ROLL|CHART|SFX|ZOOM|GRAFİK).*?\]", sent, re.IGNORECASE))
        clean = re.sub(r"\[.*?\]", "", sent).strip()
        words = clean.split()
        dur_s = max(2, int(round(len(words) / 2.5))) if words else 2
        lower = clean.lower()
        has_slow_intro = any(p in lower for p in SLOW_INTRO_PATTERNS)
        has_rehook = any(m in lower for m in REHOOK_MARKERS)
        has_evidence = any(e in lower for e in EVIDENCE_MARKERS) or bool(re.search(r"\d+", clean))

        for offset in range(dur_s):
            slices.append(
                {
                    "t": t,
                    "text": clean,
                    "is_beat_start": offset == 0,
                    "has_visual_cue": has_visual_cue and offset == 0,
                    "has_slow_intro": has_slow_intro,
                    "has_rehook": has_rehook and offset == 0,
                    "has_evidence": has_evidence,
                }
            )
            t += 1

    max_len = 75 if fmt == "shorts" else 360
    return slices[:max_len]


def _generate_exit_quote(
    persona_id: str,
    persona_label: str,
    t_exit: int,
    window_text: str,
    reason_code: str,
) -> str:
    snippet = window_text[:90].strip()
    if reason_code == "SLOW_INTRO":
        return f"'{snippet}...' — {t_exit}. saniyede hâlâ kanal girişi/abone çağrısı var; başlıkta vaat edilen konu başlamadı, çıktım."
    if reason_code == "PROMISE_GAP":
        return f"'{snippet}...' — İlk 25 saniye başlığın ana vaadiyle bağ kurmuyor; klik-tuzak hissi verdi."
    if reason_code == "DEAD_ZONE":
        return f"'{snippet}...' — 10+ saniyedir yeni veri, görsel kırılım veya re-hook gelmedi; tempo düştü ({persona_label})."
    if reason_code == "SWIPE_HAZARD":
        return f"İlk 3 saniyede ani görsel/bilişsel kanca yok ('{snippet}...'), Shorts akışında hemen kaydırdım."
    return f"{t_exit}. saniyede dikkat bütçem tükendi ('{snippet}...'); somut kanıt eksik."


def simulate_retention_hazard(
    title: str,
    script: str,
    niche: str = "tech_ai",
    fmt: str = "long_form",
) -> dict[str, Any]:
    """Simulate 1-second survival curve S(t) per persona, drop-off spikes, and synthetic exit interviews."""
    personas, _ = get_calibrated_personas(niche=niche)
    slices = _split_script_into_slices(script, fmt=fmt)
    total_s = len(slices)

    embedder = TitleSemanticEmbedder(n_components=8)
    corpus = [title] + list({sl["text"] for sl in slices if sl["text"]})
    embedder.fit(corpus)

    opening_text = " ".join(sl["text"] for sl in slices[: min(30, total_s)] if sl["is_beat_start"])
    if not opening_text:
        opening_text = slices[0]["text"]
    lexical_match = embedder.cosine_match(title, opening_text)

    # Upgrade promise_match with Multilingual Semantic similarity + Storytelling Cold-Open credit
    onnx = SemanticONNXEngine.get()
    story_tension = 0.0
    if onnx.is_enabled():
        sem_sigs = onnx.extract_spoken_hook_signals(title, opening_text)
        sem_match = max(0.0, float(sem_sigs.get("spoken_hook_title_semantic", 0.0)))
        story_tension, _ = onnx.compute_story_tension(opening_text)
        promise_match_0_30 = float(np.clip(0.30 * lexical_match + 0.70 * min(1.0, sem_match * 1.45), 0.0, 1.0))
    else:
        promise_match_0_30 = lexical_match

    # Narrative cold-open detector: vivid scene/stakes without 'welcome back / subscribe' slow intro
    has_opening_slow_intro = any(sl["has_slow_intro"] for sl in slices[: min(30, total_s)])
    narrative_markers = any(sl["has_rehook"] or sl["has_evidence"] for sl in slices[: min(30, total_s)])
    is_story_cold_open = (not has_opening_slow_intro) and (story_tension >= 0.12 or narrative_markers)
    effective_opening_hook = min(1.0, promise_match_0_30 + (0.28 if is_story_cold_open else 0.0))

    first_60_text = " ".join(sl["text"] for sl in slices[: min(60, total_s)] if sl["is_beat_start"])
    evidence_count_60 = sum(1 for sl in slices[: min(60, total_s)] if sl["is_beat_start"] and sl["has_evidence"])
    rehook_count = sum(1 for sl in slices if sl["has_rehook"])
    visual_cue_count = sum(1 for sl in slices if sl["has_visual_cue"])

    # Compute per-second structural flags (DeadZone if >10s since last re-hook/visual cue)
    last_stim_t = 0
    for sl in slices:
        t = sl["t"]
        if sl["has_rehook"] or sl["has_visual_cue"] or sl["has_evidence"]:
            last_stim_t = t
        sl["dead_zone"] = (t - last_stim_t) >= 10
        sl["local_match"] = embedder.cosine_match(title, sl["text"])

    curves: dict[str, list[float]] = {}
    hazard_series: list[float] = np.zeros(total_s, dtype=np.float64).tolist()
    weighted_curve = np.zeros(total_s, dtype=np.float64)

    for p in personas:
        s_curr = 1.0
        p_curve: list[float] = []
        for sl in slices:
            t = sl["t"]
            # Base hazard calibrated to realistic ~55-70% 30s retention
            if fmt == "shorts":
                base_h = 0.022 if t < 3 else 0.009
            else:
                base_h = 0.014 if t < 30 else 0.0038

            promise_gap_pen = max(0.0, 0.42 - effective_opening_hook) * 0.038 if t < 30 else 0.0
            story_credit = 0.0035 if (t < 30 and is_story_cold_open) else 0.0
            slow_intro_pen = 0.036 if (t < 35 and sl["has_slow_intro"]) else 0.0
            dead_zone_pen = 0.012 * (1.0 + p.lambda_fatigue) if sl["dead_zone"] else 0.0
            budget_pen = 0.008 if t > p.attention_budget_s else 0.0
            rehook_bonus = 0.008 if (sl["has_rehook"] or sl["has_visual_cue"]) else 0.0
            evidence_bonus = 0.004 * p.alpha_skepticism if sl["has_evidence"] else 0.0

            if p.id == "skeptical_nonsub" and t < 20 and not sl["has_evidence"]:
                base_h *= p.alpha_skepticism * 0.85

            h_t = float(
                np.clip(
                    base_h
                    + promise_gap_pen
                    + slow_intro_pen
                    + dead_zone_pen
                    + budget_pen
                    - rehook_bonus
                    - evidence_bonus
                    - story_credit,
                    0.0005,
                    0.16,
                )
            )
            s_curr = s_curr * (1.0 - h_t)
            p_curve.append(round(s_curr * 100.0, 2))
            hazard_series[t] += p.weight * h_t
            weighted_curve[t] += p.weight * s_curr * 100.0

        curves[p.id] = p_curve

    avg_curve = [round(float(x), 2) for x in weighted_curve]
    ret_3s = avg_curve[min(2, total_s - 1)] if total_s else 0.0
    ret_30s = avg_curve[min(29, total_s - 1)] if total_s else 0.0
    avd_pct = round(float(np.mean(avg_curve)), 1) if avg_curve else 0.0
    avd_s = round(total_s * (avd_pct / 100.0), 1)

    # Epistemic Value Auditor (Anti-Goodhart): penalize stalling without concrete payoff in first 60s
    epistemic_score = min(1.0, 0.45 * promise_match_0_30 + 0.20 * min(evidence_count_60, 3) + 0.15 * min(rehook_count, 2))
    epistemic_pass = epistemic_score >= 0.45 and evidence_count_60 >= 1

    # Shorts-specific physics: ScrollStop & Loop Seam Continuity
    first_line = slices[0]["text"] if slices else ""
    last_line = slices[-1]["text"] if slices else ""
    loop_seam = embedder.cosine_match(first_line, last_line) if total_s > 4 else 0.25
    loop_rate_pct = round(float(np.clip(18.0 + 55.0 * loop_seam, 8.0, 75.0)), 1) if fmt == "shorts" else 0.0
    viewed_rate_pct = round(float(np.clip(ret_3s * 0.92, 25.0, 94.0)), 1) if fmt == "shorts" else 0.0

    # Find top 3 drop-off spikes and generate synthetic viewer exit interviews
    spike_candidates = sorted(
        [(i, hazard_series[i], slices[i]) for i in range(total_s)],
        key=lambda x: x[1],
        reverse=True,
    )
    selected_spikes: list[tuple[int, float, dict[str, Any]]] = []
    for cand in spike_candidates:
        if all(abs(cand[0] - s[0]) >= 10 for s in selected_spikes):
            selected_spikes.append(cand)
        if len(selected_spikes) >= 3:
            break

    exit_interviews: list[dict[str, Any]] = []
    persona_cycle = [p for p in personas]
    for idx, (t_star, h_val, sl) in enumerate(selected_spikes):
        win_start = max(0, t_star - 8)
        window_txt = " ".join(
            dict.fromkeys(slices[j]["text"] for j in range(win_start, min(total_s, t_star + 2)))
        )
        if fmt == "shorts" and t_star < 4:
            code = "SWIPE_HAZARD"
        elif sl["has_slow_intro"]:
            code = "SLOW_INTRO"
        elif t_star < 30 and promise_match_0_30 < 0.35:
            code = "PROMISE_GAP"
        elif sl["dead_zone"]:
            code = "DEAD_ZONE"
        else:
            code = "EVIDENCE_GAP"

        p = persona_cycle[idx % len(persona_cycle)]
        exit_interviews.append(
            {
                "t_exit_s": t_star,
                "hazard_pct": round(h_val * 100.0, 2),
                "persona_id": p.id,
                "persona_label": p.label_tr,
                "trigger_code": code,
                "window_excerpt": window_txt[:140],
                "quote": _generate_exit_quote(p.id, p.label_tr, t_star, window_txt, code),
            }
        )

    hm_model = CrowdHeatmapRetentionModel.load()
    crowd_pred = hm_model.predict(title, opening_text, float(total_s)) if hm_model is not None else None

    return {
        "title": title,
        "format": fmt,
        "duration_s": total_s,
        "retention_3s_pct": ret_3s,
        "retention_30s_pct": ret_30s,
        "avg_percentage_viewed": avd_pct,
        "estimated_avd_s": avd_s,
        "promise_match_0_30": round(promise_match_0_30, 3),
        "story_cold_open_detected": bool(is_story_cold_open),
        "story_tension_score": round(story_tension, 3),
        "crowd_heatmap_prediction": crowd_pred,
        "dead_zone_seconds": sum(1 for sl in slices if sl["dead_zone"]),
        "rehook_count": rehook_count,
        "visual_cue_count": visual_cue_count,
        "epistemic_audit": {
            "score": round(epistemic_score, 3),
            "passed": epistemic_pass,
            "evidence_count_60s": evidence_count_60,
            "verdict_tr": (
                "İlk 60sn içinde somut kanıt/değer teslim ediliyor (Goodhart koruması geçti)."
                if epistemic_pass
                else "UYARI: İlk 60sn'de başlık vaadini karşılayan somut veri/kanıt eksik; izleyici pişmanlığı riski yüksek!"
            ),
        },
        "shorts_physics": {
            "viewed_vs_swiped_pct": viewed_rate_pct,
            "loop_seam_continuity": round(loop_seam, 3),
            "predicted_loop_rate_pct": loop_rate_pct,
        },
        "avg_curve": avg_curve,
        "persona_curves": curves,
        "exit_interviews": exit_interviews,
    }
