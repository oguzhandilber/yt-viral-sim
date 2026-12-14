"""Position-Swapped Pairwise Packaging Judge (Gemini / OpenAI / Anthropic / Local Ollama / Offline)."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx


def _img_to_b64(image_path: str | Path | None = None, image_bytes: bytes | None = None) -> str:
    if image_bytes:
        return base64.b64encode(image_bytes).decode("ascii")
    if image_path and Path(image_path).exists():
        return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return ""


def _build_judge_prompt(first_pkg: dict[str, Any], second_pkg: dict[str, Any], niche: str) -> str:
    return (
        f"You are an expert YouTube packaging analyst in niche '{niche}'.\n"
        "Compare Package FIRST vs Package SECOND in a mobile YouTube Home feed.\n"
        f"FIRST: title={json.dumps(first_pkg['title'])}, ocr={json.dumps(first_pkg.get('ocr_text', ''))}, "
        f"blink_convergence={first_pkg.get('blink_pct', 50)}%, wiki_tam={first_pkg.get('wiki_tam', 0.0)}\n"
        f"SECOND: title={json.dumps(second_pkg['title'])}, ocr={json.dumps(second_pkg.get('ocr_text', ''))}, "
        f"blink_convergence={second_pkg.get('blink_pct', 50)}%, wiki_tam={second_pkg.get('wiki_tam', 0.0)}\n"
        "Respond strictly with JSON: "
        '{"winner":"FIRST"|"SECOND"|"TIE","prob_first_wins":0.0-1.0,"reason_tr":"short Turkish explanation"}'
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _detect_ollama_model() -> str | None:
    if os.environ.get("YT_SIM_DISABLE_NET") == "1":
        return None
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    try:
        r = httpx.get(f"{host}/api/tags", timeout=1.5)
        if r.status_code != 200:
            return None
        models = [m["name"] for m in r.json().get("models", [])]
        if not models:
            return None
        # Prefer vision-capable models if installed, otherwise fast qwen3:1.7b / qwen3:4b / qwen3:8b
        for pref in ("vl", "vision", "llava", "qwen3:1.7b", "qwen3:4b", "qwen3:8b"):
            for m in models:
                if pref in m.lower():
                    return m
        return models[0]
    except Exception:
        return None


def _call_single_pass(
    first_pkg: dict[str, Any],
    second_pkg: dict[str, Any],
    niche: str,
    backend: str,
    ollama_model: str | None = None,
) -> dict[str, Any] | None:
    prompt = _build_judge_prompt(first_pkg, second_pkg, niche)
    b64_1 = _img_to_b64(first_pkg.get("image_path"), first_pkg.get("image_bytes"))
    b64_2 = _img_to_b64(second_pkg.get("image_path"), second_pkg.get("image_bytes"))

    try:
        if backend == "gemini":
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            parts: list[dict[str, Any]] = [{"text": prompt}]
            if b64_1:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_1}})
            if b64_2:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_2}})
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}",
                json={"contents": [{"parts": parts}]},
                timeout=25.0,
            )
            if r.status_code == 200:
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                return _extract_json(txt)
        elif backend == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            if b64_1:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_1}"}})
            if b64_2:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_2}"}})
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": content}], "temperature": 0.1},
                timeout=25.0,
            )
            if r.status_code == 200:
                return _extract_json(r.json()["choices"][0]["message"]["content"])
        elif backend == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY")
            content_a: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for b64 in (b64_1, b64_2):
                if b64:
                    content_a.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
            r = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": str(key), "anthropic-version": "2023-06-01"},
                json={"model": "claude-3-5-sonnet-latest", "max_tokens": 300, "messages": [{"role": "user", "content": content_a}]},
                timeout=25.0,
            )
            if r.status_code == 200:
                return _extract_json(r.json()["content"][0]["text"])
        elif backend == "ollama" and ollama_model:
            host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            msg: dict[str, Any] = {"role": "user", "content": prompt}
            if any(k in ollama_model.lower() for k in ("vl", "vision", "llava")):
                imgs = [b for b in (b64_1, b64_2) if b]
                if imgs:
                    msg["images"] = imgs
            r = httpx.post(
                f"{host}/api/chat",
                json={"model": ollama_model, "messages": [msg], "stream": False, "think": False, "options": {"temperature": 0.1}},
                timeout=35.0,
            )
            if r.status_code == 200:
                return _extract_json(r.json().get("message", {}).get("content", ""))
    except Exception:
        return None
    return None


def _offline_judge_score(pkg: dict[str, Any]) -> float:
    return (
        0.45 * float(pkg.get("ranker_utility", 0.0))
        + 0.25 * (float(pkg.get("blink_pct", 50.0)) / 100.0)
        + 0.20 * float(pkg.get("ocr_info_gain", 0.0))
        + 0.15 * min(1.0, float(pkg.get("wiki_tam", 0.0)) / 10.0)
        - 0.40 * (float(pkg.get("regret_pct", 25.0)) / 100.0)
    )


def judge_package_pair(
    pkg_a: dict[str, Any],
    pkg_b: dict[str, Any],
    niche: str = "general",
    prefer_local_ollama: bool = True,
) -> dict[str, Any]:
    """Run Position-Swapped (A vs B and B vs A) Pairwise Packaging Judge."""
    backend = "offline_multimodal_fallback"
    ollama_model = None
    if os.environ.get("YT_SIM_DISABLE_NET") != "1":
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            backend = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            backend = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            backend = "anthropic"
        elif prefer_local_ollama:
            ollama_model = _detect_ollama_model()
            if ollama_model:
                backend = f"ollama:{ollama_model}"

    if backend != "offline_multimodal_fallback":
        b_type = "ollama" if backend.startswith("ollama:") else backend
        p1 = _call_single_pass(pkg_a, pkg_b, niche, b_type, ollama_model=ollama_model)
        p2 = _call_single_pass(pkg_b, pkg_a, niche, b_type, ollama_model=ollama_model)
        if p1 and p2:
            prob_a_1 = float(p1.get("prob_first_wins", 0.5))
            prob_a_2 = 1.0 - float(p2.get("prob_first_wins", 0.5))
            prob_a = round((prob_a_1 + prob_a_2) / 2.0, 4)
            w1 = str(p1.get("winner", "TIE")).upper()
            w2 = str(p2.get("winner", "TIE")).upper()
            consistent = (w1 == "FIRST" and w2 == "SECOND") or (w1 == "SECOND" and w2 == "FIRST")
            winner = "A" if prob_a >= 0.54 else ("B" if prob_a <= 0.46 else "TIE")
            return {
                "judge_backend": backend,
                "winner": winner,
                "prob_a_wins": prob_a,
                "position_consistent": consistent,
                "reasoning_tr": str(p1.get("reason_tr") or "Pozisyon-takaslı VLM/LLM karşılaştırması tamamlandı."),
            }

    # Deterministic position-invariant fallback using Ranker + Blink + OCR Info Gain + External Demand
    sa = _offline_judge_score(pkg_a)
    sb = _offline_judge_score(pkg_b)
    diff = max(-6.0, min(6.0, (sa - sb) * 3.0))
    import math

    prob_a = round(1.0 / (1.0 + math.exp(-diff)), 4)
    winner = "A" if prob_a >= 0.54 else ("B" if prob_a <= 0.46 else "TIE")
    return {
        "judge_backend": "offline_multimodal_fallback",
        "winner": winner,
        "prob_a_wins": prob_a,
        "position_consistent": True,
        "reasoning_tr": (
            f"Offline multimodal hakem: Paket {'A' if winner == 'A' else 'B'} "
            f"(Ranker + 200ms Blink + OCR Bilgi Kazancı + Dış Talep) skoruyla öne geçti "
            f"(Skor A={sa:.2f} vs B={sb:.2f})."
        ),
    }
