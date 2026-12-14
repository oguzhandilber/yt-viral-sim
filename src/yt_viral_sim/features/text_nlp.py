"""Bilingual (EN + TR) NLP feature extraction for titles, curiosity gaps, and anti-Goodhart overkill."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

TEXT_FEATURE_NAMES = [
    "title_char_len",
    "title_word_count",
    "title_optimal_len_score",
    "title_upper_ratio",
    "title_has_digit",
    "title_specificity_score",
    "title_curiosity_gap_score",
    "title_contradiction_score",
    "title_urgency_negative_score",
    "title_personal_stake_score",
    "title_clickbait_overkill",
    "title_action_experiment_score",
    "title_time_scale_score",
    "title_mystery_punct_score",
    "title_meta_insider_penalty",
    "title_macro_hook_score",
]

CURIOSITY_TOKENS = {
    "why",
    "how",
    "secret",
    "hidden",
    "truth",
    "nobody",
    "actually",
    "weird",
    "real",
    "mystery",
    "inside",
    "untold",
    "neden",
    "nasıl",
    "gizli",
    "gerçek",
    "kimse",
    "aslında",
    "tuhaf",
    "perde",
    "ardındaki",
    "ispat",
}

CONTRADICTION_TOKENS = {
    "lie",
    "wrong",
    "myth",
    "stop",
    "never",
    "broken",
    "dead",
    "myth",
    "instead",
    "breaks",
    "yalan",
    "yanlış",
    "asla",
    "bitti",
    "öldü",
    "bozuk",
    "yerine",
    "değil",
}

URGENCY_NEGATIVE_TOKENS = {
    "warning",
    "mistake",
    "trap",
    "fail",
    "worst",
    "danger",
    "crisis",
    "crash",
    "flaw",
    "risk",
    "lose",
    "hata",
    "tuzak",
    "tehlike",
    "kriz",
    "çöküş",
    "kayıp",
    "uyarı",
    "dikkat",
    "imkansız",
}

PERSONAL_TOKENS = {
    "you",
    "your",
    "we",
    "i",
    "sen",
    "senin",
    "biz",
    "ben",
    "sizin",
}

CLICKBAIT_SPAM_PHRASES = (
    "you won't believe",
    "gone wrong",
    "shocking",
    "insane!!!",
    "watch before deleted",
    "inanamayacaksınız",
    "şok olacaksınız",
    "sakın izleme",
    "yok artık",
)


_META_INSIDER_RE = re.compile(
    r"\b(new channel|trying something new|working on|q&a|update|episode|part \d+|podcast|recap|stream|talking|with [A-Z][a-z]+ [A-Z][a-z]+|sohbet|duyuru|özet|bölüm)\b",
    re.IGNORECASE,
)
_MACRO_HOOK_RE = re.compile(
    r"\b(ai|chatgpt|iphone|quantum|universe|brain|china|fascism|billion|million|terrifying|insane|secret|truth|impossible|forever|everything|everyone|nobody|ölüm|yapay zeka|evren|beyin|neden)\b",
    re.IGNORECASE,
)


def extract_text_features(title: str) -> dict[str, float]:
    """Extract structured title psychology, specificity, and clickbait-overkill signals."""
    t = (title or "").strip()
    chars = len(t)
    words = re.findall(r"[\w']+", t.lower(), flags=re.UNICODE)
    word_count = len(words)

    # Sweet spot for feed legibility is 38-65 chars
    if chars == 0:
        opt_len = 0.0
    elif 38 <= chars <= 65:
        opt_len = 1.0
    else:
        dist = min(abs(chars - 38), abs(chars - 65))
        opt_len = max(0.0, 1.0 - dist / 45.0)

    alpha_chars = [c for c in t if c.isalpha()]
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / max(len(alpha_chars), 1)

    has_digit = 1.0 if re.search(r"\d", t) else 0.0
    specificity_hits = len(re.findall(r"(\d+%|\$\d+|\d+x|\d+\s?(hours|days|years|saat|gün|yıl|sn|saniye))", t.lower()))
    specificity_score = min(1.0, 0.45 * has_digit + 0.35 * specificity_hits)

    word_set = set(words)
    curiosity_hits = len(word_set & CURIOSITY_TOKENS) + (1 if "?" in t else 0)
    curiosity_score = min(1.0, curiosity_hits / 3.0)

    contradiction_hits = len(word_set & CONTRADICTION_TOKENS)
    contradiction_score = min(1.0, contradiction_hits / 2.0)

    urgency_hits = len(word_set & URGENCY_NEGATIVE_TOKENS)
    urgency_score = min(1.0, urgency_hits / 2.0)

    personal_hits = len(word_set & PERSONAL_TOKENS)
    personal_score = min(1.0, personal_hits / 2.0)

    # Anti-Goodhart overkill: ALL CAPS abuse, !!!/???, spammy phrases
    exclamations = t.count("!") + max(0, t.count("?") - 1)
    spam_hits = sum(1 for p in CLICKBAIT_SPAM_PHRASES if p in t.lower())
    overkill = min(
        1.0,
        max(0.0, (upper_ratio - 0.35) * 1.5) + 0.25 * min(exclamations, 3) + 0.45 * spam_hits,
    )

    # First-person action/experiment hooks + time/magnitude scale + suspense punctuation
    lower_t = t.lower()
    action_phrases = (
        "i built",
        "i tested",
        "i tried",
        "i finally",
        "i spent",
        "we built",
        "we tested",
        "test ettim",
        "denedim",
        "yaptım",
        "inşa ettim",
        "inceledim",
    )
    action_score = min(1.0, sum(0.6 for p in action_phrases if p in lower_t))
    scale_hits = len(
        re.findall(
            r"(\d+\s?(seconds?|minutes?|hours?|days?|weeks?|months?|years?|saniye|dakika|saat|gün|yıl|milyon|billion|million|bin)|\$\d+)",
            lower_t,
        )
    )
    time_scale_score = min(1.0, scale_hits * 0.5)
    mystery_punct_score = min(
        1.0,
        (0.45 if "..." in t else 0.0)
        + (0.35 if ":" in t else 0.0)
        + (0.45 if ("(" in t and ")" in t) else 0.0),
    )
    meta_insider_penalty = 1.0 if _META_INSIDER_RE.search(t) else 0.0
    macro_hook_score = min(1.0, len(_MACRO_HOOK_RE.findall(t)) * 0.5)

    return {
        "title_char_len": float(chars),
        "title_word_count": float(word_count),
        "title_optimal_len_score": round(opt_len, 4),
        "title_upper_ratio": round(upper_ratio, 4),
        "title_has_digit": has_digit,
        "title_specificity_score": round(specificity_score, 4),
        "title_curiosity_gap_score": round(curiosity_score, 4),
        "title_contradiction_score": round(contradiction_score, 4),
        "title_urgency_negative_score": round(urgency_score, 4),
        "title_personal_stake_score": round(personal_score, 4),
        "title_clickbait_overkill": round(overkill, 4),
        "title_action_experiment_score": round(action_score, 4),
        "title_time_scale_score": round(time_scale_score, 4),
        "title_mystery_punct_score": round(mystery_punct_score, 4),
        "title_meta_insider_penalty": meta_insider_penalty,
        "title_macro_hook_score": round(macro_hook_score, 4),
    }


class TitleSemanticEmbedder:
    """Lightweight TF-IDF + SVD embedder for title novelty and promise-to-script matching."""

    def __init__(self, n_components: int = 12) -> None:
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=400, lowercase=True)
        self.svd: TruncatedSVD | None = None
        self.fitted = False

    def fit(self, titles: Iterable[str]) -> "TitleSemanticEmbedder":
        docs = [t.strip() for t in titles if t and t.strip()]
        if len(docs) < 4:
            self.fitted = False
            return self
        mat = self.vectorizer.fit_transform(docs)
        max_k = min(self.n_components, mat.shape[0] - 1, mat.shape[1] - 1)
        if max_k >= 2:
            self.svd = TruncatedSVD(n_components=max_k, random_state=42)
            self.svd.fit(mat)
            self.fitted = True
        else:
            self.fitted = False
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        docs = [t.strip() for t in texts]
        if not self.fitted or self.svd is None:
            return np.zeros((len(docs), self.n_components), dtype=np.float32)
        mat = self.vectorizer.transform(docs)
        emb = self.svd.transform(mat)
        # Pad to fixed width if n_components was clamped
        out = np.zeros((len(docs), self.n_components), dtype=np.float32)
        out[:, : emb.shape[1]] = emb
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
        return out / norms

    def cosine_match(self, text_a: str, text_b: str) -> float:
        """Hybrid lexical + semantic match between title promise and script opening."""
        words_a = set(re.findall(r"[\w']+", text_a.lower())) - {"the", "a", "an", "is", "in", "of", "to", "ve", "bir", "bu"}
        words_b = set(re.findall(r"[\w']+", text_b.lower())) - {"the", "a", "an", "is", "in", "of", "to", "ve", "bir", "bu"}
        if not words_a or not words_b:
            return 0.0
        jaccard_recall = len(words_a & words_b) / max(len(words_a), 1)
        if not self.fitted:
            return float(min(1.0, jaccard_recall * 1.4))
        embs = self.transform([text_a, text_b])
        cos = float(np.dot(embs[0], embs[1]))
        return float(np.clip(0.55 * min(1.0, jaccard_recall * 1.4) + 0.45 * max(0.0, cos), 0.0, 1.0))
