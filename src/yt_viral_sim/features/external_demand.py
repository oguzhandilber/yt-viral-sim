"""Zero-leakage Historical Wikipedia TAM/Trend + Live YouTube Autocomplete External Demand."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np

from yt_viral_sim.config import DEMAND_CACHE_PATH, ensure_dirs

EXTERNAL_DEMAND_FEATURE_NAMES = [
    "ext_wiki_log_tam",
    "ext_wiki_trend_spike",
]

_STOP_WORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "from", "by", "about", "into", "inside",
    "why", "how", "what", "when", "where", "who", "which", "is", "are", "was", "were", "be", "been", "this",
    "that", "these", "those", "my", "your", "our", "we", "i", "you", "they", "it", "its", "all", "new",
    "real", "true", "actually", "quietly", "finally", "insane", "weird", "weirder", "terrifying", "most",
    "best", "worst", "every", "nobody", "everyone", "everything", "never", "stop", "explained", "impressions",
    "review", "tested", "tried", "built", "making", "made", "full", "guide", "part", "episode", "video",
    "neden", "nasıl", "nedir", "için", "ile", "bir", "bu", "şu", "ve", "veya", "ama", "fakat", "aslında",
    "kimse", "herkes", "yeni", "gerçek", "daha", "en", "çok", "az", "mı", "mi", "mu", "mü", "olur", "ne",
}

_HEADERS = {"User-Agent": "yt-viral-sim/0.2 (https://github.com/oguzhandilber/yt-viral-sim)"}


def extract_search_query(title: str) -> str:
    """Isolate the cleanest 1-3 core entity/topic terms for Wikipedia & YouTube Autocomplete."""
    cleaned = re.sub(r"\(.*?\)|\[.*?\]", " ", title or "")
    tokens = re.findall(r"[\w']+", cleaned, flags=re.UNICODE)
    entities: list[str] = []
    regular: list[str] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower().strip("'")
        if len(low) <= 1 or low in _STOP_WORDS:
            continue
        if (tok[0].isupper() and idx > 0) or tok.isupper() or any(c.isdigit() for c in tok):
            if low not in [e.lower() for e in entities]:
                entities.append(tok)
        else:
            if low not in [r.lower() for r in regular]:
                regular.append(tok)

    # Prefer 2 crisp terms so Wikipedia search resolves the actual subject rather than obscure noise
    picked = entities[:2] if len(entities) >= 2 else (entities + regular)[:2]
    if not picked:
        picked = [t for t in tokens if len(t) > 2][:2]
    return " ".join(picked).strip()


class ExternalDemandClient:
    """Thread-safe disk-cached Wikipedia historical pageviews + YouTube autocomplete client."""

    _instance: "ExternalDemandClient | None" = None
    _singleton_lock = threading.Lock()

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = Path(cache_path) if cache_path else DEMAND_CACHE_PATH
        self._lock = threading.RLock()
        self._cache: dict[str, dict[str, Any]] = {"wiki": {}, "yt_suggest": {}}
        self._dirty = 0
        self._load_cache()

    @classmethod
    def get(cls) -> "ExternalDemandClient":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def is_enabled(self) -> bool:
        return os.environ.get("YT_SIM_DISABLE_NET", "0") != "1"

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                loaded = joblib.load(self.cache_path)
                if isinstance(loaded, dict):
                    self._cache["wiki"] = loaded.get("wiki", {})
                    self._cache["yt_suggest"] = loaded.get("yt_suggest", {})
            except Exception:
                pass

    def save_cache(self) -> None:
        with self._lock:
            if self._dirty == 0 and self.cache_path.exists():
                return
            ensure_dirs()
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self._cache, self.cache_path)
            self._dirty = 0

    def _resolve_wiki_article(self, client: httpx.Client, query: str, lang: str) -> tuple[str, str, bool]:
        """Returns (article_title, lang, ok_not_rate_limited)."""
        if not query:
            return "", lang, True
        url = f"https://{lang}.wikipedia.org/w/api.php"
        for attempt in range(2):
            try:
                r = client.get(
                    url,
                    params={"action": "query", "list": "search", "srsearch": query, "srlimit": 1, "format": "json"},
                    headers=_HEADERS,
                    timeout=7.0,
                )
                if r.status_code == 429:
                    import time
                    time.sleep(0.6 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    hits = r.json().get("query", {}).get("search", [])
                    if hits:
                        return str(hits[0]["title"]), lang, True
                    return "", lang, True
            except Exception:
                pass
        return "", lang, False

    def fetch_wiki_historical_demand(
        self,
        title: str,
        upload_date: str | None = None,
        lang: str = "en",
    ) -> dict[str, Any]:
        """Fetch strictly pre-upload [T-14d, T-1d] Wikipedia daily views (zero future leakage!)."""
        query = extract_search_query(title)
        if not query or not self.is_enabled():
            return {"entity": "", "mean_daily_views": 0.0, "ext_wiki_log_tam": 0.0, "ext_wiki_trend_spike": 0.0}

        if upload_date and len(upload_date) == 8:
            try:
                end_dt = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc) - timedelta(days=1)
            except ValueError:
                end_dt = datetime.now(timezone.utc) - timedelta(days=1)
        else:
            end_dt = datetime.now(timezone.utc) - timedelta(days=1)

        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        if end_dt > yesterday:
            end_dt = yesterday
        start_dt = end_dt - timedelta(days=13)
        start_s = start_dt.strftime("%Y%m%d")
        end_s = end_dt.strftime("%Y%m%d")

        ckey = f"{lang}|{query.lower()}|{start_s}|{end_s}"
        with self._lock:
            if ckey in self._cache["wiki"]:
                return self._cache["wiki"][ckey]

        res = {"entity": "", "mean_daily_views": 0.0, "ext_wiki_log_tam": 0.0, "ext_wiki_trend_spike": 0.0}
        cacheable = False
        try:
            with httpx.Client(timeout=8.0, follow_redirects=True) as client:
                article, art_lang, ok1 = self._resolve_wiki_article(client, query, lang if lang in ("en", "tr") else "en")
                if not article and ok1 and lang != "en":
                    article, art_lang, ok1 = self._resolve_wiki_article(client, query, "en")
                if not article and ok1 and " " in query:
                    # Fallback to single strongest token
                    article, art_lang, ok1 = self._resolve_wiki_article(client, query.split()[0], "en")
                cacheable = ok1
                if article:
                    slug = urllib.parse.quote(article.replace(" ", "_"), safe="")
                    pv_url = (
                        f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                        f"{art_lang}.wikipedia/all-access/user/{slug}/daily/{start_s}/{end_s}"
                    )
                    for attempt in range(2):
                        r = client.get(pv_url, headers=_HEADERS)
                        if r.status_code == 429:
                            import time
                            time.sleep(0.8 * (attempt + 1))
                            cacheable = False
                            continue
                        if r.status_code == 200:
                            items = r.json().get("items") or []
                            if items:
                                views = [float(it.get("views") or 0.0) for it in items]
                                mean_v = float(np.mean(views))
                                last_3 = float(np.mean(views[-3:])) if len(views) >= 3 else mean_v
                                prev_11 = float(np.mean(views[:-3])) if len(views) > 3 else mean_v
                                spike = float(np.clip(math.log((last_3 + 10.0) / (prev_11 + 10.0)), -2.0, 3.0))
                                res = {
                                    "entity": article,
                                    "mean_daily_views": round(mean_v, 1),
                                    "ext_wiki_log_tam": round(math.log1p(mean_v), 4),
                                    "ext_wiki_trend_spike": round(spike, 4),
                                }
                            cacheable = True
                            break
                        elif r.status_code == 404:
                            cacheable = True
                            break
        except Exception:
            cacheable = False

        if cacheable:
            with self._lock:
                self._cache["wiki"][ckey] = res
                self._dirty += 1
                if self._dirty >= 25:
                    self.save_cache()
        return res

    def fetch_yt_autocomplete_demand(self, title_or_query: str, lang: str = "en") -> dict[str, Any]:
        """Query live YouTube Autocomplete suggestions for search demand signal."""
        query = extract_search_query(title_or_query) or (title_or_query or "").strip()
        if not query or not self.is_enabled():
            return {"query": query, "suggestion_count": 0, "demand_score": 0.0, "suggestions": []}

        ckey = f"{lang}|{query.lower()}"
        with self._lock:
            if ckey in self._cache["yt_suggest"]:
                return self._cache["yt_suggest"][ckey]

        suggestions: list[str] = []
        try:
            with httpx.Client(timeout=6.0) as client:
                r = client.get(
                    "https://suggestqueries-clients6.youtube.com/complete/search",
                    params={"client": "youtube", "ds": "yt", "hl": lang, "q": query},
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                if r.status_code == 200:
                    raw = r.text
                    # Response is JS callback: window.google.ac.h([...])
                    idx_l = raw.find("(")
                    idx_r = raw.rfind(")")
                    if idx_l != -1 and idx_r > idx_l:
                        parsed = json.loads(raw[idx_l + 1 : idx_r])
                        if isinstance(parsed, list) and len(parsed) > 1 and isinstance(parsed[1], list):
                            suggestions = [str(item[0]) for item in parsed[1] if item and item[0]][:8]
        except Exception:
            pass

        cnt = len(suggestions)
        res = {
            "query": query,
            "suggestion_count": cnt,
            "demand_score": round(min(1.0, cnt / 8.0), 3),
            "suggestions": suggestions,
        }
        with self._lock:
            self._cache["yt_suggest"][ckey] = res
            self._dirty += 1
            if self._dirty >= 25:
                self.save_cache()
        return res
