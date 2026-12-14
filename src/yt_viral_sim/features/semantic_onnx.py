"""Frozen Pretrained Multimodal Semantic Probes via fastembed ONNX (CLIP ViT-B/32 + Multilingual MiniLM)."""

from __future__ import annotations

import hashlib
import io
import os
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image

from yt_viral_sim.config import EMBEDDING_CACHE_PATH, ensure_dirs

CLIP_VISUAL_PROBES: dict[str, str] = {
    "clip_v_expressive_face": "a dramatic close-up of an expressive human face showing emotion looking at the camera",
    "clip_v_clean_focal_object": "a bold singular dramatic object centered on a clean contrasting studio background",
    "clip_v_diagram_infographic": "a sleek colorful scientific diagram, animation, or visual explanation graphic",
    "clip_v_tech_product": "a sleek modern consumer technology gadget, smartphone, or futuristic computer hardware",
    "clip_v_cinematic_mystery": "a cinematic dramatic documentary scene, historical mystery, or atmospheric world map",
    "clip_v_comparison_contrast": "a dramatic before and after split screen comparison or scale contrast visual",
    "clip_v_high_stakes_danger": "a dramatic explosion, danger warning, intense crisis, or high stakes spectacle",
    "clip_v_boring_webcam": "a plain low-effort webcam talking head video in an ordinary room or podcast desk",
    "clip_v_cluttered_text": "a cluttered computer screenshot with lots of tiny unreadable text or messy charts",
    "clip_v_clickbait_shock": "exaggerated red arrows, giant clickbait circles, and over-the-top shocked face",
}

ML_TITLE_PROBES: dict[str, str] = {
    "ml_t_broad_tam_curiosity": "universal fascinating mystery about science, human nature, space, money, or everyday life that anyone wants to know",
    "ml_t_counterintuitive": "a surprising counterintuitive truth that proves common belief is completely wrong",
    "ml_t_personal_pain": "practical advice solving procrastination, ambition, habits, health, or personal failure",
    "ml_t_urgent_threat": "a terrifying warning about a dangerous flaw, crisis, collapse, or hidden risk",
    "ml_t_engineering_marvel": "incredible real engineering, scientific discovery, or deep technical breakthrough explained",
    "ml_t_consumer_hype": "hands-on review and first impressions of a major new tech product, smartphone, or AI release",
    "ml_t_extreme_challenge": "an extreme high-stakes real life experiment, challenge, or massive money spectacle",
    "ml_t_dry_academic": "a dry academic university lecture, mathematical notation lesson, or routine software tutorial",
    "ml_t_channel_meta": "a channel update, announcement of a new channel, Q&A, podcast episode, or casual talk with a guest",
    "ml_t_compilation_filler": "a long compilation, stream highlight recap, or generic weekly roundup",
}

STORY_TENSION_PROBE = (
    "a gripping vivid real story opening with immediate stakes, mystery, conflict, or dramatic scene setting"
)
SLOW_INTRO_PROBE = (
    "welcoming viewers back to the channel and asking them to subscribe, like, and hit the notification bell"
)

CLIP_VISUAL_FEATURE_NAMES = list(CLIP_VISUAL_PROBES.keys()) + ["clip_thumb_title_alignment"]
ML_TITLE_FEATURE_NAMES = list(ML_TITLE_PROBES.keys())
CONTRASTIVE_SEMANTIC_FEATURE_NAMES = [
    "sem_title_appeal_contrast",
    "sem_title_pos_peak",
    "sem_title_neg_peak",
]
SPOKEN_HOOK_FEATURE_NAMES = ["spoken_hook_title_semantic", "spoken_hook_story_tension"]


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else np.zeros_like(v, dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


class SemanticONNXEngine:
    """Lazy thread-safe ONNX embedder with disk cache and zero-cost offline disable flag."""

    _instance: "SemanticONNXEngine | None" = None
    _singleton_lock = threading.Lock()

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = Path(cache_path) if cache_path else EMBEDDING_CACHE_PATH
        self._lock = threading.RLock()
        self._clip_img = None
        self._clip_txt = None
        self._ml_txt = None
        self._visual_probe_mat: np.ndarray | None = None
        self._title_probe_mat: np.ndarray | None = None
        self._story_vec: np.ndarray | None = None
        self._slow_vec: np.ndarray | None = None
        self._cache: dict[str, dict[str, np.ndarray]] = {
            "clip_img": {},
            "clip_txt": {},
            "ml_txt": {},
        }
        self._dirty_count = 0
        self._load_cache()

    @classmethod
    def get(cls) -> "SemanticONNXEngine":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def is_enabled(self) -> bool:
        return os.environ.get("YT_SIM_DISABLE_ONNX", "0") != "1"

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                loaded = joblib.load(self.cache_path)
                if isinstance(loaded, dict):
                    for k in ("clip_img", "clip_txt", "ml_txt"):
                        if isinstance(loaded.get(k), dict):
                            self._cache[k] = loaded[k]
            except Exception:
                pass

    def save_cache(self) -> None:
        with self._lock:
            if self._dirty_count == 0 and self.cache_path.exists():
                return
            ensure_dirs()
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self._cache, self.cache_path)
            self._dirty_count = 0

    def _ensure_models(self) -> bool:
        if not self.is_enabled():
            return False
        with self._lock:
            if self._clip_img is not None and self._clip_txt is not None and self._ml_txt is not None:
                return True
            try:
                from fastembed import ImageEmbedding, TextEmbedding

                self._clip_img = ImageEmbedding(model_name="Qdrant/clip-ViT-B-32-vision")
                self._clip_txt = TextEmbedding(model_name="Qdrant/clip-ViT-B-32-text")
                self._ml_txt = TextEmbedding(
                    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                )
                # Precompute frozen probe matrices once
                vis_vecs = [_l2_norm(v) for v in self._clip_txt.embed(list(CLIP_VISUAL_PROBES.values()))]
                self._visual_probe_mat = np.stack(vis_vecs).astype(np.float32)

                ttl_vecs = [_l2_norm(v) for v in self._ml_txt.embed(list(ML_TITLE_PROBES.values()))]
                self._title_probe_mat = np.stack(ttl_vecs).astype(np.float32)

                st_vecs = [_l2_norm(v) for v in self._ml_txt.embed([STORY_TENSION_PROBE, SLOW_INTRO_PROBE])]
                self._story_vec, self._slow_vec = st_vecs[0], st_vecs[1]
                return True
            except Exception:
                return False

    def embed_image_clip(
        self,
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        cache_key: str | None = None,
    ) -> np.ndarray | None:
        if not self.is_enabled():
            return None
        key = cache_key or (str(image_path) if image_path else None)
        if key and key in self._cache["clip_img"]:
            return self._cache["clip_img"][key]
        if not self._ensure_models():
            return None

        with self._lock:
            if key and key in self._cache["clip_img"]:
                return self._cache["clip_img"][key]
            try:
                if image_bytes:
                    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    vec = _l2_norm(next(iter(self._clip_img.embed([img]))))
                elif image_path and Path(image_path).exists():
                    vec = _l2_norm(next(iter(self._clip_img.embed([str(image_path)]))))
                else:
                    return None
                if key:
                    self._cache["clip_img"][key] = vec
                    self._dirty_count += 1
                    if self._dirty_count >= 25:
                        self.save_cache()
                return vec
            except Exception:
                return None

    def embed_text_clip(self, text: str) -> np.ndarray | None:
        t = (text or "").strip()
        if not t or not self.is_enabled():
            return None
        key = hashlib.sha1(t.encode("utf-8")).hexdigest()
        if key in self._cache["clip_txt"]:
            return self._cache["clip_txt"][key]
        if not self._ensure_models():
            return None
        with self._lock:
            if key in self._cache["clip_txt"]:
                return self._cache["clip_txt"][key]
            vec = _l2_norm(next(iter(self._clip_txt.embed([t]))))
            self._cache["clip_txt"][key] = vec
            self._dirty_count += 1
            if self._dirty_count >= 40:
                self.save_cache()
            return vec

    def embed_text_ml(self, text: str) -> np.ndarray | None:
        t = (text or "").strip()
        if not t or not self.is_enabled():
            return None
        key = hashlib.sha1(t.encode("utf-8")).hexdigest()
        if key in self._cache["ml_txt"]:
            return self._cache["ml_txt"][key]
        if not self._ensure_models():
            return None
        with self._lock:
            if key in self._cache["ml_txt"]:
                return self._cache["ml_txt"][key]
            vec = _l2_norm(next(iter(self._ml_txt.embed([t]))))
            self._cache["ml_txt"][key] = vec
            self._dirty_count += 1
            if self._dirty_count >= 40:
                self.save_cache()
            return vec

    def extract_clip_visual_probes(
        self,
        title: str,
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        cache_key: str | None = None,
    ) -> tuple[dict[str, float], np.ndarray | None]:
        """Project thumbnail CLIP embedding onto 10 frozen visual packaging probes + title alignment."""
        img_vec = self.embed_image_clip(image_path=image_path, image_bytes=image_bytes, cache_key=cache_key)
        if img_vec is None or self._visual_probe_mat is None:
            return {name: 0.0 for name in CLIP_VISUAL_FEATURE_NAMES}, None

        sims = self._visual_probe_mat @ img_vec
        out = {name: round(float(val), 4) for name, val in zip(CLIP_VISUAL_PROBES.keys(), sims)}
        clip_title_vec = self.embed_text_clip(title)
        out["clip_thumb_title_alignment"] = round(_cosine(img_vec, clip_title_vec), 4) if clip_title_vec is not None else 0.0
        return out, img_vec

    def extract_multilingual_title_probes(self, title: str) -> dict[str, float]:
        """Project EN/TR title onto 10 frozen universal appeal probes."""
        t_vec = self.embed_text_ml(title)
        if t_vec is None or self._title_probe_mat is None:
            return {name: 0.0 for name in ML_TITLE_FEATURE_NAMES}
        sims = self._title_probe_mat @ t_vec
        return {name: round(float(val), 4) for name, val in zip(ML_TITLE_PROBES.keys(), sims)}

    def extract_spoken_hook_signals(self, title: str, spoken_hook: str) -> dict[str, float]:
        """Compute semantic promise bridge and storytelling tension on real first-60s spoken hook."""
        hook = (spoken_hook or "").strip()[:500]
        if len(hook.split()) < 8 or not self.is_enabled():
            return {name: 0.0 for name in SPOKEN_HOOK_FEATURE_NAMES}
        t_vec = self.embed_text_ml(title)
        h_vec = self.embed_text_ml(hook)
        if t_vec is None or h_vec is None or self._story_vec is None or self._slow_vec is None:
            return {name: 0.0 for name in SPOKEN_HOOK_FEATURE_NAMES}

        title_sem = _cosine(t_vec, h_vec)
        story_tension = _cosine(h_vec, self._story_vec) - _cosine(h_vec, self._slow_vec)
        return {
            "spoken_hook_title_semantic": round(title_sem, 4),
            "spoken_hook_story_tension": round(story_tension, 4),
        }

    def compute_contrastive_axes(
        self,
        clip_probes: dict[str, float],
        ml_probes: dict[str, float],
    ) -> dict[str, float]:
        """Compress 20 raw ONNX probes into 4 orthogonal contrastive axes (prevents collinear overfitting)."""
        pos_ml = sorted(
            [
                ml_probes.get(k, 0.0)
                for k in (
                    "ml_t_broad_tam_curiosity",
                    "ml_t_counterintuitive",
                    "ml_t_personal_pain",
                    "ml_t_urgent_threat",
                    "ml_t_engineering_marvel",
                    "ml_t_consumer_hype",
                    "ml_t_extreme_challenge",
                )
            ],
            reverse=True,
        )
        neg_ml = [ml_probes.get(k, 0.0) for k in ("ml_t_channel_meta", "ml_t_compilation_filler", "ml_t_dry_academic")]
        pos_vis = sorted(
            [
                clip_probes.get(k, 0.0)
                for k in (
                    "clip_v_expressive_face",
                    "clip_v_clean_focal_object",
                    "clip_v_diagram_infographic",
                    "clip_v_tech_product",
                    "clip_v_cinematic_mystery",
                    "clip_v_comparison_contrast",
                    "clip_v_high_stakes_danger",
                )
            ],
            reverse=True,
        )
        neg_vis = [
            clip_probes.get(k, 0.0)
            for k in ("clip_v_boring_webcam", "clip_v_cluttered_text", "clip_v_clickbait_shock")
        ]
        return {
            "sem_title_appeal_contrast": round(float(np.mean(pos_ml[:2]) - np.mean(neg_ml)), 4) if ml_probes else 0.0,
            "sem_title_pos_peak": round(float(pos_ml[0]), 4) if ml_probes else 0.0,
            "sem_title_neg_peak": round(float(max(neg_ml)), 4) if ml_probes else 0.0,
            "sem_visual_contrast": round(float(np.mean(pos_vis[:2]) - np.mean(neg_vis)), 4) if clip_probes else 0.0,
        }

    def compute_story_tension(self, opening_text: str) -> tuple[float, float]:
        """Return (story_tension_score, semantic_promise_sim_ready) for Retention Hazard."""
        hook = (opening_text or "").strip()[:500]
        if len(hook.split()) < 6 or not self.is_enabled():
            return 0.0, 0.0
        h_vec = self.embed_text_ml(hook)
        if h_vec is None or self._story_vec is None or self._slow_vec is None:
            return 0.0, 0.0
        story_sim = _cosine(h_vec, self._story_vec)
        slow_sim = _cosine(h_vec, self._slow_vec)
        return round(max(0.0, story_sim - slow_sim + 0.05), 4), round(story_sim, 4)
