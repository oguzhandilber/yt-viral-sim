"""Unified multimodal feature pipeline combining CV, NLP, metadata, and feed-context signals."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from yt_viral_sim.features.text_nlp import TEXT_FEATURE_NAMES, TitleSemanticEmbedder, extract_text_features
from yt_viral_sim.features.thumbnail_cv import THUMB_FEATURE_NAMES, extract_thumbnail_features

CONTEXT_FEATURE_NAMES = [
    "meta_duration_log",
    "meta_is_shorts",
    "ctx_visual_novelty",
    "ctx_crowding_index",
]

SVD_DIM = 12
# Keep cross-channel ranker focused on domain-invariant visual pop + linguistic psychology signals
CORE_RANKER_FEATURES = [
    "thumb_center_surround_delta",
    "thumb_saturation_pop",
    "thumb_hue_spread",
    "thumb_blink_convergence",
    "title_curiosity_gap_score",
    "title_specificity_score",
    "title_personal_stake_score",
    "title_urgency_negative_score",
    "title_action_experiment_score",
    "title_mystery_punct_score",
    "title_clickbait_overkill",
    "title_meta_insider_penalty",
    "title_macro_hook_score",
    "meta_duration_log",
    "meta_is_shorts",
    "ctx_visual_novelty",
    "ctx_crowding_index",
]
FEATURE_NAMES = CORE_RANKER_FEATURES


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


class FeaturePipeline:
    """Fits niche visual centroids + title SVD and extracts fixed-width feature vectors."""

    def __init__(self) -> None:
        self.title_embedder = TitleSemanticEmbedder(n_components=SVD_DIM)
        self.niche_centroids: dict[str, np.ndarray] = {}
        self.niche_recent_fps: dict[str, list[tuple[str, np.ndarray]]] = {}
        self.global_centroid: np.ndarray = np.zeros(32, dtype=np.float32)
        self.thumb_feature_means: dict[str, float] = {name: 0.35 for name in THUMB_FEATURE_NAMES}

    def fit_context(self, videos: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Fit text embedder and compute per-niche visual centroids sorted chronologically (no target leakage)."""
        self.title_embedder.fit([v.get("title", "") for v in videos])

        # Sort strictly by upload_date ASC so recent_fps reflects recent chronology, never outlier_score!
        videos_chrono = sorted(videos, key=lambda x: (x.get("upload_date") or "", x["video_id"]))

        thumb_cache: dict[str, dict[str, Any]] = {}
        by_niche: dict[str, list[tuple[str, np.ndarray]]] = {}
        all_fps: list[np.ndarray] = []
        valid_thumb_feats: list[dict[str, float]] = []

        for v in videos_chrono:
            vid = v["video_id"]
            t_res = extract_thumbnail_features(image_path=v.get("thumbnail_path") or None)
            thumb_cache[vid] = t_res
            if t_res["has_image"]:
                fp = t_res["fingerprint"]
                all_fps.append(fp)
                valid_thumb_feats.append(t_res["features"])
                niche = v.get("niche") or "general"
                by_niche.setdefault(niche, []).append((vid, fp))

        if valid_thumb_feats:
            self.thumb_feature_means = {
                name: float(np.mean([tf[name] for tf in valid_thumb_feats]))
                for name in THUMB_FEATURE_NAMES
            }

        if all_fps:
            g = np.mean(np.stack(all_fps), axis=0)
            g_norm = float(np.linalg.norm(g))
            self.global_centroid = (g / g_norm).astype(np.float32) if g_norm > 1e-8 else g

        self.niche_centroids = {}
        self.niche_recent_fps = {}
        for niche, items in by_niche.items():
            mat = np.stack([fp for _, fp in items])
            c = np.mean(mat, axis=0)
            cn = float(np.linalg.norm(c))
            self.niche_centroids[niche] = (c / cn).astype(np.float32) if cn > 1e-8 else c
            self.niche_recent_fps[niche] = items[-40:]

        return thumb_cache

    def compute_context_scores(
        self,
        niche: str,
        fp: np.ndarray,
        exclude_video_id: str | None = None,
    ) -> tuple[float, float]:
        """Compute visual_novelty (vs niche centroid) and crowding_index (top-3 nearest competitors)."""
        if float(np.linalg.norm(fp)) < 1e-8:
            return 0.5, 0.25

        centroid = self.niche_centroids.get(niche, self.global_centroid)
        novelty = float(np.clip(1.0 - max(0.0, _cosine(fp, centroid)), 0.0, 1.0))

        neighbors = self.niche_recent_fps.get(niche, [])
        sims = [
            max(0.0, _cosine(fp, nfp))
            for nvid, nfp in neighbors
            if nvid != exclude_video_id
        ]
        if not sims:
            return round(novelty, 4), 0.2
        sims.sort(reverse=True)
        crowding = float(np.mean(sims[:3]))
        return round(novelty, 4), round(crowding, 4)

    def extract_vector(
        self,
        title: str,
        niche: str = "general",
        fmt: str = "long_form",
        duration_s: float = 600.0,
        image_path: str | None = None,
        image_bytes: bytes | None = None,
        precomputed_thumb: dict[str, Any] | None = None,
        video_id: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Extract ordered feature vector and diagnostic dict for one video/package."""
        t_res = precomputed_thumb or extract_thumbnail_features(
            image_path=image_path, image_bytes=image_bytes
        )
        thumb_feats = (
            dict(t_res["features"])
            if t_res["has_image"]
            else dict(self.thumb_feature_means)
        )
        txt_feats = extract_text_features(title)
        novelty, crowding = self.compute_context_scores(
            niche=niche, fp=t_res["fingerprint"], exclude_video_id=video_id
        )

        dur = max(float(duration_s or 0.0), 1.0)
        ctx_feats = {
            "meta_duration_log": round(math.log1p(dur), 4),
            "meta_is_shorts": 1.0 if fmt == "shorts" else 0.0,
            "ctx_visual_novelty": novelty,
            "ctx_crowding_index": crowding,
        }

        all_feats: dict[str, float] = {}
        all_feats.update(thumb_feats)
        all_feats.update(txt_feats)
        all_feats.update(ctx_feats)

        vec = np.array([all_feats[name] for name in FEATURE_NAMES], dtype=np.float32)
        return vec, {
            "features": all_feats,
            "has_image": t_res["has_image"],
            "fingerprint": t_res["fingerprint"],
        }
