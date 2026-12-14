"""Unified multimodal feature pipeline: CV, NLP, Inverted-U Duration Physics, and ONNX Semantic Probes."""

from __future__ import annotations

import math
from statistics import median
from typing import Any

import numpy as np

from yt_viral_sim.features.external_demand import EXTERNAL_DEMAND_FEATURE_NAMES, ExternalDemandClient
from yt_viral_sim.features.semantic_onnx import (
    CLIP_VISUAL_FEATURE_NAMES,
    CONTRASTIVE_SEMANTIC_FEATURE_NAMES,
    ML_TITLE_FEATURE_NAMES,
    SPOKEN_HOOK_FEATURE_NAMES,
    SemanticONNXEngine,
)
from yt_viral_sim.features.text_nlp import TitleSemanticEmbedder, extract_text_features
from yt_viral_sim.features.thumbnail_cv import extract_thumbnail_features
from yt_viral_sim.features.thumbnail_ocr import (
    OCR_FEATURE_NAMES,
    ThumbnailOCREngine,
    _score_optimal_words,
    compute_ocr_title_info_gain,
)

SVD_DIM = 12

CV_CORE_FEATURES = [
    "thumb_center_surround_delta",
    "thumb_saturation_pop",
    "thumb_hue_spread",
    "thumb_blink_convergence",
]

CV_COMPACT_FEATURES = [
    "thumb_hue_spread",
    "thumb_center_surround_delta",
    "thumb_saturation_pop",
]

TEXT_CORE_FEATURES = [
    "title_curiosity_gap_score",
    "title_specificity_score",
    "title_personal_stake_score",
    "title_urgency_negative_score",
    "title_action_experiment_score",
    "title_mystery_punct_score",
    "title_clickbait_overkill",
    "title_meta_insider_penalty",
    "title_macro_hook_score",
]

TEXT_COMPACT_FEATURES = [
    "title_macro_hook_score",
    "title_mystery_punct_score",
    "title_clickbait_overkill",
    "title_personal_stake_score",
    "title_action_experiment_score",
    "title_urgency_negative_score",
]

TEXT_ZERO_REGEX_FEATURES = [
    "title_clickbait_overkill",
    "title_mystery_punct_score",
    "title_personal_stake_score",
]

LEGACY_DURATION_FEATURES = [
    "meta_duration_log",
    "meta_is_shorts",
]

DURATION_PHYSICS_FEATURES = [
    "dur_sweet_spot_dev",
    "is_micro_announcement",
    "is_mega_compilation",
]

CONTEXT_FEATURES = [
    "ctx_visual_novelty",
    "ctx_crowding_index",
]

FEATURE_GROUP_MAP: dict[str, list[str]] = {
    "cv_core": CV_CORE_FEATURES,
    "cv_compact": CV_COMPACT_FEATURES,
    "text_core": TEXT_CORE_FEATURES,
    "text_compact": TEXT_COMPACT_FEATURES,
    "text_zero_regex": TEXT_ZERO_REGEX_FEATURES,
    "legacy_duration": LEGACY_DURATION_FEATURES,
    "duration_physics": DURATION_PHYSICS_FEATURES,
    "context": CONTEXT_FEATURES,
    "clip_visual": CLIP_VISUAL_FEATURE_NAMES,
    "multilingual_title": ML_TITLE_FEATURE_NAMES,
    "semantic_contrastive": CONTRASTIVE_SEMANTIC_FEATURE_NAMES,
    "spoken_hook": SPOKEN_HOOK_FEATURE_NAMES,
    "ocr_visual": OCR_FEATURE_NAMES,
    "external_demand": EXTERNAL_DEMAND_FEATURE_NAMES,
}

DEFAULT_FEATURE_GROUPS: tuple[str, ...] = (
    "cv_compact",
    "text_compact",
    "duration_physics",
)

FEATURE_NAMES: list[str] = []
for _g in DEFAULT_FEATURE_GROUPS:
    FEATURE_NAMES.extend(FEATURE_GROUP_MAP[_g])


def resolve_feature_names(groups: tuple[str, ...] | None = None) -> list[str]:
    selected = groups or DEFAULT_FEATURE_GROUPS
    out: list[str] = []
    for g in selected:
        out.extend(FEATURE_GROUP_MAP.get(g, []))
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


class FeaturePipeline:
    """Fits niche visual centroids + channel/niche duration baselines + semantic probes."""

    def __init__(self, feature_groups: tuple[str, ...] | None = None) -> None:
        self.feature_groups = feature_groups or DEFAULT_FEATURE_GROUPS
        self.feature_names = resolve_feature_names(self.feature_groups)
        self.title_embedder = TitleSemanticEmbedder(n_components=SVD_DIM)
        self.niche_centroids: dict[str, np.ndarray] = {}
        self.niche_recent_fps: dict[str, list[tuple[str, np.ndarray]]] = {}
        self.global_centroid: np.ndarray = np.zeros(32, dtype=np.float32)
        self.thumb_feature_means: dict[str, float] = {
            "thumb_center_surround_delta": 0.35,
            "thumb_saturation_pop": 0.25,
            "thumb_hue_spread": 0.40,
            "thumb_blink_convergence": 0.55,
            "thumb_rms_contrast": 0.45,
            "thumb_saturation_mean": 0.35,
            "thumb_edge_entropy": 0.55,
            "thumb_rule_of_thirds_focus": 0.45,
            "thumb_blink_pass": 0.5,
            "thumb_skin_warm_ratio": 0.2,
            "thumb_text_band_density": 0.3,
            "thumb_color_temp": 0.5,
            "thumb_dark_mode_pop": 0.5,
            "thumb_sharpness": 0.4,
        }
        self.channel_median_duration: dict[str, float] = {}
        self.niche_median_duration: dict[str, float] = {}
        self.global_median_duration: float = 900.0

    @property
    def onnx(self) -> SemanticONNXEngine:
        return SemanticONNXEngine.get()

    def fit_context(self, videos: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Fit text embedder, chronological visual centroids (CLIP if available), and duration baselines."""
        self.title_embedder.fit([v.get("title", "") for v in videos])
        videos_chrono = sorted(videos, key=lambda x: (x.get("upload_date") or "", x["video_id"]))

        # Duration baselines per channel & niche (long-form / general)
        ch_durs: dict[str, list[float]] = {}
        niche_durs: dict[str, list[float]] = {}
        all_durs: list[float] = []
        for v in videos_chrono:
            d = float(v.get("duration_s") or 0.0)
            if d > 0:
                ch_durs.setdefault(v["channel_id"], []).append(d)
                niche_durs.setdefault(v.get("niche") or "general", []).append(d)
                all_durs.append(d)
        self.channel_median_duration = {cid: float(median(ds)) for cid, ds in ch_durs.items()}
        self.niche_median_duration = {n: float(median(ds)) for n, ds in niche_durs.items()}
        self.global_median_duration = float(median(all_durs)) if all_durs else 900.0

        use_clip_space = self.onnx.is_enabled()
        thumb_cache: dict[str, dict[str, Any]] = {}
        by_niche_fps: dict[str, list[tuple[str, np.ndarray]]] = {}
        all_fps: list[np.ndarray] = []
        valid_thumb_feats: list[dict[str, float]] = []

        for v in videos_chrono:
            vid = v["video_id"]
            t_path = v.get("thumbnail_path") or None
            t_res = extract_thumbnail_features(image_path=t_path)
            clip_probes, clip_vec = self.onnx.extract_clip_visual_probes(
                title=v.get("title", ""), image_path=t_path, cache_key=vid
            )
            t_res["clip_probes"] = clip_probes
            t_res["clip_vec"] = clip_vec
            thumb_cache[vid] = t_res

            if t_res["has_image"]:
                valid_thumb_feats.append(t_res["features"])
                fp = clip_vec if (use_clip_space and clip_vec is not None) else t_res["fingerprint"]
                expected_dim = 512 if use_clip_space else 32
                if fp is not None and fp.shape == (expected_dim,):
                    all_fps.append(fp)
                    niche = v.get("niche") or "general"
                    by_niche_fps.setdefault(niche, []).append((vid, fp))

        if valid_thumb_feats:
            keys = valid_thumb_feats[0].keys()
            self.thumb_feature_means = {
                k: float(np.mean([tf[k] for tf in valid_thumb_feats])) for k in keys
            }

        if all_fps:
            g = np.mean(np.stack(all_fps), axis=0)
            gn = float(np.linalg.norm(g))
            self.global_centroid = (g / gn).astype(np.float32) if gn > 1e-8 else g
        else:
            dim = 512 if use_clip_space else 32
            self.global_centroid = np.zeros(dim, dtype=np.float32)

        self.niche_centroids = {}
        self.niche_recent_fps = {}
        for niche, items in by_niche_fps.items():
            mat = np.stack([fp for _, fp in items])
            c = np.mean(mat, axis=0)
            cn = float(np.linalg.norm(c))
            self.niche_centroids[niche] = (c / cn).astype(np.float32) if cn > 1e-8 else c
            self.niche_recent_fps[niche] = items[-40:]

        if use_clip_space:
            self.onnx.save_cache()

        return thumb_cache

    def compute_context_scores(
        self,
        niche: str,
        fp: np.ndarray | None,
        exclude_video_id: str | None = None,
    ) -> tuple[float, float]:
        """Compute visual_novelty and crowding_index in CLIP 512-d (or CV 32-d) space."""
        if fp is None or float(np.linalg.norm(fp)) < 1e-8:
            return 0.5, 0.25

        centroid = self.niche_centroids.get(niche, self.global_centroid)
        if centroid.shape != fp.shape:
            return 0.5, 0.25

        novelty = float(np.clip(1.0 - max(0.0, _cosine(fp, centroid)), 0.0, 1.0))
        neighbors = self.niche_recent_fps.get(niche, [])
        sims = [
            max(0.0, _cosine(fp, nfp))
            for nvid, nfp in neighbors
            if nvid != exclude_video_id and nfp.shape == fp.shape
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
        channel_id: str | None = None,
        spoken_hook: str = "",
        precomputed_ocr: dict[str, Any] | None = None,
        precomputed_demand: dict[str, Any] | None = None,
        live_external_demand: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Extract ordered feature vector for active feature_groups plus full diagnostic dict."""
        if precomputed_thumb is not None:
            t_res = precomputed_thumb
        else:
            t_res = extract_thumbnail_features(image_path=image_path, image_bytes=image_bytes)
            clip_probes, clip_vec = self.onnx.extract_clip_visual_probes(
                title=title, image_path=image_path, image_bytes=image_bytes, cache_key=video_id
            )
            t_res["clip_probes"] = clip_probes
            t_res["clip_vec"] = clip_vec

        thumb_feats = dict(t_res["features"]) if t_res["has_image"] else dict(self.thumb_feature_means)
        txt_feats = extract_text_features(title)

        use_clip = self.onnx.is_enabled() and t_res.get("clip_vec") is not None
        fp_space = t_res.get("clip_vec") if use_clip else t_res.get("fingerprint")
        novelty, crowding = self.compute_context_scores(niche=niche, fp=fp_space, exclude_video_id=video_id)

        dur = max(float(duration_s or 0.0), 1.0)
        base_dur = 1350.0  # Universal ~22.5-min sweet spot for long-form explainers/docs
        sweet_dev = abs(math.log(min(max(dur, 90.0), 7200.0) / base_dur))

        dur_feats = {
            "meta_duration_log": round(math.log1p(dur), 4),
            "meta_is_shorts": 1.0 if fmt == "shorts" else 0.0,
            "dur_sweet_spot_dev": round(sweet_dev, 4),
            "is_micro_announcement": 1.0 if (fmt != "shorts" and dur < 360.0) else 0.0,
            "is_mega_compilation": 1.0 if (fmt != "shorts" and dur > 2700.0) else 0.0,
            "ctx_visual_novelty": novelty,
            "ctx_crowding_index": crowding,
        }

        need_ml = ("multilingual_title" in self.feature_groups) or ("semantic_contrastive" in self.feature_groups)
        clip_probes = t_res.get("clip_probes") or {name: 0.0 for name in CLIP_VISUAL_FEATURE_NAMES}
        ml_probes = (
            self.onnx.extract_multilingual_title_probes(title)
            if need_ml
            else {name: 0.0 for name in ML_TITLE_FEATURE_NAMES}
        )
        contrastive = self.onnx.compute_contrastive_axes(clip_probes, ml_probes)
        spoken_feats = (
            self.onnx.extract_spoken_hook_signals(title, spoken_hook)
            if "spoken_hook" in self.feature_groups
            else {name: 0.0 for name in SPOKEN_HOOK_FEATURE_NAMES}
        )

        # OCR features (fast precomputed DB values during batch training; live RapidOCR in Arena)
        if precomputed_ocr is not None:
            ocr_text = str(precomputed_ocr.get("ocr_text") or "")
            ocr_wc = int(precomputed_ocr.get("ocr_word_count") or 0)
            ocr_area = float(precomputed_ocr.get("ocr_area_ratio") or 0.0)
            ocr_opt = _score_optimal_words(ocr_wc)
        elif image_path or image_bytes:
            ocr_res = ThumbnailOCREngine.get().extract(
                image_path=image_path, image_bytes=image_bytes, cache_key=video_id
            )
            ocr_text = ocr_res["ocr_text"]
            ocr_wc = ocr_res["ocr_word_count"]
            ocr_area = ocr_res["ocr_area_ratio"]
            ocr_opt = ocr_res["ocr_optimal_words"]
        else:
            ocr_text, ocr_wc, ocr_area, ocr_opt = "", 0, 0.0, 0.4

        ocr_info_gain = compute_ocr_title_info_gain(ocr_text, title) if ocr_text else 0.0
        ocr_feats = {
            "ocr_optimal_words": round(float(ocr_opt), 4),
            "ocr_area_ratio": round(float(ocr_area), 4),
            "ocr_title_info_gain": round(float(ocr_info_gain), 4),
        }

        # External Demand (pre-upload Wikipedia TAM + trend spike)
        if precomputed_demand is not None:
            dem_feats = {
                "ext_wiki_log_tam": float(precomputed_demand.get("ext_wiki_log_tam") or 0.0),
                "ext_wiki_trend_spike": float(precomputed_demand.get("ext_wiki_trend_spike") or 0.0),
            }
            wiki_entity = str(precomputed_demand.get("ext_wiki_entity") or "")
        elif live_external_demand:
            w_res = ExternalDemandClient.get().fetch_wiki_historical_demand(title=title)
            dem_feats = {
                "ext_wiki_log_tam": float(w_res.get("ext_wiki_log_tam") or 0.0),
                "ext_wiki_trend_spike": float(w_res.get("ext_wiki_trend_spike") or 0.0),
            }
            wiki_entity = str(w_res.get("entity") or "")
        else:
            dem_feats = {"ext_wiki_log_tam": 0.0, "ext_wiki_trend_spike": 0.0}
            wiki_entity = ""

        all_feats: dict[str, float] = {}
        all_feats.update(thumb_feats)
        all_feats.update(txt_feats)
        all_feats.update(dur_feats)
        all_feats.update(clip_probes)
        all_feats.update(ml_probes)
        all_feats.update(contrastive)
        all_feats.update(spoken_feats)
        all_feats.update(ocr_feats)
        all_feats.update(dem_feats)

        vec = np.array([all_feats.get(name, 0.0) for name in self.feature_names], dtype=np.float32)
        return vec, {
            "features": all_feats,
            "has_image": t_res["has_image"],
            "fingerprint": t_res["fingerprint"],
            "ocr": {
                "ocr_text": ocr_text,
                "ocr_word_count": ocr_wc,
                "ocr_area_ratio": ocr_area,
                "ocr_title_info_gain": ocr_info_gain,
            },
            "external_demand": {
                "wiki_entity": wiki_entity,
                **dem_feats,
            },
        }
