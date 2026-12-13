"""Multimodal CV + NLP feature engineering for thumbnails, titles, and feed context."""

from yt_viral_sim.features.pipeline import FEATURE_NAMES, FeaturePipeline
from yt_viral_sim.features.text_nlp import extract_text_features
from yt_viral_sim.features.thumbnail_cv import extract_thumbnail_features, render_saliency_overlay_b64

__all__ = [
    "FEATURE_NAMES",
    "FeaturePipeline",
    "extract_text_features",
    "extract_thumbnail_features",
    "render_saliency_overlay_b64",
]
