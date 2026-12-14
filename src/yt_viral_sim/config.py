"""Central configuration, paths, and optional provider detection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = Path(os.environ.get("YT_SIM_DATA_DIR", str(PROJECT_ROOT / "data")))
DB_PATH = Path(os.environ.get("YT_SIM_DB_PATH", str(DATA_DIR / "yt_viral_sim.duckdb")))
THUMB_DIR = DATA_DIR / "thumbnails"
MODEL_DIR = DATA_DIR / "models"
SAMPLES_DIR = DATA_DIR / "samples"
SEED_NICHES_PATH = CONFIG_DIR / "seed_niches.json"
PERSONA_CALIBRATION_PATH = MODEL_DIR / "persona_calibration.json"
LATEST_MODEL_PATH = MODEL_DIR / "pairwise_ranker.joblib"
EMBEDDING_CACHE_PATH = MODEL_DIR / "embedding_cache.joblib"
OCR_CACHE_PATH = MODEL_DIR / "ocr_cache.joblib"
DEMAND_CACHE_PATH = MODEL_DIR / "external_demand_cache.joblib"
HEATMAP_MODEL_PATH = MODEL_DIR / "heatmap_retention_model.joblib"
ABLATION_RESULTS_PATH = MODEL_DIR / "ablation_results.json"

LOCKED_TEST_HANDLES: tuple[tuple[str, str, str], ...] = (
    ("@CleoAbram", "science_explainer", "en"),
    ("@fern-tv", "documentary_story", "en"),
    ("@ColdFusion", "tech_ai", "en"),
    ("@GrahamStephan", "business_finance", "en"),
    ("@BebarBilim", "turkish_edu_tech", "tr"),
)


def ensure_dirs() -> None:
    """Create required runtime directories if missing."""
    for directory in (DATA_DIR, THUMB_DIR, MODEL_DIR, SAMPLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_seed_niches() -> dict:
    """Load curated seed niches and channels from configs/seed_niches.json."""
    if SEED_NICHES_PATH.exists():
        return json.loads(SEED_NICHES_PATH.read_text(encoding="utf-8"))
    return {}


@dataclass(frozen=True)
class ProviderStatus:
    """Detected optional external API providers (all optional; system works 100% offline)."""

    youtube_api: bool
    gemini_api: bool
    openai_api: bool
    anthropic_api: bool
    ollama_host: str | None


def detect_providers() -> ProviderStatus:
    """Return availability flags for optional external providers."""
    return ProviderStatus(
        youtube_api=bool(os.environ.get("YOUTUBE_API_KEY")),
        gemini_api=bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        openai_api=bool(os.environ.get("OPENAI_API_KEY")),
        anthropic_api=bool(os.environ.get("ANTHROPIC_API_KEY")),
        ollama_host=os.environ.get("OLLAMA_HOST"),
    )
