"""Local RapidOCR thumbnail text reader & non-redundant title info-gain metric."""

from __future__ import annotations

import io
import os
import re
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image

from yt_viral_sim.config import OCR_CACHE_PATH, ensure_dirs
from yt_viral_sim.features.semantic_onnx import SemanticONNXEngine

OCR_FEATURE_NAMES = [
    "ocr_optimal_words",
    "ocr_area_ratio",
    "ocr_title_info_gain",
]


def _score_optimal_words(word_count: int) -> float:
    if word_count == 0:
        return 0.40  # Clean visual-only thumbnail
    if 1 <= word_count <= 4:
        return 1.00  # Ideal punchy YouTube 1-4 word hook
    if 5 <= word_count <= 6:
        return 0.65
    return 0.20  # Cluttered text wall


def compute_ocr_title_info_gain(ocr_text: str, title: str) -> float:
    """Measure non-redundant information gain between thumbnail text and video title."""
    ocr = (ocr_text or "").strip()
    ttl = (title or "").strip()
    if not ocr or not ttl:
        return 0.0

    onnx = SemanticONNXEngine.get()
    if onnx.is_enabled():
        v_ocr = onnx.embed_text_ml(ocr)
        v_ttl = onnx.embed_text_ml(ttl)
        if v_ocr is not None and v_ttl is not None:
            cos = float(np.clip(np.dot(v_ocr, v_ttl), 0.0, 1.0))
            return round(float(1.0 - cos), 4)

    # Lexical Jaccard fallback when ONNX is disabled
    w_ocr = set(re.findall(r"[\w']+", ocr.lower()))
    w_ttl = set(re.findall(r"[\w']+", ttl.lower()))
    if not w_ocr:
        return 0.0
    overlap = len(w_ocr & w_ttl) / max(len(w_ocr), 1)
    return round(float(np.clip(1.0 - overlap, 0.0, 1.0)), 4)


class ThumbnailOCREngine:
    """Thread-safe lazy RapidOCR wrapper with persistent disk cache."""

    _instance: "ThumbnailOCREngine | None" = None
    _singleton_lock = threading.Lock()

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = Path(cache_path) if cache_path else OCR_CACHE_PATH
        self._lock = threading.RLock()
        self._ocr = None
        self._cache: dict[str, dict[str, Any]] = {}
        self._dirty = 0
        self._load_cache()

    @classmethod
    def get(cls) -> "ThumbnailOCREngine":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def is_enabled(self) -> bool:
        return os.environ.get("YT_SIM_DISABLE_OCR", "0") != "1"

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                loaded = joblib.load(self.cache_path)
                if isinstance(loaded, dict):
                    self._cache = loaded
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

    def _ensure_ocr(self) -> bool:
        if not self.is_enabled():
            return False
        with self._lock:
            if self._ocr is not None:
                return True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._ocr = RapidOCR()
                return True
            except Exception:
                return False

    def extract(
        self,
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        """Extract thumbnail OCR text, word count, and text bounding-box area ratio."""
        empty = {"ocr_text": "", "ocr_word_count": 0, "ocr_area_ratio": 0.0, "ocr_optimal_words": 0.4}
        if not self.is_enabled():
            return empty

        key = cache_key or (str(image_path) if (image_bytes is None and image_path) else None)
        if key:
            with self._lock:
                if key in self._cache:
                    return self._cache[key]

        if not self._ensure_ocr():
            return empty

        try:
            if image_bytes:
                img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            elif image_path and Path(image_path).exists():
                img = Image.open(image_path).convert("RGB")
            else:
                return empty

            arr = np.asarray(img)
            h, w = arr.shape[:2]
            img_area = max(float(h * w), 1.0)

            with self._lock:
                result, _ = self._ocr(arr)

            texts: list[str] = []
            box_area = 0.0
            if result:
                for item in result:
                    pts, txt, conf = item[0], str(item[1]).strip(), float(item[2])
                    if conf < 0.45 or not txt:
                        continue
                    texts.append(txt)
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    box_area += max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))

            joined = " ".join(texts).strip()
            wc = len(re.findall(r"[\w']+", joined))
            area_ratio = round(float(np.clip(box_area / img_area, 0.0, 1.0)), 4)
            out = {
                "ocr_text": joined,
                "ocr_word_count": wc,
                "ocr_area_ratio": area_ratio,
                "ocr_optimal_words": _score_optimal_words(wc),
            }
            if key:
                with self._lock:
                    self._cache[key] = out
                    self._dirty += 1
                    if self._dirty >= 25:
                        self.save_cache()
            return out
        except Exception:
            return empty
