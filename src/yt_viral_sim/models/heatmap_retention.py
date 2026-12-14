"""Supervised YouTube Crowd-Heatmap Retention Model (trained on real Most-Replayed curves)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from yt_viral_sim.config import HEATMAP_MODEL_PATH, ensure_dirs
from yt_viral_sim.db.store import DuckDBStore
from yt_viral_sim.features.semantic_onnx import SemanticONNXEngine
from yt_viral_sim.features.text_nlp import TitleSemanticEmbedder, extract_text_features

CROWD_RETENTION_FEATURE_NAMES = [
    "hook_title_semantic",
    "hook_story_tension",
    "hook_word_count_log",
    "hook_has_numbers",
    "hook_question_density",
    "hook_slow_intro_flag",
    "title_curiosity_gap_score",
    "title_specificity_score",
    "title_macro_hook_score",
    "title_clickbait_overkill",
    "duration_log",
]

_SLOW_PATTERNS = (
    "hey guys", "welcome back", "subscribe", "hit the bell",
    "merhaba arkadaşlar", "kanalıma hoş geldiniz", "abone olmayı",
)


def extract_crowd_retention_features(
    title: str,
    opening_text: str,
    duration_s: float = 600.0,
) -> np.ndarray:
    """Extract opening + title features predicting real YouTube crowd heatmap engagement."""
    hook = (opening_text or "").strip()
    words = re.findall(r"[\w']+", hook.lower())
    wc = len(words)

    emb = TitleSemanticEmbedder(n_components=6)
    lex_match = emb.cosine_match(title, hook) if hook else 0.0

    onnx = SemanticONNXEngine.get()
    if onnx.is_enabled() and wc >= 6:
        sigs = onnx.extract_spoken_hook_signals(title, hook)
        sem_match = max(0.0, float(sigs.get("spoken_hook_title_semantic", 0.0)))
        story_tension, _ = onnx.compute_story_tension(hook)
        title_sem = 0.30 * lex_match + 0.70 * sem_match
    else:
        title_sem = lex_match
        story_tension = 0.0

    has_nums = 1.0 if re.search(r"\d", hook) else 0.0
    q_density = min(1.0, hook.count("?") / 2.0)
    slow_flag = 1.0 if any(p in hook.lower() for p in _SLOW_PATTERNS) else 0.0
    t_feats = extract_text_features(title)

    vec = np.array(
        [
            title_sem,
            story_tension,
            math.log1p(wc),
            has_nums,
            q_density,
            slow_flag,
            t_feats["title_curiosity_gap_score"],
            t_feats["title_specificity_score"],
            t_feats["title_macro_hook_score"],
            t_feats["title_clickbait_overkill"],
            math.log1p(max(duration_s, 1.0)),
        ],
        dtype=np.float32,
    )
    return vec


class CrowdHeatmapRetentionModel:
    """RidgeCV supervised predictor trained on real YouTube heatmap_sustained & heatmap_early_retention."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.sustained_model = RidgeCV(alphas=(1.0, 5.0, 15.0, 40.0, 80.0))
        self.early_model = RidgeCV(alphas=(1.0, 5.0, 15.0, 40.0, 80.0))
        self.is_trained = False
        self.cv_metrics: dict[str, Any] = {}

    def fit_and_evaluate(self, store: DuckDBStore, save_path: Path | None = None) -> dict[str, Any]:
        videos = [
            v
            for v in store.get_videos()
            if float(v.get("heatmap_sustained") or -1.0) >= 0.0
        ]
        if len(videos) < 8:
            raise ValueError(f"Need at least 8 videos with real YouTube heatmaps; found {len(videos)}.")

        X = np.stack(
            [
                extract_crowd_retention_features(
                    v["title"],
                    (v.get("spoken_hook") or "").strip() or (v.get("transcript_excerpt") or ""),
                    float(v.get("duration_s") or 600.0),
                )
                for v in videos
            ]
        )
        y_sus = np.array([float(v["heatmap_sustained"]) for v in videos], dtype=np.float64)
        y_early = np.array([float(v["heatmap_early_retention"]) for v in videos], dtype=np.float64)
        cids = [v["channel_id"] for v in videos]

        # Strict Leave-Channel-Out CV
        oof_sus = np.zeros_like(y_sus)
        oof_early = np.zeros_like(y_early)
        unique_cids = sorted(set(cids))
        for held in unique_cids:
            mask = np.array([c == held for c in cids])
            tr = ~mask
            if np.sum(tr) < 5:
                oof_sus[mask] = float(np.mean(y_sus))
                oof_early[mask] = float(np.mean(y_early))
                continue
            sc = StandardScaler().fit(X[tr])
            m_s = RidgeCV(alphas=(5.0, 15.0, 40.0, 80.0)).fit(sc.transform(X[tr]), y_sus[tr])
            m_e = RidgeCV(alphas=(5.0, 15.0, 40.0, 80.0)).fit(sc.transform(X[tr]), y_early[tr])
            oof_sus[mask] = np.clip(m_s.predict(sc.transform(X[mask])), 0.02, 0.98)
            oof_early[mask] = np.clip(m_e.predict(sc.transform(X[mask])), 0.02, 0.98)

        mae_sus = float(np.mean(np.abs(oof_sus - y_sus)))
        mae_early = float(np.mean(np.abs(oof_early - y_early)))
        pr_s, _ = pearsonr(oof_sus, y_sus)
        sp_s, _ = spearmanr(oof_sus, y_sus)

        # Pairwise accuracy within-channel on real crowd sustained engagement
        by_ch: dict[str, list[int]] = defaultdict(list)
        for idx, cid in enumerate(cids):
            by_ch[cid].append(idx)
        pw_hits, pw_tot = 0, 0
        for _cid, idxs in by_ch.items():
            for i in idxs:
                for j in idxs:
                    if y_sus[i] - y_sus[j] >= 0.05:
                        pw_tot += 1
                        if oof_sus[i] >= oof_sus[j]:
                            pw_hits += 1

        # Final fit on all heatmap videos
        X_s = self.scaler.fit_transform(X)
        self.sustained_model.fit(X_s, y_sus)
        self.early_model.fit(X_s, y_early)
        self.is_trained = True

        self.cv_metrics = {
            "n_heatmap_videos": len(videos),
            "n_channels": len(unique_cids),
            "lco_sustained_mae": round(mae_sus, 4),
            "lco_early_mae": round(mae_early, 4),
            "lco_pearson_r": round(0.0 if np.isnan(pr_s) else float(pr_s), 4),
            "lco_spearman_rho": round(0.0 if np.isnan(sp_s) else float(sp_s), 4),
            "within_channel_pairwise_acc": round(pw_hits / max(pw_tot, 1), 4) if pw_tot else None,
            "within_channel_pairs": pw_tot,
        }

        ensure_dirs()
        target = Path(save_path) if save_path else HEATMAP_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return self.cv_metrics

    def predict(self, title: str, opening_text: str, duration_s: float = 600.0) -> dict[str, float] | None:
        if not self.is_trained:
            return None
        vec = extract_crowd_retention_features(title, opening_text, duration_s).reshape(1, -1)
        Xs = self.scaler.transform(vec)
        sus = float(np.clip(self.sustained_model.predict(Xs)[0], 0.05, 0.95))
        early = float(np.clip(self.early_model.predict(Xs)[0], 0.05, 0.95))
        return {
            "predicted_crowd_sustained_pct": round(sus * 100.0, 1),
            "predicted_crowd_early_pct": round(early * 100.0, 1),
        }

    @classmethod
    def load(cls, path: Path | None = None) -> "CrowdHeatmapRetentionModel | None":
        target = Path(path) if path else HEATMAP_MODEL_PATH
        if target.exists():
            try:
                return joblib.load(target)
            except Exception:
                return None
        return None
