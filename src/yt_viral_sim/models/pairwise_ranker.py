"""Bradley-Terry + GBDT Pairwise Virality Ranker with Regret Penalty & Isotonic Calibration."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from yt_viral_sim.config import LATEST_MODEL_PATH, ensure_dirs
from yt_viral_sim.features.pipeline import FEATURE_NAMES, FeaturePipeline

try:
    import lightgbm as lgb

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def _days_since(date_str: str | None) -> float:
    if date_str and len(date_str) == 8:
        try:
            dt = datetime.strptime(date_str, "%Y%m%d")
            return max(0.0, (datetime.now() - dt).days)
        except ValueError:
            pass
    return 60.0


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


class PairwiseViralityRanker:
    """Trainable Bradley-Terry + GBDT ensemble with Satisfaction/Regret Auditor."""

    def __init__(self, tau_decay_days: float = 180.0) -> None:
        self.tau_decay_days = tau_decay_days
        self.pipeline = FeaturePipeline()
        self.scaler = StandardScaler()
        self.bt_model = LogisticRegression(alpha=20.0, max_iter=1000, random_state=42)
        self.gbdt_model: Any = None
        self.calibrator: LogisticRegression | None = None
        self.regret_model: Any = None
        self.niche_baseline_vecs: dict[str, np.ndarray] = {}
        self.global_baseline_vec: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.is_trained = False
        self.feature_names = list(FEATURE_NAMES)
        self.feature_importances: dict[str, float] = {}

    def _build_pair_dataset(
        self,
        pairs: list[dict[str, Any]],
        video_vecs: dict[str, np.ndarray],
        extra_ab_pairs: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_diff: list[np.ndarray] = []
        y: list[int] = []
        w: list[float] = []

        for p in pairs:
            v_pos = video_vecs.get(p["pos_video_id"])
            v_neg = video_vecs.get(p["neg_video_id"])
            if v_pos is None or v_neg is None:
                continue
            age = _days_since(p.get("max_upload_date"))
            decay = math.exp(-age / max(self.tau_decay_days, 1.0))
            weight = max(0.15, float(p.get("log_margin", 0.7)) * decay)
            diff = v_pos - v_neg
            X_diff.append(diff)
            y.append(1)
            w.append(weight)
            # Symmetric antisymmetric mirror
            X_diff.append(-diff)
            y.append(0)
            w.append(weight)

        if extra_ab_pairs:
            for v_win, v_lose, ab_w in extra_ab_pairs:
                diff = v_win - v_lose
                X_diff.append(diff)
                y.append(1)
                w.append(ab_w)
                X_diff.append(-diff)
                y.append(0)
                w.append(ab_w)

        if not X_diff:
            return np.zeros((0, len(self.feature_names)), dtype=np.float32), np.zeros(0), np.zeros(0)

        return np.stack(X_diff), np.array(y, dtype=np.int32), np.array(w, dtype=np.float64)

    def fit(
        self,
        videos: list[dict[str, Any]],
        pairs: list[dict[str, Any]],
        extra_ab_pairs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Fit feature pipeline, Bradley-Terry + GBDT pairwise models, calibrator, and regret model."""
        thumb_cache = self.pipeline.fit_context(videos)

        video_vecs: dict[str, np.ndarray] = {}
        sat_X: list[np.ndarray] = []
        sat_y: list[float] = []

        # Normalized engagement satisfaction target (within-dataset z-like score)
        like_rates = [float(v.get("like_rate") or 0.0) for v in videos]
        med_like = float(np.median(like_rates)) if like_rates else 0.03
        std_like = max(float(np.std(like_rates)) if like_rates else 0.02, 0.005)

        for v in videos:
            vid = v["video_id"]
            vec, diag = self.pipeline.extract_vector(
                title=v.get("title", ""),
                niche=v.get("niche", "general"),
                fmt=v.get("format", "long_form"),
                duration_s=float(v.get("duration_s") or 600.0),
                image_path=v.get("thumbnail_path") or None,
                precomputed_thumb=thumb_cache.get(vid),
                video_id=vid,
            )
            video_vecs[vid] = vec

            overkill = diag["features"].get("title_clickbait_overkill", 0.0)
            z_like = (float(v.get("like_rate") or 0.0) - med_like) / std_like
            # Higher satisfaction if high like_rate & low overkill clickbait
            satisfaction = float(np.clip(0.5 + 0.18 * z_like - 0.35 * overkill, 0.0, 1.0))
            sat_X.append(vec)
            sat_y.append(satisfaction)

        ab_vecs: list[tuple[np.ndarray, np.ndarray, float]] = []
        if extra_ab_pairs:
            for ab in extra_ab_pairs:
                vw, _ = self.pipeline.extract_vector(
                    title=ab["winner_title"],
                    niche=ab.get("niche", "general"),
                    image_path=ab.get("winner_thumb_path") or None,
                )
                vl, _ = self.pipeline.extract_vector(
                    title=ab["loser_title"],
                    niche=ab.get("niche", "general"),
                    image_path=ab.get("loser_thumb_path") or None,
                )
                share_diff = abs(float(ab.get("winner_watch_share", 0.6)) - 0.5)
                ab_vecs.append((vw, vl, 2.5 + 4.0 * share_diff))

        X_pair, y_pair, w_pair = self._build_pair_dataset(pairs, video_vecs, extra_ab_pairs=ab_vecs)
        if len(X_pair) < 4:
            raise ValueError("Need at least 2 counterfactual pairs (4 mirrored samples) to train PairwiseViralityRanker.")

        X_scaled = self.scaler.fit_transform(X_pair)
        self.bt_model.fit(X_scaled, y_pair, sample_weight=w_pair)

        if HAS_LGBM and len(X_pair) >= 24:
            self.gbdt_model = lgb.LGBMClassifier(
                n_estimators=28,
                max_depth=2,
                num_leaves=4,
                learning_rate=0.04,
                min_child_samples=max(12, min(32, len(X_pair) // 6)),
                reg_alpha=3.0,
                reg_lambda=5.0,
                subsample_for_bin=5000,
                random_state=42,
                verbose=-1,
            )
            self.gbdt_model.fit(X_scaled, y_pair, sample_weight=w_pair)
        else:
            self.gbdt_model = HistGradientBoostingClassifier(
                max_iter=25,
                max_depth=2,
                learning_rate=0.05,
                l2_regularization=4.0,
                min_samples_leaf=max(8, min(25, len(X_pair) // 8)),
                random_state=42,
            )
            self.gbdt_model.fit(X_scaled, y_pair, sample_weight=w_pair)

        # Store niche baseline vectors so score_package passes authentic difference vectors (x - niche_baseline)
        by_niche_vecs: dict[str, list[np.ndarray]] = {}
        for v in videos:
            by_niche_vecs.setdefault(v.get("niche") or "general", []).append(video_vecs[v["video_id"]])
        self.niche_baseline_vecs = {
            n: np.median(np.stack(vs), axis=0).astype(np.float32) for n, vs in by_niche_vecs.items()
        }
        if video_vecs:
            self.global_baseline_vec = np.median(np.stack(list(video_vecs.values())), axis=0).astype(np.float32)

        # Smooth Platt scaling with damping (prevents 0.02/0.98 overconfidence)
        raw_probs = np.clip(self._raw_pair_prob_from_scaled(X_scaled), 0.05, 0.95)
        raw_logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
        self.calibrator = LogisticRegression(alpha=4.0, max_iter=500, random_state=42)
        self.calibrator.fit(raw_logits, y_pair, sample_weight=w_pair)

        # Fit satisfaction/regret predictor
        if len(sat_X) >= 10:
            X_sat = self.scaler.transform(np.stack(sat_X))
            self.regret_model = GradientBoostingRegressor(
                n_estimators=40, max_depth=3, learning_rate=0.08, random_state=42
            )
            self.regret_model.fit(X_sat, np.array(sat_y))
            reg_pred = self.regret_model.predict(X_sat)
            ss_res = float(np.sum((np.array(sat_y) - reg_pred) ** 2))
            ss_tot = float(np.sum((np.array(sat_y) - np.mean(sat_y)) ** 2)) + 1e-8
            regret_r2 = round(1.0 - ss_res / ss_tot, 4)
        else:
            X_sat = self.scaler.transform(np.stack(sat_X)) if sat_X else np.zeros((1, len(self.feature_names)))
            self.regret_model = Ridge(alpha=1.0)
            if sat_X:
                self.regret_model.fit(X_sat, np.array(sat_y))
            regret_r2 = 0.0

        self.is_trained = True
        self.feature_importances = self._compute_feature_importances()
        return {
            "n_videos": len(videos),
            "n_pair_samples": len(X_pair),
            "regret_r2": regret_r2,
            "backend": "lightgbm+bradley_terry" if (HAS_LGBM and len(X_pair) >= 24) else "hist_gbdt+bradley_terry",
        }

    def _raw_pair_prob_from_scaled(self, X_scaled: np.ndarray) -> np.ndarray:
        p_bt = self.bt_model.predict_proba(X_scaled)[:, 1]
        if self.gbdt_model is not None:
            p_gb = self.gbdt_model.predict_proba(X_scaled)[:, 1]
            return 0.78 * p_bt + 0.22 * p_gb
        return p_bt

    def predict_pair_prob(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Predict calibrated probability P(A outperforms B)."""
        if not self.is_trained:
            return 0.5
        diff = (vec_a - vec_b).reshape(1, -1)
        X_scaled = self.scaler.transform(diff)
        raw = float(np.clip(self._raw_pair_prob_from_scaled(X_scaled)[0], 0.04, 0.96))
        if self.calibrator is not None:
            logit = np.array([[math.log(raw / (1.0 - raw))]])
            cal = float(self.calibrator.predict_proba(logit)[0, 1])
            return float(np.clip(cal, 0.04, 0.96))
        return float(np.clip(raw, 0.04, 0.96))

    def score_package(
        self,
        title: str,
        niche: str = "general",
        fmt: str = "long_form",
        duration_s: float = 600.0,
        image_path: str | None = None,
        image_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Compute latent utility s_theta(x), regret risk, and feature diagnostics."""
        vec, diag = self.pipeline.extract_vector(
            title=title,
            niche=niche,
            fmt=fmt,
            duration_s=duration_s,
            image_path=image_path,
            image_bytes=image_bytes,
        )
        feats = diag["features"]

        if not self.is_trained:
            # Sensible prior before first training run
            heuristic_u = (
                0.8 * feats["title_curiosity_gap_score"]
                + 0.6 * feats["title_specificity_score"]
                + 0.5 * feats["title_optimal_len_score"]
                + 0.7 * feats["thumb_blink_convergence"]
                + 0.4 * feats["ctx_visual_novelty"]
                - 0.7 * feats["title_clickbait_overkill"]
                - 0.5 * feats["ctx_crowding_index"]
            )
            regret = float(np.clip(0.25 + 0.55 * feats["title_clickbait_overkill"], 0.05, 0.95))
            return {
                "utility": round(float(heuristic_u), 4),
                "regret_risk": round(regret, 4),
                "vector": vec,
                "diagnostics": diag,
                "trained": False,
            }

        baseline = self.niche_baseline_vecs.get(niche, self.global_baseline_vec)
        diff_scaled = self.scaler.transform((vec - baseline).reshape(1, -1))
        X_scaled = self.scaler.transform(vec.reshape(1, -1))
        bt_logit = float(self.bt_model.decision_function(diff_scaled)[0])
        p_vs_base = float(np.clip(self._raw_pair_prob_from_scaled(diff_scaled)[0], 0.03, 0.97))
        gbdt_logit = float(math.log(p_vs_base / (1.0 - p_vs_base)))

        # Apply Red-Team Crowding Index penalty when saturation is high (>0.78)
        crowding = feats["ctx_crowding_index"]
        crowding_penalty = max(0.0, crowding - 0.78) * 1.8
        overkill = feats["title_clickbait_overkill"]

        utility = 0.60 * bt_logit + 0.40 * gbdt_logit - crowding_penalty

        # Regret risk (1 - predicted satisfaction) boosted by clickbait overkill
        if self.regret_model is not None:
            sat_pred = float(np.clip(self.regret_model.predict(X_scaled)[0], 0.0, 1.0))
        else:
            sat_pred = 0.55
        regret_risk = float(np.clip((1.0 - sat_pred) * 0.7 + overkill * 0.45, 0.04, 0.96))

        return {
            "utility": round(float(utility), 4),
            "regret_risk": round(regret_risk, 4),
            "vector": vec,
            "diagnostics": diag,
            "trained": True,
        }

    def _compute_feature_importances(self) -> dict[str, float]:
        coefs = np.abs(self.bt_model.coef_[0])
        if coefs.sum() > 0:
            coefs = coefs / coefs.sum()
        if hasattr(self.gbdt_model, "feature_importances_"):
            gb_imp = np.asarray(self.gbdt_model.feature_importances_, dtype=np.float64)
            if gb_imp.sum() > 0:
                gb_imp = gb_imp / gb_imp.sum()
                combined = 0.55 * coefs + 0.45 * gb_imp
            else:
                combined = coefs
        else:
            combined = coefs

        pairs = sorted(
            [(name, round(float(val), 4)) for name, val in zip(self.feature_names, combined) if not name.startswith("title_svd_")],
            key=lambda x: x[1],
            reverse=True,
        )
        return dict(pairs[:15])

    def save(self, path: Path | None = None) -> Path:
        ensure_dirs()
        target = Path(path) if path else LATEST_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "PairwiseViralityRanker | None":
        target = Path(path) if path else LATEST_MODEL_PATH
        if target.exists():
            try:
                return joblib.load(target)
            except Exception:
                return None
        return None
