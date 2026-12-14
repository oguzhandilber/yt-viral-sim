"""Multi-Objective Nested-CV Calibrated Pairwise Virality Ranker with Confidence Tiering."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from yt_viral_sim.config import LATEST_MODEL_PATH, ensure_dirs
from yt_viral_sim.features.pipeline import (
    CONTEXT_FEATURES,
    CV_COMPACT_FEATURES,
    CV_CORE_FEATURES,
    DURATION_PHYSICS_FEATURES,
    LEGACY_DURATION_FEATURES,
    TEXT_COMPACT_FEATURES,
    TEXT_CORE_FEATURES,
    TEXT_ZERO_REGEX_FEATURES,
    FeaturePipeline,
)
from yt_viral_sim.features.semantic_onnx import (
    CLIP_VISUAL_FEATURE_NAMES,
    CONTRASTIVE_SEMANTIC_FEATURE_NAMES,
    ML_TITLE_FEATURE_NAMES,
)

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


def classify_confidence(prob: float) -> dict[str, str]:
    """Selective / conformal confidence tier based on distance from 0.50."""
    margin = abs(float(prob) - 0.5)
    if margin >= 0.14:
        return {"tier": "HIGH_CONFIDENCE", "label_tr": "Yüksek Güven", "color": "green"}
    if margin >= 0.06:
        return {"tier": "MODERATE", "label_tr": "Orta Güven", "color": "amber"}
    return {
        "tier": "UNCERTAIN_EXTERNAL_SHOCK",
        "label_tr": "Belirsiz / Dış Gündem Bağımlı",
        "color": "red",
    }


class PairwiseViralityRanker:
    """Trainable Continuous-Margin Ridge + Bradley-Terry + Nested-CV Calibrated Ensemble."""

    def __init__(
        self,
        tau_decay_days: float = 240.0,
        feature_groups: tuple[str, ...] | None = None,
        objective_mode: str = "ensemble",
    ) -> None:
        self.tau_decay_days = tau_decay_days
        self.feature_groups = feature_groups
        self.objective_mode = objective_mode  # "bt_only", "ridge_only", "ensemble"
        self.pipeline = FeaturePipeline(feature_groups=feature_groups)
        self.feature_names = list(self.pipeline.feature_names)
        self.scaler = StandardScaler()
        self.best_alpha: float = 20.0
        self.blend_weights: tuple[float, float, float] = (0.0, 1.0, 0.0)  # (ridge, bt, gbdt)
        self.ridge_model = Ridge(alpha=50.0)
        self.bt_model = LogisticRegression(alpha=20.0, max_iter=1000, random_state=42)
        self.gbdt_model: Any = None
        self.cal_temp: float = 1.0
        self.regret_model: Any = None
        self.niche_baseline_vecs: dict[str, np.ndarray] = {}
        self.global_baseline_vec: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float32)
        self.is_trained = False
        self.feature_importances: dict[str, float] = {}
        self.nested_cv_summary: dict[str, Any] = {}

    def _build_pair_dataset(
        self,
        pairs: list[dict[str, Any]],
        video_vecs: dict[str, np.ndarray],
        extra_ab_pairs: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        X_diff: list[np.ndarray] = []
        y_bin: list[int] = []
        y_margin: list[float] = []
        w: list[float] = []
        pair_cids: list[str] = []

        for p in pairs:
            v_pos = video_vecs.get(p["pos_video_id"])
            v_neg = video_vecs.get(p["neg_video_id"])
            if v_pos is None or v_neg is None:
                continue
            age = _days_since(p.get("max_upload_date"))
            decay = math.exp(-age / max(self.tau_decay_days, 1.0))
            log_m = float(np.clip(p.get("log_margin", 0.7), 0.15, 3.2))
            weight = max(0.15, log_m * decay)
            diff = v_pos - v_neg
            cid = str(p.get("channel_id") or "")

            X_diff.append(diff)
            y_bin.append(1)
            y_margin.append(log_m)
            w.append(weight)
            pair_cids.append(cid)

            X_diff.append(-diff)
            y_bin.append(0)
            y_margin.append(-log_m)
            w.append(weight)
            pair_cids.append(cid)

        if extra_ab_pairs:
            for v_win, v_lose, ab_w in extra_ab_pairs:
                diff = v_win - v_lose
                X_diff.append(diff)
                y_bin.append(1)
                y_margin.append(1.2)
                w.append(ab_w)
                pair_cids.append("__ab__")

                X_diff.append(-diff)
                y_bin.append(0)
                y_margin.append(-1.2)
                w.append(ab_w)
                pair_cids.append("__ab__")

        if not X_diff:
            d = len(self.feature_names)
            return np.zeros((0, d), dtype=np.float32), np.zeros(0), np.zeros(0), np.zeros(0), []

        return (
            np.stack(X_diff),
            np.array(y_bin, dtype=np.int32),
            np.array(y_margin, dtype=np.float64),
            np.array(w, dtype=np.float64),
            pair_cids,
        )

    def _fit_gbdt(self, X_scaled: np.ndarray, y_bin: np.ndarray, w: np.ndarray) -> Any:
        if HAS_LGBM and len(X_scaled) >= 24:
            m = lgb.LGBMClassifier(
                n_estimators=28,
                max_depth=2,
                num_leaves=4,
                learning_rate=0.04,
                min_child_samples=max(12, min(32, len(X_scaled) // 6)),
                reg_alpha=3.0,
                reg_lambda=5.0,
                subsample_for_bin=5000,
                random_state=42,
                verbose=-1,
            )
            m.fit(X_scaled, y_bin, sample_weight=w)
            return m
        m = HistGradientBoostingClassifier(
            max_iter=25,
            max_depth=2,
            learning_rate=0.05,
            l2_regularization=4.0,
            min_samples_leaf=max(8, min(25, len(X_scaled) // 8)),
            random_state=42,
        )
        m.fit(X_scaled, y_bin, sample_weight=w)
        return m

    def _nested_lco_select_and_calibrate(
        self,
        X_pair: np.ndarray,
        y_bin: np.ndarray,
        y_margin: np.ndarray,
        w_pair: np.ndarray,
        pair_cids: list[str],
    ) -> tuple[float, tuple[float, float, float], float, dict[str, Any]]:
        """Run internal Leave-Channel-Out CV to pick alpha & blend weights, then fit monotonic OOF temperature T."""
        unique_cids = [c for c in sorted(set(pair_cids)) if c != "__ab__"]
        if len(unique_cids) < 3 or len(X_pair) < 20:
            return 20.0, (0.0, 1.0, 0.0), 1.0, {"used_nested_cv": False}

        cids_arr = np.array(pair_cids)
        alphas = [15.0, 40.0, 80.0]
        if self.objective_mode == "bt_only":
            blends = [(0.0, 1.0, 0.0)]
        elif self.objective_mode == "ridge_only":
            blends = [(1.0, 0.0, 0.0)]
        else:
            blends = [(0.0, 1.0, 0.0), (0.30, 0.70, 0.0)]

        best_score = -1.0
        best_alpha = 20.0
        best_blend = blends[0]
        best_oof_logits: np.ndarray | None = None
        best_oof_y: np.ndarray | None = None

        for alpha in alphas:
            fold_logits_bt: list[np.ndarray] = []
            fold_logits_rg: list[np.ndarray] = []
            fold_ys: list[np.ndarray] = []

            for held_cid in unique_cids:
                val_mask = cids_arr == held_cid
                tr_mask = ~val_mask
                if np.sum(val_mask) < 2 or np.sum(tr_mask) < 8:
                    continue
                sc = StandardScaler().fit(X_pair[tr_mask])
                X_tr_s = sc.transform(X_pair[tr_mask])
                X_va_s = sc.transform(X_pair[val_mask])

                bt = LogisticRegression(alpha=alpha, max_iter=800, random_state=42)
                bt.fit(X_tr_s, y_bin[tr_mask], sample_weight=w_pair[tr_mask])
                lg_bt = bt.decision_function(X_va_s)

                rg = Ridge(alpha=alpha * 3.0)
                rg.fit(X_tr_s, y_margin[tr_mask], sample_weight=w_pair[tr_mask])
                lg_rg = rg.predict(X_va_s) * 1.35

                fold_logits_bt.append(lg_bt)
                fold_logits_rg.append(lg_rg)
                fold_ys.append(y_bin[val_mask])

            if not fold_ys:
                continue
            oof_bt = np.concatenate(fold_logits_bt)
            oof_rg = np.concatenate(fold_logits_rg)
            oof_y = np.concatenate(fold_ys)

            for wr, wb, wg in blends:
                comb = wr * oof_rg + wb * oof_bt
                probs = 1.0 / (1.0 + np.exp(-np.clip(comb, -12.0, 12.0)))
                acc = float(np.mean((probs >= 0.5) == (oof_y == 1)))
                auc = float(roc_auc_score(oof_y, probs)) if len(np.unique(oof_y)) > 1 else 0.5
                brier = float(brier_score_loss(oof_y, probs))
                obj = 0.60 * auc + 0.40 * acc - 0.30 * brier
                if obj > best_score:
                    best_score = obj
                    best_alpha = alpha
                    best_blend = (wr, wb, wg)
                    best_oof_logits = comb
                    best_oof_y = oof_y

        # Strictly monotonic temperature scaling on OOF logits (never flips a prediction sign!)
        cal_temp = 1.0
        if best_oof_logits is not None and best_oof_y is not None and len(best_oof_y) >= 10:
            def _brier_loss(temp: float) -> float:
                p = 1.0 / (1.0 + np.exp(-np.clip(best_oof_logits / max(temp, 0.25), -12.0, 12.0)))
                return float(brier_score_loss(best_oof_y, p))

            res = minimize_scalar(_brier_loss, bounds=(0.6, 3.5), method="bounded")
            cal_temp = float(np.clip(res.x, 0.6, 3.5))

        return (
            best_alpha,
            best_blend,
            round(cal_temp, 4),
            {
                "used_nested_cv": True,
                "best_alpha": best_alpha,
                "best_blend": best_blend,
                "cal_temp": round(cal_temp, 4),
                "oof_score": round(best_score, 4),
            },
        )

    def fit(
        self,
        videos: list[dict[str, Any]],
        pairs: list[dict[str, Any]],
        extra_ab_pairs: list[dict[str, Any]] | None = None,
        use_nested_cv: bool = True,
    ) -> dict[str, Any]:
        """Fit feature pipeline, nested-CV selected Multi-Objective Ranker, OOF calibrator, and regret model."""
        thumb_cache = self.pipeline.fit_context(videos)

        video_vecs: dict[str, np.ndarray] = {}
        sat_X: list[np.ndarray] = []
        sat_y: list[float] = []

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
                channel_id=v.get("channel_id"),
                spoken_hook=v.get("spoken_hook") or "",
                precomputed_ocr={
                    "ocr_text": v.get("ocr_text", ""),
                    "ocr_word_count": v.get("ocr_word_count", 0),
                    "ocr_area_ratio": v.get("ocr_area_ratio", 0.0),
                },
                precomputed_demand={
                    "ext_wiki_entity": v.get("ext_wiki_entity", ""),
                    "ext_wiki_log_tam": v.get("ext_wiki_log_tam", 0.0),
                    "ext_wiki_trend_spike": v.get("ext_wiki_trend_spike", 0.0),
                },
            )
            video_vecs[vid] = vec

            overkill = diag["features"].get("title_clickbait_overkill", 0.0)
            z_like = (float(v.get("like_rate") or 0.0) - med_like) / std_like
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

        X_pair, y_pair, y_margin, w_pair, pair_cids = self._build_pair_dataset(
            pairs, video_vecs, extra_ab_pairs=ab_vecs
        )
        if len(X_pair) < 4:
            raise ValueError("Need at least 2 counterfactual pairs (4 mirrored samples) to train PairwiseViralityRanker.")

        if use_nested_cv:
            best_alpha, best_blend, cal_temp, cv_info = self._nested_lco_select_and_calibrate(
                X_pair, y_pair, y_margin, w_pair, pair_cids
            )
        else:
            best_alpha = 20.0
            best_blend = (0.0, 1.0, 0.0) if self.objective_mode == "bt_only" else (0.30, 0.70, 0.0)
            cal_temp = 1.0
            cv_info = {"used_nested_cv": False}

        self.best_alpha = best_alpha
        self.blend_weights = best_blend
        self.cal_temp = cal_temp
        self.nested_cv_summary = cv_info

        X_scaled = self.scaler.fit_transform(X_pair)
        self.bt_model = LogisticRegression(alpha=best_alpha, max_iter=1000, random_state=42)
        self.bt_model.fit(X_scaled, y_pair, sample_weight=w_pair)

        self.ridge_model = Ridge(alpha=best_alpha * 3.0)
        self.ridge_model.fit(X_scaled, y_margin, sample_weight=w_pair)
        self.gbdt_model = None

        by_niche_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
        for v in videos:
            by_niche_vecs[v.get("niche") or "general"].append(video_vecs[v["video_id"]])
        self.niche_baseline_vecs = {
            n: np.median(np.stack(vs), axis=0).astype(np.float32) for n, vs in by_niche_vecs.items()
        }
        if video_vecs:
            self.global_baseline_vec = np.median(np.stack(list(video_vecs.values())), axis=0).astype(np.float32)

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
            "backend": f"nested_cv_ensemble(alpha={best_alpha}, blend={best_blend})",
            "nested_cv": cv_info,
        }

    def _raw_logit_from_scaled(self, X_scaled: np.ndarray) -> np.ndarray:
        wr, wb, wg = self.blend_weights
        lg_bt = self.bt_model.decision_function(X_scaled)
        lg_rg = self.ridge_model.predict(X_scaled) * 1.4
        if wg > 0.0 and self.gbdt_model is not None:
            p_gb = np.clip(self.gbdt_model.predict_proba(X_scaled)[:, 1], 0.04, 0.96)
            lg_gb = np.log(p_gb / (1.0 - p_gb))
        else:
            lg_gb = np.zeros_like(lg_bt)
        return wr * lg_rg + wb * lg_bt + wg * lg_gb

    def predict_pair_prob(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Predict OOF-temperature-calibrated probability P(A outperforms B)."""
        if not self.is_trained:
            return 0.5
        diff = (vec_a - vec_b).reshape(1, -1)
        X_scaled = self.scaler.transform(diff)
        logit = float(self._raw_logit_from_scaled(X_scaled)[0]) / max(getattr(self, "cal_temp", 1.0), 0.25)
        prob = 1.0 / (1.0 + math.exp(-float(np.clip(logit, -10.0, 10.0))))
        return float(np.clip(prob, 0.04, 0.96))

    def predict_pair_detail(self, vec_a: np.ndarray, vec_b: np.ndarray) -> dict[str, Any]:
        p = self.predict_pair_prob(vec_a, vec_b)
        return {"prob_a_beats_b": round(p, 4), **classify_confidence(p)}

    def _decompose_attribution(self, diff_scaled: np.ndarray) -> dict[str, float]:
        """Decompose latent utility contribution across Visual, Title/TAM, Duration, and Context."""
        wr, wb, _ = self.blend_weights
        eff_coef = wr * (self.ridge_model.coef_ * 1.35) + wb * self.bt_model.coef_[0]
        contribs = diff_scaled[0] * eff_coef
        c_map = {name: float(val) for name, val in zip(self.feature_names, contribs)}

        vis_keys = set(CV_CORE_FEATURES) | set(CV_COMPACT_FEATURES) | set(CLIP_VISUAL_FEATURE_NAMES) | {"sem_visual_contrast"}
        ttl_keys = (
            set(TEXT_CORE_FEATURES)
            | set(TEXT_COMPACT_FEATURES)
            | set(TEXT_ZERO_REGEX_FEATURES)
            | set(ML_TITLE_FEATURE_NAMES)
            | {"sem_title_appeal_contrast", "sem_title_pos_peak", "sem_title_neg_peak"}
        )
        dur_keys = set(DURATION_PHYSICS_FEATURES) | set(LEGACY_DURATION_FEATURES)
        ctx_keys = set(CONTEXT_FEATURES)

        return {
            "visual_packaging": round(sum(c_map.get(k, 0.0) for k in vis_keys), 3),
            "title_tam": round(sum(c_map.get(k, 0.0) for k in ttl_keys), 3),
            "duration_fit": round(sum(c_map.get(k, 0.0) for k in dur_keys), 3),
            "novelty_crowding": round(sum(c_map.get(k, 0.0) for k in ctx_keys), 3),
        }

    def score_package(
        self,
        title: str,
        niche: str = "general",
        fmt: str = "long_form",
        duration_s: float = 600.0,
        image_path: str | None = None,
        image_bytes: bytes | None = None,
        channel_id: str | None = None,
        spoken_hook: str = "",
        precomputed_ocr: dict[str, Any] | None = None,
        precomputed_demand: dict[str, Any] | None = None,
        live_external_demand: bool = False,
    ) -> dict[str, Any]:
        """Compute latent utility, regret risk, confidence tier, and decomposed attribution."""
        vec, diag = self.pipeline.extract_vector(
            title=title,
            niche=niche,
            fmt=fmt,
            duration_s=duration_s,
            image_path=image_path,
            image_bytes=image_bytes,
            channel_id=channel_id,
            spoken_hook=spoken_hook,
            precomputed_ocr=precomputed_ocr,
            precomputed_demand=precomputed_demand,
            live_external_demand=live_external_demand,
        )
        feats = diag["features"]

        if not self.is_trained:
            heuristic_u = (
                0.8 * feats["title_curiosity_gap_score"]
                + 0.6 * feats["title_specificity_score"]
                + 0.7 * feats["thumb_blink_convergence"]
                + 0.4 * feats["ctx_visual_novelty"]
                - 0.7 * feats["title_clickbait_overkill"]
                - 0.5 * feats["ctx_crowding_index"]
            )
            regret = float(np.clip(0.25 + 0.55 * feats["title_clickbait_overkill"], 0.05, 0.95))
            return {
                "utility": round(float(heuristic_u), 4),
                "regret_risk": round(regret, 4),
                "confidence": classify_confidence(0.55),
                "attribution": {"visual_packaging": 0.0, "title_tam": 0.0, "duration_fit": 0.0, "novelty_crowding": 0.0},
                "vector": vec,
                "diagnostics": diag,
                "trained": False,
            }

        baseline = self.niche_baseline_vecs.get(niche, self.global_baseline_vec)
        diff_scaled = self.scaler.transform((vec - baseline).reshape(1, -1))
        X_scaled = self.scaler.transform(vec.reshape(1, -1))

        logit = float(self._raw_logit_from_scaled(diff_scaled)[0])
        crowding = feats["ctx_crowding_index"]
        crowding_penalty = max(0.0, crowding - 0.78) * 1.5
        utility = logit - crowding_penalty

        p_vs_base = float(self.predict_pair_prob(vec, baseline))
        conf = classify_confidence(p_vs_base)
        attr = self._decompose_attribution(diff_scaled)

        overkill = feats["title_clickbait_overkill"]
        if self.regret_model is not None:
            sat_pred = float(np.clip(self.regret_model.predict(X_scaled)[0], 0.0, 1.0))
        else:
            sat_pred = 0.55
        regret_risk = float(np.clip((1.0 - sat_pred) * 0.7 + overkill * 0.45, 0.04, 0.96))

        return {
            "utility": round(float(utility), 4),
            "regret_risk": round(regret_risk, 4),
            "confidence": conf,
            "attribution": attr,
            "vector": vec,
            "diagnostics": diag,
            "trained": True,
        }

    def _compute_feature_importances(self) -> dict[str, float]:
        wr, wb, _ = self.blend_weights
        bt_abs = np.abs(self.bt_model.coef_[0])
        rg_abs = np.abs(self.ridge_model.coef_)
        if bt_abs.sum() > 0:
            bt_abs = bt_abs / bt_abs.sum()
        if rg_abs.sum() > 0:
            rg_abs = rg_abs / rg_abs.sum()
        combined = wr * rg_abs + wb * bt_abs
        if combined.sum() > 0:
            combined = combined / combined.sum()

        pairs = sorted(
            [(name, round(float(val), 4)) for name, val in zip(self.feature_names, combined)],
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
                obj = joblib.load(target)
                if not hasattr(obj, "ridge_model"):
                    return None
                return obj
            except Exception:
                return None
        return None
