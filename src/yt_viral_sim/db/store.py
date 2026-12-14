"""Thread-safe DuckDB persistence for mined videos, counterfactual pairs, model runs, and portfolio state."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from yt_viral_sim.config import DB_PATH, ensure_dirs


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class DuckDBStore:
    """Thread-safe wrapper around DuckDB for yt-viral-sim."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        ensure_dirs()
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS channels (
                    channel_id VARCHAR PRIMARY KEY,
                    handle VARCHAR,
                    name VARCHAR,
                    niche VARCHAR,
                    language VARCHAR DEFAULT 'en',
                    follower_count BIGINT DEFAULT 0,
                    median_views_30 DOUBLE DEFAULT 0.0,
                    updated_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS videos (
                    video_id VARCHAR PRIMARY KEY,
                    channel_id VARCHAR,
                    niche VARCHAR,
                    format VARCHAR,
                    title VARCHAR,
                    duration_s DOUBLE DEFAULT 0.0,
                    upload_date VARCHAR,
                    view_count BIGINT DEFAULT 0,
                    like_count BIGINT DEFAULT 0,
                    comment_count BIGINT DEFAULT 0,
                    like_rate DOUBLE DEFAULT 0.0,
                    comment_rate DOUBLE DEFAULT 0.0,
                    velocity_per_day DOUBLE DEFAULT 0.0,
                    outlier_score DOUBLE DEFAULT 1.0,
                    thumbnail_url VARCHAR,
                    thumbnail_path VARCHAR,
                    transcript_excerpt VARCHAR DEFAULT '',
                    spoken_hook VARCHAR DEFAULT '',
                    heatmap_json VARCHAR DEFAULT '',
                    heatmap_early_retention DOUBLE DEFAULT -1.0,
                    heatmap_sustained DOUBLE DEFAULT -1.0,
                    heatmap_tail_hold DOUBLE DEFAULT -1.0,
                    heatmap_peaks INTEGER DEFAULT 0,
                    ocr_text VARCHAR DEFAULT '',
                    ocr_word_count INTEGER DEFAULT 0,
                    ocr_area_ratio DOUBLE DEFAULT 0.0,
                    ext_wiki_entity VARCHAR DEFAULT '',
                    ext_wiki_log_tam DOUBLE DEFAULT 0.0,
                    ext_wiki_trend_spike DOUBLE DEFAULT 0.0,
                    mined_at TIMESTAMP
                );
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS spoken_hook VARCHAR DEFAULT '';
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS heatmap_json VARCHAR DEFAULT '';
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS heatmap_early_retention DOUBLE DEFAULT -1.0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS heatmap_sustained DOUBLE DEFAULT -1.0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS heatmap_tail_hold DOUBLE DEFAULT -1.0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS heatmap_peaks INTEGER DEFAULT 0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS ocr_text VARCHAR DEFAULT '';
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS ocr_word_count INTEGER DEFAULT 0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS ocr_area_ratio DOUBLE DEFAULT 0.0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS ext_wiki_entity VARCHAR DEFAULT '';
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS ext_wiki_log_tam DOUBLE DEFAULT 0.0;
                ALTER TABLE videos ADD COLUMN IF NOT EXISTS ext_wiki_trend_spike DOUBLE DEFAULT 0.0;
                CREATE TABLE IF NOT EXISTS counterfactual_pairs (
                    pair_id VARCHAR PRIMARY KEY,
                    channel_id VARCHAR,
                    niche VARCHAR,
                    format VARCHAR,
                    pos_video_id VARCHAR,
                    neg_video_id VARCHAR,
                    pos_outlier DOUBLE,
                    neg_outlier DOUBLE,
                    log_margin DOUBLE,
                    days_apart INTEGER,
                    max_upload_date VARCHAR,
                    created_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS model_runs (
                    run_id VARCHAR PRIMARY KEY,
                    trained_at TIMESTAMP,
                    n_videos INTEGER,
                    n_pairs INTEGER,
                    train_pairs INTEGER,
                    val_pairs INTEGER,
                    pairwise_accuracy DOUBLE,
                    kendall_tau DOUBLE,
                    brier_score DOUBLE,
                    ece DOUBLE,
                    regret_r2 DOUBLE,
                    feature_importance_json VARCHAR,
                    model_path VARCHAR
                );
                CREATE TABLE IF NOT EXISTS studio_telemetry (
                    video_id VARCHAR PRIMARY KEY,
                    channel_name VARCHAR,
                    title VARCHAR,
                    niche VARCHAR,
                    format VARCHAR,
                    impressions BIGINT DEFAULT 0,
                    browse_ctr DOUBLE DEFAULT 0.0,
                    suggested_ctr DOUBLE DEFAULT 0.0,
                    avd_s DOUBLE DEFAULT 0.0,
                    duration_s DOUBLE DEFAULT 0.0,
                    retention_30s DOUBLE DEFAULT 0.0,
                    like_rate DOUBLE DEFAULT 0.0,
                    subs_per_1k DOUBLE DEFAULT 0.0,
                    rpm_usd DOUBLE DEFAULT 0.0,
                    views_72h BIGINT DEFAULT 0,
                    imported_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS ab_test_results (
                    test_id VARCHAR PRIMARY KEY,
                    video_title VARCHAR,
                    niche VARCHAR,
                    winner_title VARCHAR,
                    loser_title VARCHAR,
                    winner_thumb_path VARCHAR DEFAULT '',
                    loser_thumb_path VARCHAR DEFAULT '',
                    winner_watch_share DOUBLE DEFAULT 0.5,
                    loser_watch_share DOUBLE DEFAULT 0.5,
                    imported_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS false_positive_traps (
                    trap_id VARCHAR PRIMARY KEY,
                    title VARCHAR,
                    niche VARCHAR,
                    predicted_score DOUBLE,
                    actual_outcome DOUBLE,
                    failure_reason VARCHAR,
                    created_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS portfolio_channels (
                    channel_key VARCHAR PRIMARY KEY,
                    name VARCHAR,
                    role VARCHAR,
                    niche VARCHAR,
                    language VARCHAR DEFAULT 'en',
                    format VARCHAR DEFAULT 'long_form',
                    adsense_cluster VARCHAR DEFAULT 'cluster_a',
                    videos_published INTEGER DEFAULT 0,
                    avg_ctr DOUBLE DEFAULT 0.0,
                    avg_retention_30s DOUBLE DEFAULT 0.0,
                    avg_viewed_rate DOUBLE DEFAULT 0.0,
                    avg_rpm_usd DOUBLE DEFAULT 0.0,
                    sponsor_erpm_usd DOUBLE DEFAULT 0.0,
                    prod_cost_usd DOUBLE DEFAULT 0.0,
                    alpha_wins DOUBLE DEFAULT 1.0,
                    beta_losses DOUBLE DEFAULT 1.0,
                    status VARCHAR DEFAULT 'probe',
                    created_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    exp_id VARCHAR PRIMARY KEY,
                    channel_key VARCHAR,
                    concept_title VARCHAR,
                    format VARCHAR,
                    sim_win_rate DOUBLE,
                    sim_retention_30s DOUBLE,
                    sim_regret_risk DOUBLE,
                    actual_ctr DOUBLE,
                    actual_retention_30s DOUBLE,
                    decision VARCHAR,
                    created_at TIMESTAMP
                );
                """
            )

    def _fetchall_dicts(self, query: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(query, params or [])
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def upsert_channel(self, ch: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO channels
                (channel_id, handle, name, niche, language, follower_count, median_views_30, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ch["channel_id"],
                    ch.get("handle", ""),
                    ch.get("name", ""),
                    ch.get("niche", "general"),
                    ch.get("language", "en"),
                    int(ch.get("follower_count") or 0),
                    float(ch.get("median_views_30") or 0.0),
                    ch.get("updated_at") or _utcnow(),
                ],
            )

    def upsert_videos(self, videos: list[dict[str, Any]]) -> None:
        if not videos:
            return
        with self._lock:
            for v in videos:
                self._conn.execute(
                    """
                    INSERT INTO videos
                    (video_id, channel_id, niche, format, title, duration_s, upload_date,
                     view_count, like_count, comment_count, like_rate, comment_rate,
                     velocity_per_day, outlier_score, thumbnail_url, thumbnail_path,
                     transcript_excerpt, spoken_hook, heatmap_json, heatmap_early_retention,
                     heatmap_sustained, heatmap_tail_hold, heatmap_peaks,
                     ocr_text, ocr_word_count, ocr_area_ratio,
                     ext_wiki_entity, ext_wiki_log_tam, ext_wiki_trend_spike, mined_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (video_id) DO UPDATE SET
                        view_count = excluded.view_count,
                        like_count = excluded.like_count,
                        comment_count = excluded.comment_count,
                        like_rate = excluded.like_rate,
                        comment_rate = excluded.comment_rate,
                        velocity_per_day = excluded.velocity_per_day,
                        thumbnail_url = excluded.thumbnail_url,
                        thumbnail_path = CASE WHEN excluded.thumbnail_path != '' THEN excluded.thumbnail_path ELSE videos.thumbnail_path END,
                        heatmap_json = CASE WHEN excluded.heatmap_json != '' THEN excluded.heatmap_json ELSE videos.heatmap_json END,
                        heatmap_early_retention = CASE WHEN excluded.heatmap_early_retention >= 0 THEN excluded.heatmap_early_retention ELSE videos.heatmap_early_retention END,
                        heatmap_sustained = CASE WHEN excluded.heatmap_sustained >= 0 THEN excluded.heatmap_sustained ELSE videos.heatmap_sustained END,
                        heatmap_tail_hold = CASE WHEN excluded.heatmap_tail_hold >= 0 THEN excluded.heatmap_tail_hold ELSE videos.heatmap_tail_hold END,
                        heatmap_peaks = CASE WHEN excluded.heatmap_peaks > 0 THEN excluded.heatmap_peaks ELSE videos.heatmap_peaks END,
                        mined_at = excluded.mined_at
                    """,
                    [
                        v["video_id"],
                        v["channel_id"],
                        v.get("niche", "general"),
                        v.get("format", "long_form"),
                        v["title"],
                        float(v.get("duration_s") or 0.0),
                        v.get("upload_date") or "",
                        int(v.get("view_count") or 0),
                        int(v.get("like_count") or 0),
                        int(v.get("comment_count") or 0),
                        float(v.get("like_rate") or 0.0),
                        float(v.get("comment_rate") or 0.0),
                        float(v.get("velocity_per_day") or 0.0),
                        float(v.get("outlier_score") or 1.0),
                        v.get("thumbnail_url") or "",
                        v.get("thumbnail_path") or "",
                        v.get("transcript_excerpt") or "",
                        v.get("spoken_hook") or "",
                        v.get("heatmap_json") or "",
                        float(v.get("heatmap_early_retention") if v.get("heatmap_early_retention") is not None else -1.0),
                        float(v.get("heatmap_sustained") if v.get("heatmap_sustained") is not None else -1.0),
                        float(v.get("heatmap_tail_hold") if v.get("heatmap_tail_hold") is not None else -1.0),
                        int(v.get("heatmap_peaks") or 0),
                        v.get("ocr_text") or "",
                        int(v.get("ocr_word_count") or 0),
                        float(v.get("ocr_area_ratio") or 0.0),
                        v.get("ext_wiki_entity") or "",
                        float(v.get("ext_wiki_log_tam") or 0.0),
                        float(v.get("ext_wiki_trend_spike") or 0.0),
                        v.get("mined_at") or _utcnow(),
                    ],
                )

    def get_videos(
        self,
        niche: str | None = None,
        fmt: str | None = None,
        channel_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if niche:
            clauses.append("niche = ?")
            params.append(niche)
        if fmt:
            clauses.append("format = ?")
            params.append(fmt)
        if channel_id:
            clauses.append("channel_id = ?")
            params.append(channel_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit else ""
        return self._fetchall_dicts(
            f"SELECT * FROM videos {where} ORDER BY outlier_score DESC, view_count DESC {lim}",
            params,
        )

    def get_channels(self) -> list[dict[str, Any]]:
        return self._fetchall_dicts("SELECT * FROM channels ORDER BY follower_count DESC")

    def update_video_outliers(self, updates: list[tuple[float, str]], channel_medians: dict[str, float]) -> None:
        with self._lock:
            for score, video_id in updates:
                self._conn.execute(
                    "UPDATE videos SET outlier_score = ? WHERE video_id = ?",
                    [float(score), video_id],
                )
            for cid, med in channel_medians.items():
                self._conn.execute(
                    "UPDATE channels SET median_views_30 = ? WHERE channel_id = ?",
                    [float(med), cid],
                )

    def update_spoken_hooks(self, updates: list[tuple[str, str]]) -> None:
        """Persist real VTT spoken opening transcripts separately from descriptions."""
        if not updates:
            return
        with self._lock:
            for spoken_text, video_id in updates:
                self._conn.execute(
                    "UPDATE videos SET spoken_hook = ? WHERE video_id = ?",
                    [spoken_text, video_id],
                )

    def update_video_heatmaps(self, rows: list[dict[str, Any]]) -> None:
        """Persist real YouTube crowd heatmap metrics and raw curve JSON."""
        if not rows:
            return
        with self._lock:
            for r in rows:
                self._conn.execute(
                    """
                    UPDATE videos
                    SET heatmap_json = ?, heatmap_early_retention = ?, heatmap_sustained = ?,
                        heatmap_tail_hold = ?, heatmap_peaks = ?
                    WHERE video_id = ?
                    """,
                    [
                        r.get("heatmap_json", ""),
                        float(r.get("early_retention", -1.0)),
                        float(r.get("sustained", -1.0)),
                        float(r.get("tail_hold", -1.0)),
                        int(r.get("peaks", 0)),
                        r["video_id"],
                    ],
                )

    def update_video_ocr(self, rows: list[dict[str, Any]]) -> None:
        """Persist RapidOCR thumbnail text, word count, and text area ratio."""
        if not rows:
            return
        with self._lock:
            for r in rows:
                self._conn.execute(
                    """
                    UPDATE videos
                    SET ocr_text = ?, ocr_word_count = ?, ocr_area_ratio = ?
                    WHERE video_id = ?
                    """,
                    [
                        r.get("ocr_text", ""),
                        int(r.get("ocr_word_count", 0)),
                        float(r.get("ocr_area_ratio", 0.0)),
                        r["video_id"],
                    ],
                )

    def update_video_external_demand(self, rows: list[dict[str, Any]]) -> None:
        """Persist strictly pre-upload historical Wikipedia TAM & trend spike."""
        if not rows:
            return
        with self._lock:
            for r in rows:
                self._conn.execute(
                    """
                    UPDATE videos
                    SET ext_wiki_entity = ?, ext_wiki_log_tam = ?, ext_wiki_trend_spike = ?
                    WHERE video_id = ?
                    """,
                    [
                        r.get("ext_wiki_entity", ""),
                        float(r.get("ext_wiki_log_tam", 0.0)),
                        float(r.get("ext_wiki_trend_spike", 0.0)),
                        r["video_id"],
                    ],
                )

    def replace_pairs(self, pairs: list[dict[str, Any]]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM counterfactual_pairs")
            for p in pairs:
                self._conn.execute(
                    """
                    INSERT INTO counterfactual_pairs
                    (pair_id, channel_id, niche, format, pos_video_id, neg_video_id,
                     pos_outlier, neg_outlier, log_margin, days_apart, max_upload_date, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        p["pair_id"],
                        p["channel_id"],
                        p["niche"],
                        p["format"],
                        p["pos_video_id"],
                        p["neg_video_id"],
                        float(p["pos_outlier"]),
                        float(p["neg_outlier"]),
                        float(p["log_margin"]),
                        int(p["days_apart"]),
                        p.get("max_upload_date") or "",
                        p.get("created_at") or _utcnow(),
                    ],
                )

    def get_pairs(self, niche: str | None = None, fmt: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if niche:
            clauses.append("niche = ?")
            params.append(niche)
        if fmt:
            clauses.append("format = ?")
            params.append(fmt)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return self._fetchall_dicts(
            f"SELECT * FROM counterfactual_pairs {where} ORDER BY max_upload_date ASC",
            params,
        )

    def insert_model_run(self, run: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO model_runs
                (run_id, trained_at, n_videos, n_pairs, train_pairs, val_pairs,
                 pairwise_accuracy, kendall_tau, brier_score, ece, regret_r2,
                 feature_importance_json, model_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    run["run_id"],
                    run.get("trained_at") or _utcnow(),
                    int(run["n_videos"]),
                    int(run["n_pairs"]),
                    int(run["train_pairs"]),
                    int(run["val_pairs"]),
                    float(run["pairwise_accuracy"]),
                    float(run["kendall_tau"]),
                    float(run["brier_score"]),
                    float(run["ece"]),
                    float(run.get("regret_r2") or 0.0),
                    json.dumps(run.get("feature_importance") or {}, ensure_ascii=False),
                    run.get("model_path") or "",
                ],
            )

    def get_latest_model_run(self) -> dict[str, Any] | None:
        rows = self._fetchall_dicts("SELECT * FROM model_runs ORDER BY trained_at DESC LIMIT 1")
        if not rows:
            return None
        row = rows[0]
        row["feature_importance"] = json.loads(row.get("feature_importance_json") or "{}")
        return row

    def upsert_studio_telemetry(self, rows: list[dict[str, Any]]) -> None:
        with self._lock:
            for r in rows:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO studio_telemetry
                    (video_id, channel_name, title, niche, format, impressions, browse_ctr,
                     suggested_ctr, avd_s, duration_s, retention_30s, like_rate, subs_per_1k,
                     rpm_usd, views_72h, imported_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        r["video_id"],
                        r.get("channel_name", ""),
                        r.get("title", ""),
                        r.get("niche", "general"),
                        r.get("format", "long_form"),
                        int(r.get("impressions") or 0),
                        float(r.get("browse_ctr") or 0.0),
                        float(r.get("suggested_ctr") or 0.0),
                        float(r.get("avd_s") or 0.0),
                        float(r.get("duration_s") or 0.0),
                        float(r.get("retention_30s") or 0.0),
                        float(r.get("like_rate") or 0.0),
                        float(r.get("subs_per_1k") or 0.0),
                        float(r.get("rpm_usd") or 0.0),
                        int(r.get("views_72h") or 0),
                        r.get("imported_at") or _utcnow(),
                    ],
                )

    def get_studio_telemetry(self) -> list[dict[str, Any]]:
        return self._fetchall_dicts("SELECT * FROM studio_telemetry ORDER BY imported_at DESC")

    def upsert_ab_results(self, rows: list[dict[str, Any]]) -> None:
        with self._lock:
            for r in rows:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO ab_test_results
                    (test_id, video_title, niche, winner_title, loser_title,
                     winner_thumb_path, loser_thumb_path, winner_watch_share,
                     loser_watch_share, imported_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        r["test_id"],
                        r.get("video_title", ""),
                        r.get("niche", "general"),
                        r["winner_title"],
                        r["loser_title"],
                        r.get("winner_thumb_path", ""),
                        r.get("loser_thumb_path", ""),
                        float(r.get("winner_watch_share") or 0.5),
                        float(r.get("loser_watch_share") or 0.5),
                        r.get("imported_at") or _utcnow(),
                    ],
                )

    def get_ab_results(self) -> list[dict[str, Any]]:
        return self._fetchall_dicts("SELECT * FROM ab_test_results ORDER BY imported_at DESC")

    def replace_false_positive_traps(self, traps: list[dict[str, Any]]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM false_positive_traps")
            for t in traps:
                self._conn.execute(
                    """
                    INSERT INTO false_positive_traps
                    (trap_id, title, niche, predicted_score, actual_outcome, failure_reason, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        t["trap_id"],
                        t["title"],
                        t.get("niche", "general"),
                        float(t["predicted_score"]),
                        float(t["actual_outcome"]),
                        t.get("failure_reason", ""),
                        t.get("created_at") or _utcnow(),
                    ],
                )

    def get_false_positive_traps(self, niche: str | None = None) -> list[dict[str, Any]]:
        if niche:
            return self._fetchall_dicts(
                "SELECT * FROM false_positive_traps WHERE niche = ? ORDER BY created_at DESC",
                [niche],
            )
        return self._fetchall_dicts("SELECT * FROM false_positive_traps ORDER BY created_at DESC")

    def upsert_portfolio_channel(self, ch: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO portfolio_channels
                (channel_key, name, role, niche, language, format, adsense_cluster,
                 videos_published, avg_ctr, avg_retention_30s, avg_viewed_rate,
                 avg_rpm_usd, sponsor_erpm_usd, prod_cost_usd, alpha_wins, beta_losses,
                 status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ch["channel_key"],
                    ch["name"],
                    ch.get("role", "asset"),
                    ch.get("niche", "tech_ai"),
                    ch.get("language", "en"),
                    ch.get("format", "long_form"),
                    ch.get("adsense_cluster", "cluster_a"),
                    int(ch.get("videos_published") or 0),
                    float(ch.get("avg_ctr") or 0.0),
                    float(ch.get("avg_retention_30s") or 0.0),
                    float(ch.get("avg_viewed_rate") or 0.0),
                    float(ch.get("avg_rpm_usd") or 0.0),
                    float(ch.get("sponsor_erpm_usd") or 0.0),
                    float(ch.get("prod_cost_usd") or 0.0),
                    float(ch.get("alpha_wins") or 1.0),
                    float(ch.get("beta_losses") or 1.0),
                    ch.get("status", "probe"),
                    ch.get("created_at") or _utcnow(),
                ],
            )

    def get_portfolio_channels(self) -> list[dict[str, Any]]:
        return self._fetchall_dicts("SELECT * FROM portfolio_channels ORDER BY avg_rpm_usd DESC")

    def insert_experiment(self, exp: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO experiments
                (exp_id, channel_key, concept_title, format, sim_win_rate,
                 sim_retention_30s, sim_regret_risk, actual_ctr, actual_retention_30s,
                 decision, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    exp["exp_id"],
                    exp["channel_key"],
                    exp["concept_title"],
                    exp.get("format", "long_form"),
                    float(exp.get("sim_win_rate") or 0.0),
                    float(exp.get("sim_retention_30s") or 0.0),
                    float(exp.get("sim_regret_risk") or 0.0),
                    exp.get("actual_ctr"),
                    exp.get("actual_retention_30s"),
                    exp.get("decision", "pending"),
                    exp.get("created_at") or _utcnow(),
                ],
            )

    def get_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._fetchall_dicts(
            f"SELECT * FROM experiments ORDER BY created_at DESC LIMIT {int(limit)}"
        )

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            counts = {}
            for tbl in (
                "channels",
                "videos",
                "counterfactual_pairs",
                "model_runs",
                "studio_telemetry",
                "ab_test_results",
                "false_positive_traps",
                "portfolio_channels",
            ):
                counts[tbl] = self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            niches = self._conn.execute(
                "SELECT niche, COUNT(*) as cnt FROM videos GROUP BY niche ORDER BY cnt DESC"
            ).fetchall()
            counts["niches"] = {row[0]: row[1] for row in niches}
            return counts
