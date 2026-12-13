"""YouTube Policy & Blast-Radius Defense: AdSense cluster isolation, Radar/Asset separation, originality audit."""

from __future__ import annotations

from collections import Counter
from typing import Any


def audit_portfolio_policy(channels: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit portfolio for Blast-Radius concentration, Shorts/Long-form contamination, and policy risk."""
    warnings: list[dict[str, str]] = []
    cluster_counts = Counter(ch.get("adsense_cluster", "default") for ch in channels)

    for cluster, cnt in cluster_counts.items():
        if cnt > 4:
            warnings.append(
                {
                    "severity": "HIGH",
                    "code": "BLAST_RADIUS_CONCENTRATION",
                    "message": f"'{cluster}' AdSense/Workspace kümesinde {cnt} kanal var (önerilen maks: 3-4). Bir ihlal tüm kümeyi riske atar.",
                }
            )

    for ch in channels:
        if ch.get("role") == "asset" and ch.get("format") == "shorts":
            warnings.append(
                {
                    "severity": "MEDIUM",
                    "code": "RADAR_ASSET_CONTAMINATION",
                    "message": f"'{ch['name']}' bir Varlık (Asset) kanalı ama Shorts formatında çalışıyor. Shorts sensörlerini izole Radar kanalına taşı.",
                }
            )

    if not warnings:
        warnings.append(
            {
                "severity": "OK",
                "code": "ISOLATION_HEALTHY",
                "message": "Blast-Radius izolasyonu ve Radar/Varlık kanal ayrımı sağlıklı görünüyor.",
            }
        )

    checklist = [
        "Her videoda en az 3-5 saniyede bir bağlamsal görsel/veri grafiği değişimi (Inauthentic/Repetitive filtresi koruması).",
        "Otomatik TTS kullanıldığında benzersiz analitik yorum ve insan onaylı kurgu dokunuşu (Originality Injection).",
        "Sentetik yüz/ses/gerçekçi sahne içeren videolarda YouTube Studio 'Altered or synthetic content' etiketi aktif.",
        "AdSense / Brand Account başına maksimum 3-4 kanal; aynı saatte toplu API yükleme ayak izi bırakma.",
    ]

    high_risks = sum(1 for w in warnings if w["severity"] == "HIGH")
    return {
        "cluster_distribution": dict(cluster_counts),
        "risk_level": "HIGH" if high_risks > 0 else ("MEDIUM" if any(w["severity"] == "MEDIUM" for w in warnings) else "LOW"),
        "warnings": warnings,
        "compliance_checklist": checklist,
    }
