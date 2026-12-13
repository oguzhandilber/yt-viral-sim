"""Tests for Spectral Residual Saliency & 200ms Mobile Blink-Test."""

from pathlib import Path

from PIL import Image, ImageDraw

from yt_viral_sim.features.thumbnail_cv import extract_thumbnail_features, render_saliency_overlay_b64


def test_blink_saliency_and_heatmap_overlay(tmp_path: Path) -> None:
    # High-focal thumbnail: dark background with single crisp bright subject
    focal_p = tmp_path / "focal.jpg"
    img = Image.new("RGB", (320, 180), (12, 16, 26))
    draw = ImageDraw.Draw(img)
    draw.ellipse([190, 35, 285, 130], fill=(255, 65, 70))
    img.save(focal_p)

    res = extract_thumbnail_features(image_path=focal_p)
    assert res["has_image"] is True
    assert res["fingerprint"].shape == (32,)
    assert res["features"]["thumb_blink_convergence"] >= 0.55
    assert res["features"]["thumb_rms_contrast"] > 0.1

    b64 = render_saliency_overlay_b64(image_path=focal_p)
    assert b64.startswith("data:image/jpeg;base64,")


def test_missing_image_graceful_fallback() -> None:
    res = extract_thumbnail_features(image_path="/nonexistent/thumb.jpg")
    assert res["has_image"] is False
    assert float(res["fingerprint"].sum()) == 0.0
