"""Pure Pillow+NumPy+SciPy thumbnail computer vision: Spectral Residual Saliency & 200ms Blink-Test."""

from __future__ import annotations

import base64
import io
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, laplace, sobel

THUMB_FEATURE_NAMES = [
    "thumb_rms_contrast",
    "thumb_saturation_mean",
    "thumb_saturation_pop",
    "thumb_center_surround_delta",
    "thumb_edge_entropy",
    "thumb_rule_of_thirds_focus",
    "thumb_blink_convergence",
    "thumb_blink_pass",
    "thumb_skin_warm_ratio",
    "thumb_text_band_density",
    "thumb_color_temp",
    "thumb_dark_mode_pop",
    "thumb_hue_spread",
    "thumb_sharpness",
]


def _load_image(
    image_path: str | Path | None = None,
    image_bytes: bytes | None = None,
) -> Image.Image | None:
    try:
        if image_bytes:
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if image_path:
            p = Path(image_path)
            if p.exists() and p.is_file():
                return Image.open(p).convert("RGB")
    except Exception:
        return None
    return None


def compute_spectral_saliency(gray: np.ndarray) -> np.ndarray:
    """Hou & Zhang (2007) Spectral Residual Saliency Map using 2D FFT."""
    # Downsample to 64x36 for fast, scale-invariant spectral residual
    img = Image.fromarray((np.clip(gray, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (64, 36), Image.Resampling.BILINEAR
    )
    arr = np.asarray(img, dtype=np.float64) / 255.0
    fft = np.fft.fft2(arr)
    amp = np.abs(fft) + 1e-8
    phase = np.angle(fft)
    log_amp = np.log(amp)
    avg_log_amp = gaussian_filter(log_amp, sigma=1.2)
    residual = log_amp - avg_log_amp
    sal_complex = np.fft.ifft2(np.exp(residual + 1j * phase))
    saliency = np.abs(sal_complex) ** 2
    saliency = gaussian_filter(saliency, sigma=2.2)
    s_min, s_max = float(saliency.min()), float(saliency.max())
    if s_max - s_min > 1e-9:
        saliency = (saliency - s_min) / (s_max - s_min)
    else:
        saliency = np.zeros_like(saliency)
    return saliency


def _compute_blink_metrics(rgb_arr: np.ndarray) -> tuple[float, float, np.ndarray]:
    """200ms Mobile Blink-Saliency Gate: 168x94 downscale + peripheral blur -> focal convergence."""
    pil_small = Image.fromarray(rgb_arr).resize((168, 94), Image.Resampling.BILINEAR)
    arr_small = np.asarray(pil_small, dtype=np.float64) / 255.0
    gray_small = 0.299 * arr_small[:, :, 0] + 0.587 * arr_small[:, :, 1] + 0.114 * arr_small[:, :, 2]
    blurred = gaussian_filter(gray_small, sigma=2.5)
    saliency = compute_spectral_saliency(blurred)

    # Measure concentration of top 20% salient pixels into the single largest focal cluster
    thresh = float(np.quantile(saliency, 0.80))
    hot = saliency >= max(thresh, 0.35)
    total_energy = float(saliency[hot].sum()) + 1e-8
    labeled, n_comp = label(hot)
    if n_comp == 0:
        return 0.35, 0.0, saliency

    best_cluster_energy = 0.0
    for cid in range(1, n_comp + 1):
        e = float(saliency[labeled == cid].sum())
        if e > best_cluster_energy:
            best_cluster_energy = e

    # Combine cluster dominance with peak-to-mean sharpness
    cluster_ratio = best_cluster_energy / total_energy
    peak_sharpness = min(1.0, float(saliency.max() / (saliency.mean() + 0.15)) / 3.5)
    convergence = float(np.clip(0.65 * cluster_ratio + 0.35 * peak_sharpness, 0.0, 1.0))
    blink_pass = 1.0 if convergence >= 0.62 else 0.0
    return convergence, blink_pass, saliency


def _visual_fingerprint(rgb_arr: np.ndarray, saliency: np.ndarray) -> np.ndarray:
    """32-dim L2-normalized spatial RGB + saliency fingerprint for novelty & crowding similarity."""
    pil_4x4 = Image.fromarray(rgb_arr).resize((4, 4), Image.Resampling.BILINEAR)
    rgb_4x4 = (np.asarray(pil_4x4, dtype=np.float64) / 255.0).reshape(-1)  # 48 values -> take R,G,B means (16*2=32) or downsample
    # Use 4x4 luminance + R-G + B-Y opponent + saliency = 4*4*2 = 32? Better: 4x2x3 RGB (24) + 4x2 saliency (8) = 32
    pil_4x2 = Image.fromarray(rgb_arr).resize((4, 2), Image.Resampling.BILINEAR)
    rgb_24 = (np.asarray(pil_4x2, dtype=np.float64) / 255.0).reshape(-1)  # 24 dims
    sal_img = Image.fromarray((np.clip(saliency, 0, 1) * 255).astype(np.uint8)).resize(
        (4, 2), Image.Resampling.BILINEAR
    )
    sal_8 = (np.asarray(sal_img, dtype=np.float64) / 255.0).reshape(-1)  # 8 dims
    fp = np.concatenate([rgb_24, sal_8])
    norm = float(np.linalg.norm(fp))
    if norm > 1e-8:
        fp = fp / norm
    return fp.astype(np.float32)


_THUMB_MEM_CACHE: dict[str, dict[str, Any]] = {}
_THUMB_CACHE_LOCK = threading.Lock()


def extract_thumbnail_features(
    image_path: str | Path | None = None,
    image_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Extract CV saliency, 200ms blink-test, contrast, clutter, and 32-dim fingerprint."""
    cache_key: str | None = None
    if image_bytes is None and image_path:
        p_str = str(image_path)
        with _THUMB_CACHE_LOCK:
            cached = _THUMB_MEM_CACHE.get(p_str)
            if cached is not None:
                return cached
        cache_key = p_str

    img = _load_image(image_path=image_path, image_bytes=image_bytes)
    if img is None:
        return {
            "has_image": False,
            "features": {name: 0.0 for name in THUMB_FEATURE_NAMES},
            "fingerprint": np.zeros(32, dtype=np.float32),
            "saliency_map": None,
        }

    work = img.resize((320, 180), Image.Resampling.BILINEAR)
    rgb = np.asarray(work, dtype=np.uint8)
    rgb_f = rgb.astype(np.float64) / 255.0
    gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    # 1. RMS Contrast
    rms_contrast = float(np.clip(gray.std() * 2.5, 0.0, 1.0))

    # 2. HSV Saturation Mean & Pop (90th percentile - median)
    hsv = np.asarray(work.convert("HSV"), dtype=np.float64) / 255.0
    sat = hsv[:, :, 1]
    sat_mean = float(sat.mean())
    sat_pop = float(np.clip(np.quantile(sat, 0.90) - np.median(sat), 0.0, 1.0))

    # 3. Center-Surround Contrast Delta
    h, w = gray.shape
    center = gray[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    border_mask = np.ones_like(gray, dtype=bool)
    border_mask[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5] = False
    center_surround = float(np.clip(abs(center.mean() - gray[border_mask].mean()) * 3.0, 0.0, 1.0))

    # 4. Visual Clutter Entropy (Sobel edge magnitude Shannon entropy)
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    hist, _ = np.histogram(np.clip(mag, 0, 2.0), bins=16, range=(0.0, 2.0), density=False)
    probs = hist / max(float(hist.sum()), 1.0)
    probs = probs[probs > 0]
    edge_entropy = float(np.clip(-(probs * np.log2(probs)).sum() / 4.0, 0.0, 1.0))

    # 5. 200ms Mobile Blink-Saliency & Rule-of-Thirds Focus
    blink_conv, blink_pass, sal_map = _compute_blink_metrics(rgb)
    sh, sw = sal_map.shape
    thirds_mask = np.zeros_like(sal_map, dtype=bool)
    for ry in (sh // 3, (2 * sh) // 3):
        for rx in (sw // 3, (2 * sw) // 3):
            y0, y1 = max(0, ry - 5), min(sh, ry + 6)
            x0, x1 = max(0, rx - 8), min(sw, rx + 9)
            thirds_mask[y0:y1, x0:x1] = True
    thirds_focus = float(np.clip(sal_map[thirds_mask].mean() / (sal_map.mean() + 1e-6) / 2.2, 0.0, 1.0))

    # 6. Skin / Warm Face-Region Proxy & Color Temperature
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    skin_mask = (r > 0.35) & (g > 0.2) & (b > 0.12) & (r > g) & (g > b) & ((r - g) > 0.05)
    skin_warm_ratio = float(np.clip(skin_mask.mean() * 3.0, 0.0, 1.0))
    color_temp = float(np.clip((r.mean() - b.mean() + 0.5), 0.0, 1.0))

    # 7. High-Frequency Text-Band Density (top/bottom/left high-gradient zones)
    text_zone = mag[int(h * 0.1) : int(h * 0.9), : int(w * 0.55)]
    text_band_density = float(np.clip((text_zone > 0.35).mean() * 2.5, 0.0, 1.0))

    # 8. Dark-Mode Pop (contrast against YouTube #0f0f0f ~ 0.06 luminance), Hue Spread, Sharpness
    dark_mode_pop = float(np.clip(abs(float(gray.mean()) - 0.06) * 1.35 + 0.35 * rms_contrast, 0.0, 1.0))
    sat_mask = sat > 0.28
    if np.any(sat_mask):
        hue_rad = hsv[:, :, 0][sat_mask] * (2.0 * np.pi)
        mean_r = float(np.hypot(np.mean(np.cos(hue_rad)), np.mean(np.sin(hue_rad))))
        hue_spread = float(np.clip(1.0 - mean_r, 0.0, 1.0))
    else:
        hue_spread = 0.0
    lap = laplace(gray)
    sharpness = float(np.clip(np.var(lap) * 35.0, 0.0, 1.0))

    fp = _visual_fingerprint(rgb, sal_map)

    res = {
        "has_image": True,
        "features": {
            "thumb_rms_contrast": round(rms_contrast, 4),
            "thumb_saturation_mean": round(sat_mean, 4),
            "thumb_saturation_pop": round(sat_pop, 4),
            "thumb_center_surround_delta": round(center_surround, 4),
            "thumb_edge_entropy": round(edge_entropy, 4),
            "thumb_rule_of_thirds_focus": round(thirds_focus, 4),
            "thumb_blink_convergence": round(blink_conv, 4),
            "thumb_blink_pass": blink_pass,
            "thumb_skin_warm_ratio": round(skin_warm_ratio, 4),
            "thumb_text_band_density": round(text_band_density, 4),
            "thumb_color_temp": round(color_temp, 4),
            "thumb_dark_mode_pop": round(dark_mode_pop, 4),
            "thumb_hue_spread": round(hue_spread, 4),
            "thumb_sharpness": round(sharpness, 4),
        },
        "fingerprint": fp,
        "saliency_map": sal_map,
    }
    if cache_key:
        with _THUMB_CACHE_LOCK:
            if len(_THUMB_MEM_CACHE) < 1500:
                _THUMB_MEM_CACHE[cache_key] = res
    return res


def render_saliency_overlay_b64(
    image_path: str | Path | None = None,
    image_bytes: bytes | None = None,
) -> str:
    """Render a crisp 200ms Eye-Tracking Thermal Saliency Overlay PNG as base64 data URI."""
    img = _load_image(image_path=image_path, image_bytes=image_bytes)
    if img is None:
        return ""
    res = extract_thumbnail_features(image_path=image_path, image_bytes=image_bytes)
    sal = res.get("saliency_map")
    if sal is None:
        return ""

    base = img.resize((480, 270), Image.Resampling.BILINEAR).convert("RGBA")
    sal_img = Image.fromarray((np.clip(sal, 0, 1) * 255).astype(np.uint8)).resize(
        (480, 270), Image.Resampling.BICUBIC
    )
    s = np.asarray(sal_img, dtype=np.float64) / 255.0

    # Thermal colormap (transparent cool -> amber -> hot red-white)
    overlay = np.zeros((270, 480, 4), dtype=np.uint8)
    overlay[:, :, 0] = np.clip(s * 2.2, 0, 1) * 255  # R
    overlay[:, :, 1] = np.clip((s - 0.35) * 1.8, 0, 1) * 210  # G
    overlay[:, :, 2] = np.clip((0.4 - s) * 1.6, 0, 1) * 180  # B
    overlay[:, :, 3] = np.clip((s ** 1.15) * 195, 0, 200).astype(np.uint8)

    heat = Image.fromarray(overlay, mode="RGBA")
    blended = Image.alpha_composite(base, heat).convert("RGB")
    buf = io.BytesIO()
    blended.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
