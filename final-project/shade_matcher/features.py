"""Tabular features for the lighting-robust skin color model.

All features come from one (possibly shifted) photo plus the face regions.
"""
import numpy as np
from .augment import srgb_to_linear
from .colors import rgb01_to_lab

FEATURE_NAMES = (
    [f"skin_{c}_{s}" for s in ("p10", "p50", "p90") for c in "Lab"]
    + [f"skin_lin_{c}" for c in "rgb"]
    + [f"sclera_{c}" for c in "Lab"] + ["sclera_ok"]
    + [f"bg_{c}" for c in "Lab"] + [f"bg_lin_{c}" for c in "rgb"]
    + [f"img_lin_{c}" for c in "rgb"] + [f"img_p99_{c}" for c in "rgb"]
    + [f"gw_skin_{c}" for c in "Lab"]
)


def trimmed_lab(pixels_rgb01, trim=(10, 90)):
    """Lab of pixels with L* inside the given percentiles (drops shadows and highlights)."""
    lab = rgb01_to_lab(pixels_rgb01)
    lo, hi = np.percentile(lab[:, 0], trim)
    return lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]


def skin_target(rgb01, masks):
    """The skin color we want to predict: median trimmed Lab of skin pixels."""
    return np.median(trimmed_lab(rgb01[masks["skin"]]), axis=0)


def extract(rgb01, masks, min_skin=50):
    skin_px = rgb01[masks["skin"]]
    if len(skin_px) < min_skin:
        return None
    lab = trimmed_lab(skin_px)
    f = list(np.percentile(lab, [10, 50, 90], axis=0).ravel())
    f += list(srgb_to_linear(skin_px).mean(axis=0))

    sc = rgb01[masks["sclera"]]
    if len(sc) >= 10:
        sl = rgb01_to_lab(sc)
        bright = sl[sl[:, 0] >= np.median(sl[:, 0])]   # keep brighter half: white of eye, not lashes
        f += list(np.median(bright, axis=0)) + [1.0]
    else:
        f += [np.nan, np.nan, np.nan, 0.0]

    bg = rgb01[masks["background"]]
    if len(bg) < 10:
        bg = rgb01.reshape(-1, 3)
    f += list(np.median(rgb01_to_lab(bg[:: max(1, len(bg) // 20000)]), axis=0))
    f += list(srgb_to_linear(bg).mean(axis=0))

    flat = rgb01.reshape(-1, 3)
    lin = srgb_to_linear(flat)
    f += list(lin.mean(axis=0)) + list(np.percentile(flat, 99, axis=0))

    gain = lin.mean() / np.maximum(lin.mean(axis=0), 1e-6)          # gray-world in linear RGB
    from .augment import linear_to_srgb
    gw = linear_to_srgb(srgb_to_linear(skin_px) * gain)
    f += list(np.median(trimmed_lab(gw), axis=0))
    return np.array(f, dtype=float)


def gray_world_skin(rgb01, masks):
    """Baseline B1: gray-world corrected skin color (same as the gw_skin_* features)."""
    feats = extract(rgb01, masks)
    return None if feats is None else feats[-3:]
