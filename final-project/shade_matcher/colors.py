"""Color helpers. All Lab values are CIE L*a*b* (D65) computed from sRGB."""
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000

# Monk Skin Tone (MST) scale swatches, MST 1..10.
# Source: Google Skin Tone Research (skintone.google), CC BY 4.0,
# as listed on https://en.wikipedia.org/wiki/Monk_Skin_Tone_Scale
MST_HEX = ["#f6ede4", "#f3e7db", "#f7ead0", "#eadaba", "#d7bd96",
           "#a07e56", "#825c43", "#604134", "#3a312a", "#292420"]


def hex_to_rgb01(hex_str):
    h = hex_str.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"bad hex color: {hex_str!r}")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0


def rgb01_to_lab(rgb):
    """rgb: (..., 3) floats in [0, 1] -> (..., 3) Lab."""
    rgb = np.asarray(rgb, dtype=float)
    return rgb2lab(rgb.reshape(-1, 1, 3)).reshape(rgb.shape)


def hex_to_lab(hex_str):
    return rgb01_to_lab(hex_to_rgb01(hex_str))


def delta_e(lab_a, lab_b):
    """CIEDE2000 between one Lab color (3,) or many (N,3) and many (N,3)/(3,)."""
    a = np.atleast_2d(np.asarray(lab_a, dtype=float))
    b = np.atleast_2d(np.asarray(lab_b, dtype=float))
    a, b = np.broadcast_arrays(a, b)
    return deltaE_ciede2000(a, b)


MST_LAB = np.array([hex_to_lab(h) for h in MST_HEX])


def nearest_mst(lab):
    """Return (mst_level 1..10, distances to all 10 swatches)."""
    d = delta_e(lab, MST_LAB)
    return int(np.argmin(d)) + 1, d
