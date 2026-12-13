"""Simulated lighting and camera shifts, applied in linear RGB.

Each shift combines:
  - illuminant color: per-channel gains drawn around a warm-cool axis plus a small green-magenta tint
  - exposure: overall brightness scale
  - tone curve: gamma change (camera processing)
  - uneven light: a soft linear gradient across the image
These mimic what changes between a well-lit and a poorly lit selfie. The skin itself does not change,
so the original photo's skin color is the training target.
"""
import numpy as np


def srgb_to_linear(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def sample_params(rng):
    warm = rng.uniform(-0.35, 0.35)        # >0 warm (tungsten), <0 cool (shade/daylight)
    tint = rng.uniform(-0.10, 0.10)        # >0 green, <0 magenta
    gains = np.array([1 + warm, 1 + tint, 1 - warm])
    gains = gains / gains.mean()
    return {
        "gains": gains,
        "exposure": float(np.exp(rng.uniform(np.log(0.45), np.log(1.6)))),
        "gamma": float(rng.uniform(0.8, 1.25)),
        "grad_strength": float(rng.uniform(0.0, 0.5)),
        "grad_angle": float(rng.uniform(0, 2 * np.pi)),
    }


def apply_shift(rgb01, p):
    """rgb01: HxWx3 sRGB in [0,1]. Returns shifted sRGB image in [0,1]."""
    h, w = rgb01.shape[:2]
    lin = srgb_to_linear(rgb01) * p["gains"] * p["exposure"]
    yy, xx = np.mgrid[0:h, 0:w]
    t = (np.cos(p["grad_angle"]) * (xx / max(w - 1, 1) - 0.5)
         + np.sin(p["grad_angle"]) * (yy / max(h - 1, 1) - 0.5))
    lin = lin * (1 + p["grad_strength"] * t)[..., None]
    out = linear_to_srgb(lin)
    return np.clip(out, 0, 1) ** p["gamma"]


def random_shift(rgb01, rng):
    p = sample_params(rng)
    return apply_shift(rgb01, p), p
