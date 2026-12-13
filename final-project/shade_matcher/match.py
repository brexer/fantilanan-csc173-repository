"""Recommend the nearest foundation shades to a skin color."""
import numpy as np
from .colors import delta_e, nearest_mst


def recommend(skin_lab, catalog, k=5, per_product=1):
    """Top-k shades by CIEDE2000. per_product limits shades from one product line."""
    d = delta_e(skin_lab, catalog[["L", "a", "b"]].to_numpy())
    out = catalog.assign(dE=d).sort_values("dE")
    if per_product:
        out = out.groupby(["brand", "product"], sort=False).head(per_product)
    return out.head(k).reset_index(drop=True)


def analyze(rgb01, extractor, catalog, *, color_correct=False, method="median",
            regions=("forehead", "left_cheek", "right_cheek"), k=5):
    from .skin import gray_world, skin_color_lab
    img = gray_world(rgb01) if color_correct else rgb01
    mask = extractor.skin_mask((rgb01 * 255).round().astype(np.uint8), regions)
    if mask is None:
        return None
    lab = skin_color_lab(img, mask, method=method)
    mst, _ = nearest_mst(lab)
    return {"skin_lab": lab, "mst": mst, "mask": mask,
            "top": recommend(lab, catalog, k=k)}
