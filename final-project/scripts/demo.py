"""Run the matcher on one face photo and save an overlay figure.

usage: python scripts/demo.py path/to/face.jpg [--correct] [--method median|kmeans]
       python scripts/demo.py path/to/face.jpg --cnn results/cnn_mobilenetv3.pt

With --cnn, the skin color comes from the trained MobileNetV3-Small (from
notebooks/train_and_evaluate.ipynb) applied to the 128x128 face crop, instead of
the median of the cheek/forehead pixels. Runs on CPU.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shade_matcher.colors import MST_HEX, hex_to_rgb01, nearest_mst  # noqa: E402
from shade_matcher.match import analyze, recommend  # noqa: E402
from shade_matcher.shades import load_catalog  # noqa: E402
from shade_matcher.skin import FaceSkinExtractor, load_rgb01  # noqa: E402


def swatch(rgb01, h=60, w=60):
    return np.ones((h, w, 3)) * np.asarray(rgb01)


def cnn_skin_lab(rgb01, ext, ckpt_path):
    """Predict skin Lab with the trained CNN, using the same crop as in training."""
    import torch
    from shade_matcher.cnn import build_model, face_crop, predict
    pts = ext.landmarks((rgb01 * 255).round().astype(np.uint8))
    if pts is None:
        return None
    s = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(s["state_dict"])
    # crops were stored as uint8 during training, so round the same way here
    crop = (face_crop(rgb01, pts) * 255).round().astype(np.uint8).astype(np.float32) / 255.0
    y_mean, y_std = np.asarray(s["y_mean"]), np.asarray(s["y_std"])
    return predict(model, [crop], y_mean, y_std, "cpu")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--correct", action="store_true", help="gray-world color correction")
    ap.add_argument("--method", default="median", choices=["median", "kmeans"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--cnn", default=None, metavar="PATH",
                    help="use the trained CNN checkpoint (cnn_mobilenetv3.pt) to predict skin color")
    a = ap.parse_args()

    catalog = load_catalog(ROOT / "data")
    rgb = load_rgb01(a.image)
    with FaceSkinExtractor(ROOT / "models/face_landmarker.task") as ext:
        r = analyze(rgb, ext, catalog, color_correct=a.correct, method=a.method)
        if r is not None and a.cnn:
            lab = cnn_skin_lab(rgb, ext, a.cnn)
            if lab is None:
                r = None
            else:
                r["skin_lab"], r["mst"] = lab, nearest_mst(lab)[0]
                r["top"] = recommend(lab, catalog, k=5)
    if r is None:
        sys.exit("no face found")

    print("skin color from:", "CNN (" + a.cnn + ")" if a.cnn else f"pixels ({a.method})")
    L, A, B = r["skin_lab"]
    print(f"skin Lab = ({L:.1f}, {A:.1f}, {B:.1f})   nearest MST = {r['mst']}")
    print(r["top"][["brand", "product", "shade", "hex", "dE"]].to_string(index=False))

    # overlay: skin mask tinted green, then skin swatch, MST swatch, top shades
    vis = rgb.copy()
    vis[r["mask"]] = 0.6 * vis[r["mask"]] + 0.4 * np.array([0, 1, 0])
    from skimage.color import lab2rgb
    skin_rgb = lab2rgb(r["skin_lab"].reshape(1, 1, 3)).reshape(3)
    sw = [swatch(skin_rgb), swatch(hex_to_rgb01(MST_HEX[r["mst"] - 1]))]
    sw += [swatch(hex_to_rgb01(h)) for h in r["top"]["hex"]]
    strip = np.concatenate(sw, axis=1)
    scale = vis.shape[1] / strip.shape[1]
    strip = cv2.resize(strip, (vis.shape[1], max(1, int(strip.shape[0] * scale))),
                       interpolation=cv2.INTER_NEAREST)
    out = np.concatenate([vis, strip], axis=0)
    out_path = a.out or str(Path(a.image).with_suffix("")) + "_match.png"
    cv2.imwrite(out_path, cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("saved", out_path)


if __name__ == "__main__":
    main()
