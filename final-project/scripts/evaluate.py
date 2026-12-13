"""Evaluate skin-tone estimation and shade-recommendation stability.

Input: a CSV with columns  image, subject, mst
  image   - path to a face photo (relative to the CSV's folder or absolute)
  subject - person id (several photos per person -> consistency metrics)
  mst     - ground-truth Monk Skin Tone level 1..10 (leave empty if unknown)

usage: python scripts/evaluate.py labels.csv [--correct] [--method median|kmeans]
                                  [--regions forehead,left_cheek,right_cheek]
Writes <out>_per_image.csv and prints summary metrics. Run once per setting
(the ablation) and compare the printed tables.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shade_matcher.colors import delta_e  # noqa: E402
from shade_matcher.match import analyze  # noqa: E402
from shade_matcher.shades import load_catalog  # noqa: E402
from shade_matcher.skin import FaceSkinExtractor, load_rgb01  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--correct", action="store_true")
    ap.add_argument("--method", default="median", choices=["median", "kmeans"])
    ap.add_argument("--regions", default="forehead,left_cheek,right_cheek")
    ap.add_argument("--out", default="results/run")
    a = ap.parse_args()

    labels = pd.read_csv(a.labels)
    base = Path(a.labels).resolve().parent
    catalog = load_catalog(ROOT / "data", verbose=True)
    regions = tuple(a.regions.split(","))

    rows = []
    with FaceSkinExtractor(ROOT / "models/face_landmarker.task") as ext:
        for i, r in labels.iterrows():
            p = Path(str(r["image"]))
            p = p if p.is_absolute() else base / p
            try:
                res = analyze(load_rgb01(p), ext, catalog, color_correct=a.correct,
                              method=a.method, regions=regions, k=5)
            except (FileNotFoundError, ValueError) as e:
                print("skip", p, e, file=sys.stderr)
                res = None
            row = {"image": str(r["image"]), "subject": r["subject"],
                   "mst_true": r.get("mst", np.nan), "face_found": res is not None}
            if res is not None:
                top = res["top"]
                row.update(L=res["skin_lab"][0], a=res["skin_lab"][1], b=res["skin_lab"][2],
                           mst_pred=res["mst"],
                           top1=f'{top.brand[0]} | {top["product"][0]} | {top.shade[0]}',
                           top5=";".join(top.hex), top1_dE=top.dE[0])
            rows.append(row)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(labels)}", file=sys.stderr)

    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{a.out}_per_image.csv", index=False)
    ok = df[df.face_found]
    print(f"\nsetting: correct={a.correct} method={a.method} regions={a.regions}")
    print(f"images: {len(df)}, face found: {len(ok)} ({len(ok) / max(len(df), 1):.1%})")

    lab = ok.dropna(subset=["mst_true"])
    if len(lab):
        err = (lab.mst_pred - lab.mst_true.astype(int)).abs()
        print(f"MST exact accuracy: {(err == 0).mean():.3f}   within-1: {(err <= 1).mean():.3f}"
              f"   MAE (levels): {err.mean():.2f}   n={len(lab)}")
        per_subj = lab.assign(err=err).groupby("subject").err.mean()
        print("per-subject MST MAE:\n" + per_subj.round(2).to_string())

    # consistency: same person, different photos -> how much does the estimate move?
    spreads, same_top1, overlap = [], [], []
    for _, g in ok.groupby("subject"):
        if len(g) < 2:
            continue
        L = g[["L", "a", "b"]].to_numpy()
        pairs = list(itertools.combinations(range(len(g)), 2))
        spreads.append(np.mean([delta_e(L[i], L[j])[0] for i, j in pairs]))
        t1 = g.top1.tolist()
        same_top1.append(np.mean([t1[i] == t1[j] for i, j in pairs]))
        t5 = [set(s.split(";")) for s in g.top5]
        overlap.append(np.mean([len(t5[i] & t5[j]) / 5 for i, j in pairs]))
    if spreads:
        print(f"within-subject skin color spread (mean pairwise CIEDE2000): {np.mean(spreads):.2f}"
              f"   same top-1 shade: {np.mean(same_top1):.3f}"
              f"   top-5 overlap: {np.mean(overlap):.3f}   subjects={len(spreads)}")
    print(f"\nper-image results: {a.out}_per_image.csv")


if __name__ == "__main__":
    main()
