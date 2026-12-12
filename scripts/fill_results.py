"""Fill the results into README.md and docs/progress.md from a finished run.

usage: python scripts/fill_results.py RESULTS_DIR [--out OUT_DIR]

Reads RESULTS_DIR/{validation.csv, mste_summary.csv, run_info.json, feature_importance.csv}
and replaces every block between <!--R:name--> and <!--/R:name--> markers. Writes the filled
README.md and progress.md to OUT_DIR (default: the repo itself). Only numbers from the run are used;
the sentences are neutral (they say which method scored better, never more).
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"B0_raw": "B0 raw skin color", "B1_grayworld": "B1 gray-world", "ridge": "Ridge (color features)",
         "gbr": "Gradient-boosted trees", "B2_constant": "B2 constant level",
         "cnn_mobilenetv3": "**MobileNetV3-Small (ours)**"}
ORDER = ["B0_raw", "B1_grayworld", "ridge", "gbr", "B2_constant", "cnn_mobilenetv3"]


def put(text, name, new):
    pat = re.compile(rf"(<!--R:{name}-->)(.*?)(<!--/R:{name}-->)", re.S)
    if not pat.search(text):
        raise KeyError(f"marker {name} not found")
    return pat.sub(lambda m: m.group(1) + new + m.group(3), text)


def f2(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default=str(ROOT))
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    val = pd.read_csv(R / "validation.csv", index_col=0)
    ms = pd.read_csv(R / "mste_summary.csv").set_index("method")
    info = json.loads((R / "run_info.json").read_text())
    imp = pd.read_csv(R / "feature_importance.csv", index_col=0).iloc[:, 0]

    # ---- tables ----
    vrows = ["| Model | All validation images | Shifted images only |", "|-------|-------|-------|"]
    for m in ORDER:
        if m in val.index:
            vrows.append(f"| {NAMES[m]} | {f2(val.loc[m, 'val_mean_dE_all'])} | {f2(val.loc[m, 'val_mean_dE_shifted'])} |")
    val_md = "\n" + "\n".join(vrows) + "\n"

    mrows = ["| Model | MST exact | MST within 1 | MST MAE | Well vs poorly lit shift (dE) ↓ | Top-5 overlap ↑ |",
             "|-------|-------|-------|-------|-------|-------|"]
    for m in ORDER:
        if m in ms.index:
            r = ms.loc[m]
            mrows.append(f"| {NAMES[m]} | {f2(r['exact'])} | {f2(r['within1'])} {r.get('within1_ci', '')} | {f2(r['mae'])} | "
                         f"{f2(r.get('light_shift_dE'))} | {f2(r.get('top5_overlap'))} |")
    mrows.append("| Human crowd vs expert (reference) | 0.28 | 0.87 | – | – | – |")
    mste_md = "\n" + "\n".join(mrows) + "\n"

    # ---- sentences ----
    cnn = ms.loc["cnn_mobilenetv3"]
    learned = [m for m in ("B0_raw", "B1_grayworld", "ridge", "gbr") if m in ms.index]
    best_w1 = max(learned + ["cnn_mobilenetv3"], key=lambda m: ms.loc[m, "within1"])
    most_stable = min(learned + ["cnn_mobilenetv3"], key=lambda m: ms.loc[m, "light_shift_dE"])
    raw = ms.loc["B0_raw"]
    abstract = (f"On MST-E ({info['mste_usable']} usable photos of 19 people), the CNN places "
                f"{cnn['within1']:.0%} of photos within one Monk level of the expert label, versus "
                f"{raw['within1']:.0%} for raw skin color (human raters: 87%). The color shift between a person's "
                f"well-lit and poorly-lit photos is {cnn['light_shift_dE']:.1f} CIEDE2000 units for the CNN and "
                f"{raw['light_shift_dE']:.1f} for raw skin color, and on average {cnn['top5_overlap'] * 5:.1f} of the 5 "
                f"recommended shades stay the same (raw: {raw['top5_overlap'] * 5:.1f}). The best within-one-level "
                f"accuracy came from {NAMES[best_w1].strip('*')} and the smallest lighting shift from "
                f"{NAMES[most_stable].strip('*')}.")
    strengths = (f"\n- Lowest well-lit vs poorly-lit color shift: {NAMES[most_stable].strip('*')} "
                 f"({ms.loc[most_stable, 'light_shift_dE']:.2f} dE).\n"
                 f"- Highest MST within-one accuracy: {NAMES[best_w1].strip('*')} ({ms.loc[best_w1, 'within1']:.2f}).\n"
                 f"- On FFHQ validation, the CNN's error on shifted images was {val.loc['cnn_mobilenetv3', 'val_mean_dE_shifted']:.2f} dE "
                 f"vs {val.loc['B0_raw', 'val_mean_dE_shifted']:.2f} for raw skin color.\n")
    top_feats = ", ".join(f"`{k}`" for k in imp.index[:3])
    insights = (f"\n- The three most important color features for the best tabular model ({info['best_tabular']}) were {top_feats}.\n"
                f"- Simulated-lighting validation error (FFHQ) and real-lighting test results (MST-E) can disagree; compare the two "
                f"tables above to see how much of the gain transfers from simulated to real lighting.\n")
    conclusion = (f"We fine-tuned MobileNetV3-Small on {info['n_faces']} FFHQ faces with simulated lighting "
                  f"({info['epochs']} epochs on {info['device']}, best epoch {info['best_epoch']}) and evaluated it on "
                  f"MST-E against four baselines. ")
    testcount = f"{info['mste_usable']} usable photos of 19 people"

    # ---- README ----
    rd = (ROOT / "README.md").read_text()
    for k, v in {"abstract": abstract, "val": val_md, "mste": mste_md, "strengths": strengths,
                 "insights": insights, "conclusion": conclusion, "testcount": testcount}.items():
        rd = put(rd, k, v)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(rd)

    # ---- progress report ----
    pr = (ROOT / "docs/progress.md").read_text()
    status = ("\n| Milestone | Status | Notes |\n|-----------|--------|-------|\n"
              f"| Dataset Preparation | ✅ Completed | {info['n_faces']} FFHQ training faces; MST-E {info['mste_usable']} usable test photos |\n"
              f"| Initial Training | ✅ Completed | MobileNetV3-Small, {info['epochs']} epochs on {info['device']}, best epoch {info['best_epoch']} |\n"
              "| Baseline Evaluation | ✅ Completed | Raw, gray-world, Ridge, boosted trees, constant level |\n"
              "| Model Fine-tuning | ⏳ Not Started | Epochs, learning rate and augmentation strength |\n")
    counts = (f"\n- **Total images:** {info['n_faces']} FFHQ training faces x {info['n_shifts'] + 1} versions each; "
              f"MST-E test photos: {info['mste_usable']} usable of {info['mste_processed']} (dropped {info['mste_video']} video rows, "
              f"{info['mste_masked']} masked, {info['mste_noface']} with no detected face).\n")
    pr = put(pr, "status", status); pr = put(pr, "counts", counts); pr = put(pr, "val", val_md)
    (out / "progress.md" if out != ROOT else ROOT / "docs/progress.md").write_text(pr)
    print("filled README.md and progress.md in", out)


if __name__ == "__main__":
    main()
