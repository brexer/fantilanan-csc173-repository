"""Training-data generation, model fitting and MST-E evaluation.

Used by notebooks/train_and_evaluate.ipynb. Kept here so it can be tested and read on its own.
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .augment import random_shift
from .colors import delta_e, nearest_mst, MST_LAB
from .features import FEATURE_NAMES, extract, skin_target

TARGET = ["y_L", "y_a", "y_b"]


# ---------- 1. training rows from unlabeled faces ----------
def training_rows(rgb01, masks, face_id, n_shifts, rng):
    """One row for the original photo plus n_shifts rows with simulated lighting.

    Target = skin color of the ORIGINAL photo; features come from the shifted photo.
    Landmarks/masks are computed once: a color shift does not move the face.
    """
    y = skin_target(rgb01, masks)
    rows = []
    for k in range(n_shifts + 1):
        img = rgb01 if k == 0 else random_shift(rgb01, rng)[0]
        f = extract(img, masks)
        if f is not None:
            rows.append([face_id, k, *f, *y])
    return rows


def rows_to_frame(rows):
    return pd.DataFrame(rows, columns=["face_id", "shift_id", *FEATURE_NAMES, *TARGET])


# ---------- 2. models ----------
def make_models(seed=42):
    return {
        "ridge": make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0)),
        "gbr": make_pipeline(SimpleImputer(), MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.1, random_state=seed))),
    }


def split_by_face(df, val_frac=0.2, seed=42):
    """Train/validation split by face, so no face's variants sit on both sides."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr, va = next(gss.split(df, groups=df["face_id"]))
    return df.iloc[tr], df.iloc[va]


def mean_de(pred, true):
    return float(np.mean(delta_e(pred, true)))


def baseline_preds(X):
    """B0: raw skin median. B1: gray-world corrected skin median."""
    return {"B0_raw": X[["skin_L_p50", "skin_a_p50", "skin_b_p50"]].to_numpy(),
            "B1_grayworld": X[["gw_skin_L", "gw_skin_a", "gw_skin_b"]].to_numpy()}


# ---------- 3. MST-E evaluation ----------
def mst_of(lab_rows):
    return np.array([nearest_mst(l)[0] for l in lab_rows])


def top5(lab, catalog):
    d = delta_e(lab, catalog[["L", "a", "b"]].to_numpy())
    out = catalog.assign(dE=d).sort_values("dE")
    out = out.groupby(["brand", "product"], sort=False).head(1).head(5)
    return set(out["hex"] + "|" + out["brand"] + "|" + out["product"])


def bootstrap_ci(values, n=2000, seed=0):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def evaluate(df, preds, catalog, subject="subject", label="mst", lighting="lighting"):
    """df: one row per MST-E photo; preds: {method: (n,3) Lab}. Returns (summary, per_subject)."""
    summary, per_subj = [], []
    for name, P in preds.items():
        d = df[[subject, label, lighting]].copy()
        d[["L", "a", "b"]] = P
        d["mst_pred"] = mst_of(P) if name != "B2_constant" else P[:, 0].astype(int)
        d["err"] = (d["mst_pred"] - d[label]).abs()
        rows = []
        for s, g in d.groupby(subject):
            r = {"method": name, "subject": s, "mst_true": int(g[label].iloc[0]), "n": len(g),
                 "exact": (g.err == 0).mean(), "within1": (g.err <= 1).mean(), "mae": g.err.mean()}
            well, poor = g[g[lighting] == "well_lit"], g[g[lighting] == "poorly_lit"]
            if name != "B2_constant" and len(well) and len(poor):
                mw, mp = well[["L", "a", "b"]].median().to_numpy(), poor[["L", "a", "b"]].median().to_numpy()
                r["light_shift_dE"] = float(delta_e(mw, mp)[0])
                r["top5_overlap"] = len(top5(mw, catalog) & top5(mp, catalog)) / 5
            if name != "B2_constant" and len(g) > 1:
                lab = g[["L", "a", "b"]].to_numpy()
                med = np.median(lab, axis=0)
                r["spread_dE"] = float(np.median(delta_e(lab, np.repeat(med[None], len(lab), 0))))
            rows.append(r)
        ps = pd.DataFrame(rows)
        per_subj.append(ps)
        row = {"method": name, "images": len(d), "subjects": ps.shape[0]}
        for m in ("exact", "within1", "mae", "light_shift_dE", "top5_overlap", "spread_dE"):
            if m in ps:
                row[m] = ps[m].mean()                  # macro average over subjects
                lo, hi = bootstrap_ci(ps[m])
                row[m + "_ci"] = f"[{lo:.2f}, {hi:.2f}]"
        summary.append(row)
    return pd.DataFrame(summary), pd.concat(per_subj, ignore_index=True)
