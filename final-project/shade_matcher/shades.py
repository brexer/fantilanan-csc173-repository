"""Load foundation shade catalogs (The Pudding, MIT license) and add Lab columns."""
from pathlib import Path
import numpy as np
import pandas as pd
from .colors import hex_to_lab


def _add_lab(df, hex_col):
    hexes = df[hex_col].astype(str).str.strip()
    hexes = hexes.where(hexes.str.startswith("#"), "#" + hexes)
    ok = hexes.str.fullmatch(r"#[0-9a-fA-F]{6}")
    df = df.loc[ok].copy()
    df["hex"] = hexes[ok].str.lower()
    lab = np.array([hex_to_lab(h) for h in df["hex"]])
    df["L"], df["a"], df["b"] = lab[:, 0], lab[:, 1], lab[:, 2]
    return df


def load_all_shades(path):
    """TidyTuesday 2021-03-30 allShades.csv (Sephora + Ulta swatches)."""
    df = pd.read_csv(path)
    df = _add_lab(df, "hex")
    df["shade"] = df["name"].fillna(df["specific"]).fillna("").astype(str)
    df = df.drop_duplicates(subset=["brand", "product", "hex"])
    return df[["brand", "product", "shade", "hex", "L", "a", "b"]].reset_index(drop=True)


def load_pudding_2018(path):
    """the-pudding/data makeup-shades/shades.csv (2018, multi-country)."""
    df = pd.read_csv(path)
    df = _add_lab(df.rename(columns={"L": "L_pudding"}), "hex")
    df["shade"] = ""
    return df[["brand", "product", "shade", "hex", "L", "a", "b", "group"]].reset_index(drop=True)


def clean_catalog(df, min_chroma=4.0, verbose=True):
    """Drop swatches that cannot be foundation colors.

    Some swatch hex values are the page background, not the product
    (e.g. a shade named "Deep Mahogany" stored as #fbfbfb), and some rows
    are mixing pigments (pure blue, white). We keep colors with chroma
    C* >= min_chroma and a yellowish hue (b* > 0), which all real skin shades have.
    """
    chroma = np.hypot(df["a"], df["b"])
    keep = (chroma >= min_chroma) & (df["b"] > 0)
    if verbose:
        print(f"catalog: kept {keep.sum()} of {len(df)} shades "
              f"(dropped {(~keep).sum()} grey/white/non-skin swatches)")
    return df.loc[keep].reset_index(drop=True)


def load_catalog(data_dir="data", clean=True, verbose=False):
    d = Path(data_dir)
    df = load_all_shades(d / "allShades.csv")
    return clean_catalog(df, verbose=verbose) if clean else df
