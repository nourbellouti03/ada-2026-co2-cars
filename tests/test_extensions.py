from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_selection import grouped_cv_comparison
from src.segmentation import choose_k, kmeans_kitagawa


def _synthetic_eea(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mass = rng.uniform(900, 2000, n)
    power = mass * 0.07 + rng.normal(0, 8, n)
    disp = mass * 1.1 + rng.normal(0, 150, n)
    ft = rng.choice(["petrol", "diesel"], n)
    co2 = 20 + 0.05 * mass + 0.3 * power + np.where(ft == "diesel", -10, 0) + rng.normal(0, 4, n)
    return pd.DataFrame({
        "Enedc (g/km)": co2, "m (kg)": mass, "ep (KW)": power, "ec (cm3)": disp,
        "r": rng.integers(1, 50, n), "Ft": ft, "Cn": [f"model{i % 60}" for i in range(n)],
        "Mk": [f"make{i % 7}" for i in range(n)],
    })


def test_grouped_cv_keeps_commercial_names_apart_and_beats_baseline():
    folds, summary = grouped_cv_comparison(_synthetic_eea(), n_splits=3, inner_splits=2)
    assert folds["train_test_commercial_name_overlap"].eq(0).all()
    assert folds["fold"].nunique() == 3
    rmse = summary.set_index("model")["weighted_RMSE_g_km_mean"]
    assert {"Ridge, polynomial degree 2", "Lasso, polynomial degree 2", "Gradient boosting (histogram)"} <= set(rmse.index)
    assert rmse["Weighted least squares"] < rmse["Weighted mean baseline"]


def test_kmeans_kitagawa_reproduces_yearly_means_and_identity():
    raw = _synthetic_eea(400, seed=1)
    d = pd.DataFrame({
        "Year": np.repeat([2015, 2016], 200), "Ft": raw["Ft"], "r": raw["r"].astype(float),
        "co2": raw["Enedc (g/km)"], "mass": raw["m (kg)"], "power": raw["ep (KW)"],
        "displacement": raw["ec (cm3)"],
    })
    d.loc[0, "mass"] = np.nan  # one row without characteristics must stay in the means
    d["valid_features"] = d[["mass", "power", "displacement"]].gt(0).all(axis=1) & d["r"].gt(0)
    table, elbow, best = choose_k(d, k_range=range(2, 6), silhouette_sample=300)
    assert elbow in range(2, 6) and best in range(2, 6)
    by_k, _ = kmeans_kitagawa(d, [elbow])
    row = by_k.iloc[0]
    for year, col in [(2015, "mean_year0_g_km"), (2016, "mean_year1_g_km")]:
        g = d[d["Year"] == year]
        assert np.isclose(row[col], np.average(g["co2"], weights=g["r"]))
    assert np.isclose(row["mix_effect_g_km"] + row["within_effect_g_km"], row["total_change_g_km"])
