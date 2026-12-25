"""K-means vehicle segments as an alternative grouping for the Kitagawa decomposition.

Segments are built from three technical characteristics (mass, power,
displacement), standardised, with registrations as sample weights. They are fit
on 2015 and 2016 pooled so that both years share the same centroids; the
decomposition then asks how much of the 2015-2016 NEDC change comes from shifts
between size/performance segments rather than between powertrains.

For 2015-2024 (kmeans_tno_kitagawa) the segments use mass and power only, because
displacement is 0 for the many electric cars of 2024, and are fit on 2015 and 2024
pooled. 2015 values are TNO-converted to an approximate WLTP scale (three scenarios,
src/tno.py) and 2024 values are observed WLTP.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import kitagawa_decomposition
from src.tno import SCENARIOS, estimate_rows, load_year, prepare_2024

FEATURES = ["mass", "power", "displacement"]
MISSING_SEGMENT = "Missing characteristics"


def load_segmentation_frame(files: dict[int, Path], country_code: str = "FR") -> pd.DataFrame:
    """Vehicle rows with NEDC CO2, registrations and the clustering features.

    Uses the same row rules as aggregate_eea_vehicle_file: final-status rows of
    the requested country, registrations >= 0, CO2 >= 0 for the NEDC means.
    Electric cars have no displacement; it is set to 0 for them, not missing.
    """
    cols = {"Country", "MS", "Status", "Ft", "r", "Enedc (g/km)", "m (kg)", "ep (KW)", "ec (cm3)"}
    frames = []
    for year, path in files.items():
        d = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
        country_col = "Country" if "Country" in d else "MS" if "MS" in d else None
        if country_col:
            d = d[d[country_col].astype(str).str.upper().eq(country_code)]
        if "Status" in d:
            d = d[d["Status"].astype(str).str.upper().eq("F")]
        out = pd.DataFrame({
            "Year": int(year),
            "Ft": d["Ft"].fillna("unknown").astype(str).str.strip().str.lower(),
            "r": pd.to_numeric(d["r"], errors="coerce"),
            "co2": pd.to_numeric(d["Enedc (g/km)"], errors="coerce"),
            "mass": pd.to_numeric(d["m (kg)"], errors="coerce"),
            "power": pd.to_numeric(d["ep (KW)"], errors="coerce"),
            "displacement": pd.to_numeric(d["ec (cm3)"], errors="coerce"),
        })
        electric = out["Ft"].eq("electric")
        out.loc[electric & (out["displacement"].isna() | out["displacement"].le(0)), "displacement"] = 0.0
        out.loc[out["r"].lt(0), "r"] = np.nan
        frames.append(out)
    d = pd.concat(frames, ignore_index=True)
    d["valid_features"] = (
        d["mass"].gt(0) & d["power"].gt(0)
        & (d["displacement"].gt(0) | d["Ft"].eq("electric"))
        & d["r"].gt(0)
    )
    return d


def _scaled(d: pd.DataFrame, features: list[str] = FEATURES):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(d[features], sample_weight=d["r"])
    return scaler, scaler.transform(d[features])


def _elbow_k(k_values: np.ndarray, inertia: np.ndarray) -> int:
    """Elbow = point of the inertia curve furthest from the chord joining its ends."""
    x = (k_values - k_values.min()) / (k_values.max() - k_values.min())
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min())
    distance = np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y + x[-1] * y[0] - y[-1] * x[0])
    return int(k_values[np.argmax(distance)])


def choose_k(
    d: pd.DataFrame, k_range: range = range(2, 11), random_state: int = 42, silhouette_sample: int = 10_000,
) -> tuple[pd.DataFrame, int, int]:
    """Weighted inertia (elbow) and silhouette score for each k.

    The silhouette is computed on a seeded subsample drawn with probability
    proportional to registrations, so it describes the market, not the catalogue.
    Returns (table, elbow k, silhouette-maximising k).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    fit = d[d["valid_features"]]
    _, X = _scaled(fit)
    w = fit["r"].to_numpy(dtype=float)
    rng = np.random.default_rng(random_state)
    n = min(silhouette_sample, len(fit))
    sample = rng.choice(len(fit), size=n, replace=True, p=w / w.sum())
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X, sample_weight=w)
        rows.append({
            "k": k, "weighted_inertia": float(km.inertia_),
            "silhouette_weighted_sample": float(silhouette_score(X[sample], km.labels_[sample])),
            "smallest_segment_registration_share_pct": float(
                pd.Series(w).groupby(km.labels_).sum().min() / w.sum() * 100),
        })
    table = pd.DataFrame(rows)
    elbow = _elbow_k(table["k"].to_numpy(), table["weighted_inertia"].to_numpy())
    best_silhouette = int(table.loc[table["silhouette_weighted_sample"].idxmax(), "k"])
    table["elbow_k"] = elbow
    table["silhouette_k"] = best_silhouette
    table["silhouette_sample_size"] = n
    return table, elbow, best_silhouette


def assign_segments(
    d: pd.DataFrame, k: int, random_state: int = 42, features: list[str] = FEATURES, profiles: bool = True,
) -> tuple[pd.Series, pd.DataFrame | None]:
    """Fit k-means on pooled years; label segments S1..Sk by increasing mean mass.

    Rows without valid characteristics get their own segment so the decomposition
    keeps every registration and reproduces the official mean CO2 of each year.
    """
    from sklearn.cluster import KMeans

    fit = d[d["valid_features"]]
    scaler, X = _scaled(fit, features)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X, sample_weight=fit["r"])
    centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=features)
    order = centres["mass"].sort_values().index
    names = {old: f"S{new + 1}" for new, old in enumerate(order)}
    labels = pd.Series(MISSING_SEGMENT, index=d.index, dtype="object")
    labels.loc[fit.index] = pd.Series(km.labels_, index=fit.index).map(names)
    profile = segment_profiles(d.assign(segment=labels)) if profiles else None
    return labels, profile


def segment_profiles(d: pd.DataFrame) -> pd.DataFrame:
    """Registration-weighted characteristics and NEDC CO2 of each segment and year."""
    def wmean(g, col):
        ok = g[col].notna() & g["r"].gt(0)
        return np.average(g.loc[ok, col], weights=g.loc[ok, "r"]) if ok.any() else np.nan
    rows = []
    for (year, seg), g in d.groupby(["Year", "segment"]):
        nedc = g[g["co2"].ge(0)]
        rows.append({
            "Year": year, "segment": seg, "rows": len(g), "registrations": float(g["r"].sum()),
            "mean_mass_kg": wmean(g, "mass"), "mean_power_kW": wmean(g, "power"),
            "mean_displacement_cm3": wmean(g, "displacement"),
            "mean_NEDC_g_km": wmean(nedc, "co2"),
            "diesel_share_pct": float(g.loc[g["Ft"].eq("diesel"), "r"].sum() / g["r"].sum() * 100),
            "electric_share_pct": float(g.loc[g["Ft"].eq("electric"), "r"].sum() / g["r"].sum() * 100),
        })
    out = pd.DataFrame(rows)
    out["share_of_year_pct"] = out["registrations"] / out.groupby("Year")["registrations"].transform("sum") * 100
    return out


def segment_summary(d: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Summary in the format expected by kitagawa_decomposition (NEDC only)."""
    valid = d["co2"].ge(0) & d["r"].notna()
    s = pd.DataFrame({
        "Year": d["Year"], "Motorisation_clean": labels,
        "NEDC_reg": d["r"].where(valid, 0.0).fillna(0.0),
        "NEDC_weighted": (d["co2"] * d["r"]).where(valid, 0.0).fillna(0.0),
    })
    return s.groupby(["Year", "Motorisation_clean"], as_index=False).sum()


def kmeans_kitagawa(
    d: pd.DataFrame, k_values: list[int], year0: int = 2015, year1: int = 2016, random_state: int = 42,
) -> tuple[pd.DataFrame, dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]]:
    """Kitagawa decomposition with k-means segments for each k in k_values.

    Returns a one-row-per-k table and, per k, (detail, summary row, profiles).
    """
    rows, details = [], {}
    for k in k_values:
        labels, profile = assign_segments(d, k, random_state=random_state)
        detail, summary_row = kitagawa_decomposition(segment_summary(d, labels), year0, year1, protocol="NEDC")
        details[k] = (detail, summary_row, profile)
        row = summary_row.iloc[0].to_dict()
        row.update({"grouping": f"k-means segments, k={k}", "k": k})
        rows.append(row)
    return pd.DataFrame(rows), details


def kmeans_tno_kitagawa(
    k: int, year0: int = 2015, year1: int = 2024, random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Kitagawa year0-year1 by k-means segment (mass, power), per TNO scenario.

    Uses the same rows, weights and values as the powertrain TNO decomposition
    (src/tno.py): 'Other / unclassified' rows are outside the common support and
    dropped; rows without mass or power form their own group. Returns
    (summary by scenario, detail by segment and scenario, segment profiles).
    """
    frames = []
    for year, raw in [(year0, estimate_rows(load_year(year0))), (year1, prepare_2024(load_year(year1)))]:
        f = pd.DataFrame({
            "Year": year, "motorisation": raw["motorisation"],
            # Dual-fuel labels ("petrol/electric", "petrol-electric", ...) are plug-in hybrids.
            "plug_in": raw["Ft"].str.contains(r"(?:petrol|diesel).*[/-]e", regex=True, na=False).astype(bool),
            "r": raw["r"].where(raw["r"].ge(0), 0).fillna(0),
            "mass": raw["m (kg)"], "power": pd.to_numeric(raw["ep (KW)"], errors="coerce"),
        })
        for name in SCENARIOS:
            f[name] = raw[f"WLTP_est_{name}_g_km"]
        frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    d = d[d["motorisation"].ne("Other / unclassified")].reset_index(drop=True)
    d["valid_features"] = d["mass"].gt(0) & d["power"].gt(0) & d["r"].gt(0)
    labels, _ = assign_segments(d, k, random_state=random_state, features=["mass", "power"], profiles=False)
    d["segment"] = labels

    summaries, details = [], []
    for name in SCENARIOS:
        valid = d[name].notna() & d["r"].gt(0)
        s = pd.DataFrame({
            "Year": d["Year"], "Motorisation_clean": d["segment"],
            "WLTP_reg": d["r"].where(valid, 0.0), "WLTP_weighted": (d[name] * d["r"]).where(valid, 0.0),
        }).groupby(["Year", "Motorisation_clean"], as_index=False).sum()
        detail, summary_row = kitagawa_decomposition(s, year0, year1, protocol="WLTP")
        summary_row.insert(0, "scenario", name)
        summary_row["protocol"] = f"{year0} NEDC converted by TNO ({name}); {year1} observed WLTP"
        detail.insert(0, "scenario", name)
        summaries.append(summary_row)
        details.append(detail.rename(columns={"Motorisation_clean": "segment"}))

    rows = []
    for (year, seg), g in d.groupby(["Year", "segment"]):
        w = g["r"]
        ok = g["mass"].gt(0) & g["power"].gt(0) & w.gt(0)
        rows.append({
            "Year": year, "segment": seg, "rows": len(g), "registrations": float(w.sum()),
            "mean_mass_kg": float(np.average(g.loc[ok, "mass"], weights=w[ok])) if ok.any() else np.nan,
            "mean_power_kW": float(np.average(g.loc[ok, "power"], weights=w[ok])) if ok.any() else np.nan,
            "battery_electric_share_pct": float(w[g["motorisation"].eq("Battery electric")].sum() / w.sum() * 100),
            "plug_in_hybrid_share_pct": float(w[g["plug_in"]].sum() / w.sum() * 100),
            "hybrid_incl_plug_in_share_pct": float(w[g["motorisation"].str.contains("hybrid")].sum() / w.sum() * 100),
        })
    profile = pd.DataFrame(rows)
    profile["share_of_year_pct"] = profile["registrations"] / profile.groupby("Year")["registrations"].transform("sum") * 100
    return (pd.concat(summaries, ignore_index=True), pd.concat(details, ignore_index=True)
            .sort_values(["scenario", "segment"]).reset_index(drop=True), profile)
