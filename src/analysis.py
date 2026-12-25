from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd


def overall_eea_means(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, g in summary.groupby("Year"):
        # WLTP is preferred from 2020 onward whenever available, preserving a
        # coherent post-transition series; pre-2020 raw extracts use NEDC.
        preferred = "WLTP" if int(year) >= 2020 else "NEDC"
        fallback = "NEDC" if preferred == "WLTP" else "WLTP"
        if g[f"{preferred}_reg"].sum() > 0:
            protocol = preferred
            denom = g[f"{protocol}_reg"].sum()
            weighted = g[f"{protocol}_weighted"].sum()
        elif g[f"{fallback}_reg"].sum() > 0:
            protocol = fallback
            denom = g[f"{protocol}_reg"].sum()
            weighted = g[f"{protocol}_weighted"].sum()
        else:
            continue
        rows.append({"year": int(year), "protocol": protocol, "registrations": int(g["Registrations"].sum()),
                     "valid_registrations": int(denom), "mean_co2_g_km": weighted / denom,
                     "coverage_pct": denom / g["Registrations"].sum() * 100})
    return pd.DataFrame(rows).sort_values("year")


def kitagawa_weighted_means(
    data: pd.DataFrame,
    year0: int,
    year1: int,
    mean_col: str = "mean",
    weight_col: str = "registrations",
    category_col: str = "category",
    year_col: str = "Year",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Symmetric Kitagawa decomposition for any weighted category means.

    Categories without positive measured registrations and a valid mean in both
    years are excluded from common support. Weights are renormalised over that
    support; callers should report its coverage against the full population.
    """
    required = {mean_col, weight_col, category_col, year_col}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Kitagawa input is missing columns: {sorted(missing)}")
    d = data[data[year_col].isin([year0, year1])].copy()
    if set(d[year_col].dropna().unique()) != {year0, year1}:
        raise ValueError(f"Missing year(s) for decomposition: {year0}, {year1}")
    d[mean_col] = pd.to_numeric(d[mean_col], errors="coerce")
    d[weight_col] = pd.to_numeric(d[weight_col], errors="coerce")
    d = d[d[weight_col].gt(0) & np.isfinite(d[mean_col])].copy()
    if d.empty:
        raise ValueError("No positive-weight observations with valid category means.")
    # Combine duplicate category/year rows by their registration-weighted mean.
    d["_weighted_total"] = d[mean_col] * d[weight_col]
    grouped = d.groupby([category_col, year_col], as_index=False).agg(
        _weighted_total=("_weighted_total", "sum"),
        _weight=(weight_col, "sum"),
    )
    grouped["_mean"] = grouped["_weighted_total"] / grouped["_weight"]
    means = grouped.pivot(index=category_col, columns=year_col, values="_mean")
    weights = grouped.pivot(index=category_col, columns=year_col, values="_weight")
    common = means[[year0, year1]].notna().all(axis=1)
    common &= weights[[year0, year1]].gt(0).all(axis=1)
    categories = list(means.index[common])
    if not categories:
        raise ValueError("No categories have common support in both years.")
    n0, n1 = weights.loc[categories, year0], weights.loc[categories, year1]
    s0, s1 = n0 / n0.sum(), n1 / n1.sum()
    m0, m1 = means.loc[categories, year0], means.loc[categories, year1]
    mix = (s1 - s0) * (m1 + m0) / 2
    within = (m1 - m0) * (s1 + s0) / 2
    detail = pd.DataFrame({
        category_col: categories,
        f"share_{year0}": s0.reindex(categories).to_numpy(),
        f"share_{year1}": s1.reindex(categories).to_numpy(),
        f"mean_{year0}": m0.reindex(categories).to_numpy(),
        f"mean_{year1}": m1.reindex(categories).to_numpy(),
        "mix_effect_g_km": mix.reindex(categories).to_numpy(),
        "within_effect_g_km": within.reindex(categories).to_numpy(),
    })
    average0, average1 = float((s0 * m0).sum()), float((s1 * m1).sum())
    total_change = average1 - average0
    mix_total, within_total = float(mix.sum()), float(within.sum())
    summary = pd.DataFrame([{
        "year0": year0, "year1": year1, "mean_year0_g_km": average0,
        "mean_year1_g_km": average1, "total_change_g_km": total_change,
        "mix_effect_g_km": mix_total, "within_effect_g_km": within_total,
        "mix_effect_pct_of_total": mix_total / total_change * 100 if total_change else np.nan,
        "within_effect_pct_of_total": within_total / total_change * 100 if total_change else np.nan,
        "decomposition_check_g_km": mix_total + within_total,
        f"registrations_year0": float(n0.sum()),
        f"registrations_year1": float(n1.sum()),
        "common_support_categories": len(categories),
    }])
    return detail, summary


def kitagawa_decomposition(summary: pd.DataFrame, year0: int, year1: int, protocol: str = "NEDC") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Symmetric shift-share decomposition of mean CO2 into mix and within effects.

    Δ average = mix effect + within-powertrain effect. Uses registration weights
    and emissions measured under the same test protocol in both years.
    """
    protocol = protocol.upper()
    if protocol not in {"NEDC", "WLTP"}:
        raise ValueError("protocol must be NEDC or WLTP")
    reg_col = f"{protocol}_reg"
    weighted_col = f"{protocol}_weighted"
    d = summary[summary["Year"].isin([year0, year1])].copy()
    if set(d["Year"].unique()) != {year0, year1}:
        raise ValueError(f"Missing year(s) for decomposition: {year0}, {year1}")
    if (d.groupby("Year")[reg_col].sum() <= 0).any():
        raise ValueError(f"No valid {protocol} registrations in one of the selected years.")
    totals = d.groupby("Year")[reg_col].sum().to_dict()
    categories = sorted(d["Motorisation_clean"].unique())
    records = []
    for cat in categories:
        row = {"Motorisation_clean": cat}
        for year in [year0, year1]:
            g = d[(d["Year"] == year) & (d["Motorisation_clean"] == cat)]
            n = float(g[reg_col].sum()) if len(g) else 0.0
            wsum = float(g[weighted_col].sum()) if len(g) else 0.0
            row[f"share_{year}"] = n / totals[year]
            row[f"mean_{year}"] = wsum / n if n > 0 else 0.0
        row["mix_effect_g_km"] = (row[f"share_{year1}"] - row[f"share_{year0}"]) * (row[f"mean_{year1}"] + row[f"mean_{year0}"]) / 2
        row["within_effect_g_km"] = (row[f"mean_{year1}"] - row[f"mean_{year0}"]) * (row[f"share_{year1}"] + row[f"share_{year0}"]) / 2
        records.append(row)
    detail = pd.DataFrame(records)
    avg = {}
    for year in [year0, year1]:
        avg[year] = float((detail[f"share_{year}"] * detail[f"mean_{year}"]).sum())
    mix = float(detail["mix_effect_g_km"].sum())
    within = float(detail["within_effect_g_km"].sum())
    total_change = avg[year1] - avg[year0]
    summary_row = pd.DataFrame([{
        "year0": year0, "year1": year1, "protocol": protocol,
        "mean_year0_g_km": avg[year0], "mean_year1_g_km": avg[year1],
        "total_change_g_km": total_change,
        "mix_effect_g_km": mix, "within_effect_g_km": within,
        "mix_effect_pct_of_total": mix / total_change * 100 if total_change else np.nan,
        "within_effect_pct_of_total": within / total_change * 100 if total_change else np.nan,
        "decomposition_check_g_km": mix + within,
        "registrations_year0": totals[year0], "registrations_year1": totals[year1],
    }])
    return detail, summary_row


def prepare_vehicle_model_frame(eea: pd.DataFrame) -> tuple[pd.DataFrame, int, float, bool]:
    """Build the vehicle-level modelling sample (NEDC CO2, registrations as weights).

    Returns the sample, the number of excluded rows, their registrations and
    whether several countries are pooled. Shared by the holdout models and the
    grouped cross-validation so that every model sees the same rows.
    """
    d = eea.copy()
    d["co2"] = pd.to_numeric(d["Enedc (g/km)"], errors="coerce")
    d["mass"] = pd.to_numeric(d["m (kg)"], errors="coerce")
    d["power"] = pd.to_numeric(d["ep (KW)"], errors="coerce")
    d["displacement"] = pd.to_numeric(d["ec (cm3)"], errors="coerce")
    d["weight"] = pd.to_numeric(d["r"], errors="coerce")
    d["Ft"] = d["Ft"].fillna("Unknown").astype(str).str.strip().str.lower()
    d["Cn"] = d["Cn"].fillna("Unknown").astype(str).str.strip()
    d["Mk"] = d.get("Mk", pd.Series("Unknown", index=d.index)).fillna("Unknown").astype(str).str.strip()
    pooled_country_model = "Country" in d and d["Country"].nunique(dropna=True) > 1
    if pooled_country_model:
        d["Country"] = d["Country"].fillna("Unknown").astype(str).str.strip().str.upper()
    eligible = (
        d["weight"].gt(0) & d["co2"].ge(0) & d["mass"].gt(0)
        & d["power"].gt(0) & d["displacement"].ge(0)
    )
    excluded_rows = int((~eligible).sum())
    excluded_registrations = float(d.loc[~eligible, "weight"].clip(lower=0).sum())
    d = d[eligible].copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["co2", "mass", "power", "displacement", "Ft"])
    if len(d) < 100:
        raise ValueError("Too few observations remain for vehicle-level modelling.")
    return d, excluded_rows, excluded_registrations, bool(pooled_country_model)


def weighted_metrics(y, pred, weights) -> tuple[float, float, float, float, float, float]:
    """Registration-weighted and unweighted RMSE, MAE and R2."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred) & np.isfinite(weights) & (weights > 0)
    y, pred, weights = y[ok], pred[ok], weights[ok]
    mean = np.average(y, weights=weights)
    rmse = np.sqrt(np.average((y - pred) ** 2, weights=weights))
    mae = np.average(np.abs(y - pred), weights=weights)
    r2 = 1 - np.sum(weights * (y - pred) ** 2) / np.sum(weights * (y - mean) ** 2)
    unweighted_rmse = np.sqrt(np.mean((y - pred) ** 2))
    unweighted_mae = np.mean(np.abs(y - pred))
    unweighted_r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return rmse, mae, r2, unweighted_rmse, unweighted_mae, unweighted_r2


def weighted_regression_and_forest(eea_2015: pd.DataFrame, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit OLS, registration-weighted WLS and RF with model-name holdout.

    Holdout split is by commercial model name, so all variants of a model remain
    on one side. Metrics are weighted by the registrations column r.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.inspection import permutation_importance
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    import statsmodels.formula.api as smf

    d, excluded_rows, excluded_registrations, pooled_country_model = prepare_vehicle_model_frame(eea_2015)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_idx, test_idx = next(splitter.split(d, groups=d["Cn"]))
    train = d.iloc[train_idx].copy()
    test = d.iloc[test_idx].copy()

    metrics = weighted_metrics

    # Unweighted and registration-weighted linear benchmarks, same predictors.
    country_term = " + C(Country)" if pooled_country_model else ""
    formula = f"co2 ~ mass + power + displacement + C(Ft){country_term}"
    ols = smf.ols(formula, data=train).fit(cov_type="HC3")
    ols_pred = ols.predict(test)
    ols_metrics = metrics(test["co2"], ols_pred, test["weight"])
    wls = smf.wls(formula, data=train, weights=train["weight"]).fit(cov_type="HC3")
    wls_pred = wls.predict(test)
    wls_metrics = metrics(test["co2"], wls_pred, test["weight"])

    num_cols = ["mass", "power", "displacement"]
    cat_cols = ["Ft", "Mk"] + (["Country"] if pooled_country_model else [])
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    forest = Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=10, max_features=0.8,
            n_jobs=1, random_state=random_state,
        )),
    ])
    forest.fit(train[num_cols + cat_cols], train["co2"], model__sample_weight=train["weight"])
    rf_pred = forest.predict(test[num_cols + cat_cols])
    rf_metrics = metrics(test["co2"], rf_pred, test["weight"])
    permutation = permutation_importance(
        forest, test[num_cols + cat_cols], test["co2"],
        scoring="neg_root_mean_squared_error", n_repeats=8,
        random_state=random_state, n_jobs=1, sample_weight=test["weight"],
    )
    permutation_importance_table = pd.DataFrame({
        "feature": num_cols + cat_cols,
        "permutation_importance_weighted_rmse": permutation.importances_mean,
        "permutation_std": permutation.importances_std,
        "repeats": permutation.importances.shape[1],
    }).sort_values("permutation_importance_weighted_rmse", ascending=False)

    baseline_value = np.average(train["co2"], weights=train["weight"])
    base_pred = np.repeat(baseline_value, len(test))
    base_metrics = metrics(test["co2"], base_pred, test["weight"])

    def metric_record(label, values):
        return {
            "model": label,
            "weighted_RMSE_g_km": values[0], "weighted_MAE_g_km": values[1], "weighted_R2": values[2],
            "RMSE_g_km": values[3], "MAE_g_km": values[4], "R2": values[5],
        }

    model_metrics = pd.DataFrame([
        metric_record("Weighted mean baseline", base_metrics),
        metric_record("OLS", ols_metrics),
        metric_record("Weighted least squares", wls_metrics),
        metric_record("Random forest", rf_metrics),
    ])

    ci = wls.conf_int()
    coefficients = pd.DataFrame({
        "term": wls.params.index,
        "coefficient": wls.params.values,
        "robust_std_error": wls.bse.values,
        "p_value": wls.pvalues.values,
        "ci_lower": ci[0].values,
        "ci_upper": ci[1].values,
    })
    coefficients["model"] = "Weighted least squares, 2015 cross-section"
    ols_ci = ols.conf_int()
    ols_coefficients = pd.DataFrame({
        "term": ols.params.index, "coefficient": ols.params.values,
        "robust_std_error": ols.bse.values, "p_value": ols.pvalues.values,
        "ci_lower": ols_ci[0].values, "ci_upper": ols_ci[1].values,
    })
    ols_coefficients["model"] = "OLS, 2015 cross-section"
    coefficients = pd.concat([ols_coefficients, coefficients], ignore_index=True)

    feature_names = forest.named_steps["preprocess"].get_feature_names_out()
    importances = forest.named_steps["model"].feature_importances_
    raw_importances = pd.DataFrame({"encoded_feature": feature_names, "importance": importances})
    def feature_label(name: str) -> str:
        if name.endswith("__mass"):
            return "Vehicle mass"
        if name.endswith("__power"):
            return "Engine power"
        if name.endswith("__displacement"):
            return "Engine displacement"
        if "Ft_" in name:
            return "Fuel type"
        if "Mk_" in name:
            return "Manufacturer"
        if "Country_" in name:
            return "Country"
        return "Other encoded feature"
    raw_importances["feature_group"] = raw_importances["encoded_feature"].map(feature_label)
    feature_group_importance = raw_importances.groupby("feature_group", as_index=False)["importance"].sum().sort_values("importance", ascending=False)

    model_metadata = pd.DataFrame([{
        "sample_rows": len(d), "train_rows": len(train), "test_rows": len(test),
        "sample_registrations": int(d["weight"].sum()),
        "train_registrations": int(train["weight"].sum()), "test_registrations": int(test["weight"].sum()),
        "unique_commercial_names": int(d["Cn"].nunique()),
        "train_unique_commercial_names": int(train["Cn"].nunique()),
        "test_unique_commercial_names": int(test["Cn"].nunique()),
        "train_test_commercial_name_overlap": int(len(set(train["Cn"]) & set(test["Cn"]))),
        "test_split": "20% of commercial names held out; random_state=42",
        "measurement_protocol": "NEDC; 2015 only",
        "excluded_rows_invalid_outcome_weight_or_characteristics": excluded_rows,
        "excluded_nonnegative_registrations": excluded_registrations,
        "predictors": "CO2 ~ mass + power + displacement + fuel type; RF also includes make",
        "pooled_country_model": pooled_country_model,
        "country_codes": ";".join(sorted(d["Country"].unique())) if pooled_country_model else "single country",
        "linear_formula": formula,
    }])
    return model_metrics, coefficients, feature_group_importance.assign(**{"sample_rows": len(d)}), model_metadata, permutation_importance_table


def fixed_intensity_mix_counterfactual(
    eurostat_shares: pd.DataFrame,
    eea_summary: pd.DataFrame,
    year0: int = 2015,
    year1: int = 2024,
    reference_year: int = 2024,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Isolate the market-composition channel using fixed reference-year intensities.

    Every year is reweighted using the same EEA WLTP intensity for each mapped
    powertrain, taken from ``reference_year``. This is a counterfactual, not an
    estimate of historical observed fleet emissions. Only powertrains with an
    explicit mapping between Eurostat and the EEA category system are retained;
    shares are renormalised within this matched subset and the matched coverage
    is reported.
    """
    mapping = {
        "Petrol - conventional": "Petrol",
        "Diesel - conventional": "Diesel",
        "Petrol - full hybrid": "Hybrid petrol",
        "Diesel - full hybrid": "Hybrid diesel",
        "Petrol - plug-in hybrid": "Plug-in hybrid petrol",
        "Diesel - plug-in hybrid": "Plug-in hybrid diesel",
        "Battery electric": "Electric",
        "Hydrogen / fuel cell": "Hydrogen",
        "LPG": "LPG",
        "Natural gas": "Natural gas / biomethane",
    }
    intensities = eea_summary[eea_summary["Year"].eq(reference_year)].copy()
    intensity_col = "WLTP_mean" if intensities["WLTP_reg"].sum() > 0 else None
    if intensity_col is None:
        raise ValueError(f"No WLTP reference intensities found for EEA year {reference_year}.")
    intensity_lookup = intensities.set_index("Motorisation_clean")[intensity_col].to_dict()
    d = eurostat_shares[eurostat_shares["year"].isin([year0, year1])].copy()
    d["eea_motorisation"] = d["powertrain"].map(mapping)
    d["reference_intensity_g_km"] = d["eea_motorisation"].map(intensity_lookup)
    d = d[d["eea_motorisation"].notna() & d["reference_intensity_g_km"].notna()].copy()
    d["matched_registrations"] = d["registrations"].fillna(0)
    d["matched_share_raw"] = d["registrations"] / d["total_registrations"]
    d["matched_coverage_pct"] = d.groupby(["geo", "year"])["matched_share_raw"].transform("sum") * 100
    d["normalised_share"] = d["registrations"] / d.groupby(["geo", "year"])["registrations"].transform("sum")
    d["counterfactual_contribution"] = d["normalised_share"] * d["reference_intensity_g_km"]
    summary = d.groupby(["geo", "year"], as_index=False).agg(
        total_registrations=("total_registrations", "first"),
        matched_registrations=("matched_registrations", "sum"),
        matched_coverage_pct=("matched_coverage_pct", "first"),
        counterfactual_mean_g_km=("counterfactual_contribution", "sum"),
    )
    summary["reference_intensity_year"] = reference_year
    summary["counterfactual_definition"] = f"Fixed {reference_year} WLTP intensity by matched powertrain; shares renormalised to matched categories"

    detail = d[["geo", "year", "powertrain", "eea_motorisation", "registrations", "total_registrations",
                "matched_coverage_pct", "normalised_share", "reference_intensity_g_km", "counterfactual_contribution"]].copy()
    return detail, summary.sort_values(["geo", "year"]).reset_index(drop=True)
