from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EEA_YEAR_FILES, PROCESSED, TABLES
from src.analysis import kitagawa_decomposition
from src.segmentation import load_segmentation_frame, choose_k, kmeans_kitagawa, kmeans_tno_kitagawa
from src.figures import plot_kmeans_selection, plot_decomposition, plot_tno_mix, plot_tno_decomposition, plot_tno_sensitivity, plot_two_lenses
from src.tno import run_tno_analysis, full_hybrid_sensitivity, add_relative_mix, METHODOLOGY_NOTE


def _combine(summary: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    d = summary.copy()
    d["Motorisation_clean"] = labels
    sum_cols = [c for c in d.columns if c.endswith(("_reg", "_weighted"))]
    grouped = d.groupby(["Year", "Motorisation_clean"], as_index=False)[sum_cols + ["Registrations", "Rows"]].sum()
    for protocol in ["NEDC", "WLTP"]:
        grouped[f"{protocol}_mean"] = grouped[f"{protocol}_weighted"] / grouped[f"{protocol}_reg"].replace(0, np.nan)
    return grouped


def classification_sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    records = []
    base = summary[summary["Year"].isin([2015, 2016])].copy()
    category_sets = {"primary_powertrain": base["Motorisation_clean"]}
    category_sets["fuel_family"] = base["Motorisation_clean"].map(
        lambda x: "Petrol family" if "petrol" in x.casefold() or x == "E85 - Flexfuel"
        else "Diesel family" if "diesel" in x.casefold()
        else "Electric / alternative" if x in {"Electric", "Hydrogen", "LPG", "Natural gas / biomethane"}
        else "Other / unknown"
    )
    category_sets["hybrid_status"] = base["Motorisation_clean"].map(
        lambda x: "Hybrid / plug-in" if "hybrid" in x.casefold() or "plug-in" in x.casefold() or "legacy" in x.casefold()
        else "Non-hybrid"
    )
    totals = base.groupby("Motorisation_clean")["NEDC_reg"].sum()
    rare = set(totals[totals / totals.sum() < 0.005].index)
    category_sets["rare_below_0_5pct_pooled"] = base["Motorisation_clean"].map(
        lambda x: "Other / rare" if x in rare else x
    )
    for label, cats in category_sets.items():
        grouped = _combine(base, cats)
        _, result = kitagawa_decomposition(grouped, 2015, 2016, protocol="NEDC")
        row = result.iloc[0].to_dict()
        row.update({
            "sensitivity": label,
            "mix_pct_of_total": row["mix_effect_g_km"] / row["total_change_g_km"] * 100,
            "within_pct_of_total": row["within_effect_g_km"] / row["total_change_g_km"] * 100,
            "categories_2015_2016": int(grouped["Motorisation_clean"].nunique()),
            "rare_categories_pooled": "; ".join(sorted(rare)),
        })
        records.append(row)
    return pd.DataFrame(records)


def weighting_and_outlier_sensitivity(path: Path, year: int, chunksize: int = 100_000) -> dict:
    """Compare registration-weighted, unweighted and IQR-screened CO2 means."""
    protocol = "WLTP" if year >= 2020 else "NEDC"
    emission_col = "Ewltp (g/km)" if protocol == "WLTP" else "Enedc (g/km)"
    arrays, weights = [], []
    for chunk in pd.read_csv(
        path, usecols=lambda c: c in {"Country", "MS", "Status", "r", emission_col},
        chunksize=chunksize, low_memory=False,
    ):
        country_col = "Country" if "Country" in chunk else "MS" if "MS" in chunk else None
        if country_col:
            chunk = chunk[chunk[country_col].astype(str).str.upper().eq("FR")]
        if "Status" in chunk:
            chunk = chunk[chunk["Status"].astype(str).str.upper().eq("F")]
        if chunk.empty:
            continue
        y = pd.to_numeric(chunk[emission_col], errors="coerce")
        w = pd.to_numeric(chunk["r"], errors="coerce")
        valid = y.ge(0) & w.gt(0)
        arrays.append(y[valid].to_numpy(dtype=float))
        weights.append(w[valid].to_numpy(dtype=float))
    if not arrays or sum(map(len, arrays)) == 0:
        raise ValueError(f"No valid {protocol} CO2 observations in {path}")
    values = np.concatenate(arrays)
    registration_weights = np.concatenate(weights)
    q1, q3 = np.quantile(values, [0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    retained = (values >= low) & (values <= high)
    total_weight = registration_weights.sum()
    return {
        "year": year, "protocol": protocol, "source_file": path.name,
        "valid_rows": int(len(values)), "valid_registrations": float(total_weight),
        "weighted_mean_all_g_km": float(np.average(values, weights=registration_weights)),
        "unweighted_mean_all_g_km": float(values.mean()),
        "iqr_q1_g_km": float(q1), "iqr_q3_g_km": float(q3),
        "iqr_lower_g_km": float(low), "iqr_upper_g_km": float(high),
        "iqr_flagged_rows": int((~retained).sum()),
        "iqr_flagged_row_pct": float((~retained).mean() * 100),
        "iqr_flagged_registration_pct": float(registration_weights[~retained].sum() / total_weight * 100),
        "weighted_mean_after_iqr_screen_g_km": float(np.average(values[retained], weights=registration_weights[retained])),
        "screening_policy": "IQR observations are flagged and excluded in this sensitivity scenario only; main estimates retain all valid rows",
    }


def tno_decomposition() -> pd.DataFrame:
    """2015/2016-2024 Kitagawa with TNO-converted NEDC values (main 2015-2024 result)."""
    results = run_tno_analysis()
    for name, table in results.items():
        table.to_csv(TABLES / f"tno_{name}.csv", index=False)
    (TABLES / "tno_methodology_note.md").write_text(METHODOLOGY_NOTE, encoding="utf-8")
    plot_tno_decomposition(results["kitagawa_summary"])
    plot_tno_sensitivity(results["kitagawa_summary"])
    print(results["validation_checks"][["check", "status"]].to_string(index=False))
    # Sensitivity: 2015/2016 full hybrids are recorded as petrol cars in the EEA files.
    hev = full_hybrid_sensitivity()
    hev["kitagawa_summary"].to_csv(TABLES / "tno_hev_reclassified_kitagawa_summary.csv", index=False)
    hev["kitagawa_by_motorisation"].to_csv(TABLES / "tno_hev_reclassified_kitagawa_by_motorisation.csv", index=False)
    hev["flagged_hybrids"].to_csv(TABLES / "tno_hev_flagged_vs_eurostat.csv", index=False)
    hev["coverage"].to_csv(TABLES / "tno_hev_reclassified_market_shares.csv", index=False)
    hev["powertrain_contributions"].to_csv(TABLES / "paper_powertrain_contributions_2015_2024.csv", index=False)
    plot_tno_mix(hev["coverage"])  # shares with the 2015/2016 full hybrids reclassified
    print(hev["flagged_hybrids"].to_string(index=False))
    return results["final_results_summary"]


def kmeans_segment_robustness(year0: int = 2015, year1: int = 2016) -> pd.DataFrame:
    """Kitagawa decomposition with k-means segments instead of powertrains."""
    frame = load_segmentation_frame({y: EEA_YEAR_FILES[y] for y in (year0, year1)})
    selection, elbow_k, silhouette_k = choose_k(frame)
    selection.to_csv(TABLES / "kmeans_k_selection.csv", index=False)
    plot_kmeans_selection(selection)
    by_k, details = kmeans_kitagawa(frame, selection["k"].tolist(), year0, year1)
    by_k["selected_by"] = by_k["k"].map(
        lambda k: "; ".join(n for n, v in [("elbow (main)", elbow_k), ("silhouette", silhouette_k)] if v == k))
    by_k.to_csv(TABLES / "kitagawa_kmeans_by_k.csv", index=False)
    for k in sorted({elbow_k, silhouette_k}):
        detail, summary_row, profile = details[k]
        detail.to_csv(TABLES / f"kitagawa_kmeans_k{k}_detail.csv", index=False)
        summary_row.to_csv(TABLES / f"kitagawa_kmeans_k{k}_summary.csv", index=False)
        profile.to_csv(TABLES / f"kmeans_k{k}_segment_profiles.csv", index=False)
    plot_decomposition(details[elbow_k][1], filename=f"kitagawa_kmeans_k{elbow_k}_2015_2016.png",
                       year0=year0, year1=year1, group_label="segment")

    # 2015-2024: same k, segments on mass and power, 2015 TNO-converted (3 scenarios), 2024 observed WLTP.
    tno_summary, tno_detail, tno_profile = kmeans_tno_kitagawa(elbow_k)
    tno_summary.to_csv(TABLES / "kitagawa_kmeans_tno_2015_2024_summary.csv", index=False)
    tno_detail.to_csv(TABLES / "kitagawa_kmeans_tno_2015_2024_detail.csv", index=False)
    tno_profile.to_csv(TABLES / "kmeans_tno_2015_2024_segment_profiles.csv", index=False)
    plot_decomposition(tno_summary[tno_summary["scenario"] == "central"],
                       filename=f"kitagawa_kmeans_k{elbow_k}_tno_2015_2024.png", year0=2015, year1=2024,
                       protocol="TNO-converted WLTP (central)", group_label="segment")
    print(tno_summary[["scenario", "total_change_g_km", "mix_effect_g_km", "within_effect_g_km"]].to_string(index=False))
    seg = add_relative_mix(tno_detail, "share_2015", "share_2024", "mean_2015", "mean_2024")
    # Effect of the move between segments, valued at each year's emissions.
    seg["shift_at_2015_means_g_km"] = (seg["share_2024"] - seg["share_2015"]) * seg["mean_2015"]
    seg["shift_at_2024_means_g_km"] = (seg["share_2024"] - seg["share_2015"]) * seg["mean_2024"]
    seg.to_csv(TABLES / "paper_segment_contributions_2015_2024.csv", index=False)
    plot_two_lenses(pd.read_csv(TABLES / "tno_kitagawa_summary.csv"), tno_summary,
                    pd.read_csv(TABLES / "tno_hev_reclassified_kitagawa_summary.csv"))
    return by_k


def main() -> None:
    summary_path = PROCESSED / "eea_harmonised_powertrain_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError("Run scripts/prepare_data.py first")
    summary = pd.read_csv(summary_path)
    classification_sensitivity(summary).to_csv(TABLES / "decomposition_classification_robustness.csv", index=False)
    results = [weighting_and_outlier_sensitivity(path, year) for year, path in EEA_YEAR_FILES.items()]
    pd.DataFrame(results).to_csv(TABLES / "eea_weighting_outlier_robustness.csv", index=False)
    tno = tno_decomposition()
    print(tno[["comparison", "scenario", "total_change_g_km", "mix_contribution_g_km", "within_contribution_g_km"]].to_string(index=False))
    by_k = kmeans_segment_robustness()
    print("Robustness analyses complete.")
    print(by_k[["k", "selected_by", "total_change_g_km", "mix_effect_g_km", "within_effect_g_km"]].to_string(index=False))
    print(pd.DataFrame(results)[["year", "protocol", "weighted_mean_all_g_km", "unweighted_mean_all_g_km", "weighted_mean_after_iqr_screen_g_km"]].to_string(index=False))


if __name__ == "__main__":
    main()
