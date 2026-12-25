from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PROCESSED, TABLES, EEA_YEAR_FILES, EUROSTAT_WORKBOOK
from src.io import (
    load_eurostat_custom_workbook, load_eea_indicator,
)
from src.cleaning import (
    build_eurostat_market_shares, build_eurostat_fuel_family_shares,
    aggregate_eea_vehicle_file,
)
from src.analysis import overall_eea_means
from src.quality import audit_eea_file, eea_distribution_summary


def main() -> None:
    print("[1/5] Reading and validating the archived Eurostat workbook...")
    eurostat = load_eurostat_custom_workbook(EUROSTAT_WORKBOOK)
    source_eurostat = EUROSTAT_WORKBOOK.name
    eurostat.to_csv(PROCESSED / "eurostat_motor_energy_long.csv", index=False)
    eurostat_quality = pd.DataFrame([{
        "source_file": source_eurostat,
        "rows": int(len(eurostat)),
        "missing_geography_rows": int(eurostat["geo"].isna().sum()),
        "missing_registration_values": int(eurostat["registrations"].isna().sum()),
        "valid_geographies": int(eurostat["geo"].nunique(dropna=True)),
        "year_min": int(eurostat["year"].min()),
        "year_max": int(eurostat["year"].max()),
        "note": "Eurostat ':' and 'Special value' geography placeholders are retained as missing geo keys; no registrations are imputed.",
    }])
    eurostat_quality.to_csv(TABLES / "eurostat_source_quality.csv", index=False)
    build_eurostat_market_shares(eurostat).to_csv(PROCESSED / "eurostat_powertrain_market_shares.csv", index=False)
    build_eurostat_fuel_family_shares(eurostat).to_csv(PROCESSED / "eurostat_fuel_family_shares.csv", index=False)

    print("[2/5] Auditing and aggregating EEA raw files in chunks...")
    quality_frames, summary_frames, distribution_frames = [], [], []
    year_meta = []
    for year, path in EEA_YEAR_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required EEA source for {year} is missing: {path}")
        print(f"  {year}: {path.name}")
        quality = audit_eea_file(path, expected_year=year)
        profile = aggregate_eea_vehicle_file(path, year=year)
        distribution = eea_distribution_summary(path, expected_year=year)
        quality_frames.append(quality)
        summary_frames.append(profile)
        distribution_frames.append(distribution)
        year_meta.append({
            "year": year, "source_file": path.name,
            "records": int(quality.iloc[0]["records"]),
            "registrations_nonmissing": float(quality.iloc[0]["registrations_nonmissing"]),
        })

    quality_all = pd.concat(quality_frames, ignore_index=True)
    quality_all.to_csv(TABLES / "eea_source_quality.csv", index=False)
    quality_all[quality_all["year"].eq(2015)].to_csv(TABLES / "eea_2015_data_quality.csv", index=False)
    summary = pd.concat(summary_frames, ignore_index=True)
    summary = summary.sort_values(["Year", "Registrations"], ascending=[True, False])
    summary["measurement_protocol"] = summary.apply(
        lambda row: "WLTP" if row["WLTP_reg"] > 0 and row["NEDC_reg"] == 0
        else "NEDC" if row["NEDC_reg"] > 0 and row["WLTP_reg"] == 0
        else "NEDC and WLTP" if row["NEDC_reg"] > 0 and row["WLTP_reg"] > 0 else "Unavailable",
        axis=1,
    )
    summary["source_provenance"] = "Recomputed from the archived EEA vehicle-level raw file in this repository"
    summary.to_csv(PROCESSED / "eea_motorisation_summary.csv", index=False)
    additive = [
        "Rows", "Registrations", "NEDC_reg", "WLTP_reg", "NEDC_weighted", "WLTP_weighted",
        "Mass_reg", "Mass_weighted", "Power_reg", "Power_weighted",
        "Displacement_reg", "Displacement_weighted", "Mass_type_approval_reg",
        "Mass_type_approval_weighted",
    ]
    harmonised = summary.groupby(["Year", "Powertrain_Eurostat"], as_index=False)[additive].sum(min_count=1)
    harmonised["Motorisation_clean"] = harmonised["Powertrain_Eurostat"]
    for col, numerator, denominator in [
        ("NEDC_mean", "NEDC_weighted", "NEDC_reg"), ("WLTP_mean", "WLTP_weighted", "WLTP_reg"),
        ("Mass_mean", "Mass_weighted", "Mass_reg"), ("Power_mean", "Power_weighted", "Power_reg"),
        ("Displacement_mean", "Displacement_weighted", "Displacement_reg"),
        ("Mass_type_approval_mean", "Mass_type_approval_weighted", "Mass_type_approval_reg"),
    ]:
        harmonised[col] = harmonised[numerator] / harmonised[denominator].replace(0, float("nan"))
    harmonised["Share (%)"] = harmonised["Registrations"] / harmonised.groupby("Year")["Registrations"].transform("sum") * 100
    harmonised.to_csv(PROCESSED / "eea_harmonised_powertrain_summary.csv", index=False)
    pd.concat(distribution_frames, ignore_index=True).to_csv(TABLES / "eea_vehicle_distributions.csv", index=False)

    print("[3/5] Writing the official SDG series and source reconciliation...")
    indicator = load_eea_indicator()
    indicator.to_csv(PROCESSED / "eea_sdg_indicator_tidy.csv", index=False)
    means = overall_eea_means(summary)
    means.to_csv(TABLES / "eea_weighted_means_recovered.csv", index=False)
    eurostat_total = eurostat[
        eurostat["geo"].eq("France") & eurostat["motor_energy"].astype(str).str.casefold().eq("total")
    ][["year", "registrations"]].rename(columns={"registrations": "eurostat_total"})
    comparison = means.merge(eurostat_total, on="year", how="left")
    comparison["eea_minus_eurostat"] = comparison["registrations"] - comparison["eurostat_total"]
    comparison["eea_minus_eurostat_pct"] = comparison["eea_minus_eurostat"] / comparison["eurostat_total"] * 100
    comparison["coverage_note"] = "EEA final-status microdata versus Eurostat Total; source definitions/coverage may differ"
    comparison.to_csv(TABLES / "eea_eurostat_volume_comparison.csv", index=False)

    print("[4/5] Writing inventory metadata...")
    metadata = {
        "eurostat_source": source_eurostat,
        "eurostat_rows_tidy": int(len(eurostat)),
        "eurostat_geographies": int(eurostat["geo"].nunique(dropna=True)),
        "eurostat_missing_geography_rows": int(eurostat["geo"].isna().sum()),
        "eurostat_year_min": int(eurostat["year"].min()),
        "eurostat_year_max": int(eurostat["year"].max()),
        "eea_raw_files": year_meta,
        "eea_protocol_by_year": summary.groupby("Year")["measurement_protocol"].first().astype(str).to_dict(),
        "eea_2024_csv_note": "Quoted commas in the Type (T) field account for physical lines with 38 comma-separated fragments; RFC-style CSV parsing returns the declared 37 columns.",
        "cleaning_policy": "No raw source is altered and no source rows are dropped in preparation. Invalid weights/emissions are reported and excluded only from the relevant weighted statistic.",
    }
    (PROCESSED / "data_inventory.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[5/5] Preparation complete.")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
