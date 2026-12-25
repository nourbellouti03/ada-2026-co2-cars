from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PROCESSED, TABLES, FIGURES, EUROSTAT_WORKBOOK
from src.io import load_eurostat_custom_workbook, load_eea_indicator
from src.cleaning import build_eurostat_market_shares, build_eurostat_fuel_family_shares
from src.analysis import overall_eea_means, kitagawa_decomposition, fixed_intensity_mix_counterfactual
from src.figures import (
    plot_market_shares, plot_eea_indicator, plot_eea_2024_motorisation,
    plot_decomposition, plot_mix_counterfactual, plot_fuel_family_shares,
    plot_eea_vehicle_distribution,
)


def main() -> None:
    # Prefer prepared files; read the source files directly if this script is run first.
    eurostat_tidy = PROCESSED / "eurostat_motor_energy_long.csv"
    if eurostat_tidy.exists():
        eurostat = pd.read_csv(eurostat_tidy)
    else:
        from src.io import load_eurostat_custom_workbook
        eurostat = load_eurostat_custom_workbook(EUROSTAT_WORKBOOK)
    shares = build_eurostat_market_shares(eurostat)
    shares.to_csv(PROCESSED / "eurostat_powertrain_market_shares.csv", index=False)
    fuel_family = build_eurostat_fuel_family_shares(eurostat)
    fuel_family.to_csv(PROCESSED / "eurostat_fuel_family_shares.csv", index=False)

    fr = shares[shares["geo"].eq("France")].copy()
    eu27 = shares[shares["geo"].eq("European Union - 27 countries (from 2020)")].copy()
    fr.to_csv(TABLES / "france_powertrain_market_shares.csv", index=False)
    eu27.to_csv(TABLES / "eu27_powertrain_market_shares.csv", index=False)
    coverage = shares[["geo", "year", "total_registrations", "observed_leaf_sum", "coverage_pct", "unallocated_or_unreported", "unallocated_share_pct"]].drop_duplicates()
    coverage.to_csv(TABLES / "eurostat_powertrain_coverage.csv", index=False)

    indicator = load_eea_indicator()
    indicator.to_csv(PROCESSED / "eea_sdg_indicator_tidy.csv", index=False)
    indicator_fr = indicator[indicator["geo_label"].eq("France")].copy()
    indicator_eu = indicator[indicator["geo_label"].str.contains("European Union", case=False, na=False)].copy()
    indicator_fr.to_csv(TABLES / "eea_co2_indicator_france.csv", index=False)
    indicator_eu.to_csv(TABLES / "eea_co2_indicator_eu.csv", index=False)

    summary_path = PROCESSED / "eea_motorisation_summary.csv"
    eea_summary = pd.read_csv(summary_path)
    for col in ["Year", "Registrations", "NEDC_weighted", "NEDC_reg", "WLTP_weighted", "WLTP_reg", "NEDC_mean", "WLTP_mean", "Share (%)"]:
        if col in eea_summary:
            eea_summary[col] = pd.to_numeric(eea_summary[col], errors="coerce")
    eea_summary["Year"] = eea_summary["Year"].astype(int)
    harmonised_path = PROCESSED / "eea_harmonised_powertrain_summary.csv"
    if not harmonised_path.exists():
        raise FileNotFoundError("Run scripts/prepare_data.py to create the harmonised EEA powertrain summary")
    eea_harmonised = pd.read_csv(harmonised_path)
    eea_harmonised["Year"] = pd.to_numeric(eea_harmonised["Year"], errors="coerce").astype(int)
    means = overall_eea_means(eea_summary)
    means.to_csv(TABLES / "eea_weighted_means_recovered.csv", index=False)
    eea_summary.to_csv(TABLES / "eea_powertrain_characteristics.csv", index=False)
    eea_summary[eea_summary["Year"].eq(2024)].to_csv(TABLES / "eea_2024_motorisation_emissions.csv", index=False)
    distribution_path = TABLES / "eea_vehicle_distributions.csv"
    if distribution_path.exists():
        distributions = pd.read_csv(distribution_path)
        for variable in ["mass_kg", "power_kw", "displacement_cm3", "NEDC_CO2", "WLTP_CO2"]:
            plot_eea_vehicle_distribution(distributions, variable, f"eea_distribution_{variable}.png")

    # Short, protocol-consistent decomposition: both years use the NEDC protocol.
    detail, decomposition = kitagawa_decomposition(eea_harmonised, 2015, 2016, protocol="NEDC")
    detail.to_csv(TABLES / "kitagawa_2015_2016_detail.csv", index=False)
    decomposition.to_csv(TABLES / "kitagawa_2015_2016_summary.csv", index=False)

    # A separate, protocol-consistent market-mix counterfactual: fix all powertrain
    # intensities at their 2024 WLTP value and change only Eurostat market shares.
    mix_detail, mix_counterfactual = fixed_intensity_mix_counterfactual(
        fr, eea_summary, year0=2015, year1=2024, reference_year=2024
    )
    mix_detail.to_csv(TABLES / "fixed_2024_wltp_intensity_mix_detail.csv", index=False)
    mix_counterfactual.to_csv(TABLES / "fixed_2024_wltp_intensity_mix_counterfactual.csv", index=False)

    # Source-volume reconciliation. Never mix the series silently.
    eurostat_totals = eurostat[(eurostat["geo"].eq("France")) & eurostat["motor_energy"].str.casefold().eq("total")][["year", "registrations"]].rename(columns={"registrations": "eurostat_total"})
    comparison = means.merge(eurostat_totals, left_on="year", right_on="year", how="left")
    comparison["eea_minus_eurostat"] = comparison["registrations"] - comparison["eurostat_total"]
    comparison["eea_minus_eurostat_pct"] = comparison["eea_minus_eurostat"] / comparison["eurostat_total"] * 100
    comparison.to_csv(TABLES / "eea_eurostat_volume_comparison.csv", index=False)

    # Figures generated entirely from the project tables.
    plot_market_shares(shares, "France", "france_powertrain_market_shares.png")
    plot_fuel_family_shares(fuel_family, "France", "france_broad_fuel_family_shares.png")
    if not eu27.empty:
        plot_market_shares(shares, "European Union - 27 countries (from 2020)", "eu27_powertrain_market_shares.png")
        plot_fuel_family_shares(fuel_family, "European Union - 27 countries (from 2020)", "eu27_broad_fuel_family_shares.png")
    plot_eea_indicator(indicator)
    plot_eea_2024_motorisation(eea_summary)
    plot_decomposition(decomposition)
    plot_mix_counterfactual(mix_counterfactual)

    # A concise machine-readable summary for the paper drafting stage.
    fr_2024 = fr[fr["year"].eq(2024)].set_index("powertrain")
    fr_2015 = fr[fr["year"].eq(2015)].set_index("powertrain")
    key_series = ["Petrol - conventional", "Diesel - conventional", "Petrol - full hybrid", "Battery electric", "Petrol - plug-in hybrid"]
    market_change = []
    for key in key_series:
        market_change.append({
            "powertrain": key,
            "share_2015_pct": float(fr_2015.loc[key, "market_share_pct"]) if key in fr_2015.index else None,
            "share_2024_pct": float(fr_2024.loc[key, "market_share_pct"]) if key in fr_2024.index else None,
            "share_change_pp": float(fr_2024.loc[key, "market_share_pct"] - fr_2015.loc[key, "market_share_pct"]) if key in fr_2015.index and key in fr_2024.index else None,
        })
    research_summary = {
        "project_question": "Are lower average emissions of new passenger cars explained by vehicle-level efficiency gains or by a changing powertrain mix?",
        "main_market_structure_changes_france_2015_to_2024": market_change,
        "eea_average_emissions": means.to_dict(orient="records"),
        "protocol_warning": "2015/2016 detailed rows are NEDC; 2024 detailed rows are WLTP. Do not form a direct 2015-2024 emissions change from these values.",
        "valid_short_decomposition": decomposition.iloc[0].to_dict(),
        "fixed_2024_wltp_intensity_mix_counterfactual": mix_counterfactual.to_dict(orient="records"),
        "vehicle_level_models": "Run scripts/run_models.py for the separately organised vehicle-level modelling stage.",
        "evidence_limit": "Raw EEA vehicle-level data are reprocessed for 2015, 2016 and 2024. Protocol-consistent historical decompositions are restricted to years with the same emissions test procedure.",
    }
    (TABLES / "research_summary.json").write_text(json.dumps(research_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Analysis complete.")
    print("Key outputs:")
    for p in sorted(TABLES.glob("*.csv")):
        print(" -", p.relative_to(ROOT).as_posix())
    for p in sorted(FIGURES.glob("*.png")):
        print(" -", p.relative_to(ROOT).as_posix())
    print("\nKitagawa result:\n", decomposition.to_string(index=False))


if __name__ == "__main__":
    main()
