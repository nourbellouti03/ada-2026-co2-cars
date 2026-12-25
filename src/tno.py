"""NEDC-to-WLTP approximation (TNO correction) and Kitagawa 2015/2016-2024.

2015-2016 NEDC values of petrol- and diesel-based cars are shifted to an
approximate WLTP scale with the TNO mass-based correction (three scenarios:
-20 %, central, +20 %); battery-electric and hydrogen cars keep their observed
values; 2024 uses observed WLTP values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cleaning import build_eurostat_market_shares, classify_eea_motorisation
from src.config import EEA_YEAR_FILES, EUROSTAT_WORKBOOK
from src.io import load_eurostat_custom_workbook

SCENARIOS = {"low_minus20pct": 0.8, "central": 1.0, "high_plus20pct": 1.2}
YEARS = (2015, 2016, 2024)
READ_COLUMNS = [
    "ID", "Country", "Status", "year", "Ft", "Fm", "r",
    "Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "Mk", "Cn", "ec (cm3)",
]


def motorisation_labels(frame: pd.DataFrame) -> pd.Series:
    """Combine HEV/PHEV by thermal fuel for a stable across-year classification."""
    raw = [classify_eea_motorisation(ft, fm) for ft, fm in zip(frame["Ft"], frame["Fm"])]
    mapping = {
        "Petrol": "Petrol - conventional",
        "Hybrid petrol": "Petrol - hybrid (HEV/PHEV)",
        "Plug-in hybrid petrol": "Petrol - hybrid (HEV/PHEV)",
        "Legacy petrol-electric": "Petrol - hybrid (HEV/PHEV)",
        "Diesel": "Diesel - conventional",
        "Hybrid diesel": "Diesel - hybrid (HEV/PHEV)",
        "Plug-in hybrid diesel": "Diesel - hybrid (HEV/PHEV)",
        "Legacy diesel-electric": "Diesel - hybrid (HEV/PHEV)",
        "Electric": "Battery electric",
        "Hydrogen": "Hydrogen / fuel cell",
        "LPG": "LPG",
        "E85 - Flexfuel": "E85",
        "E85 - Hybrid": "E85",
        "Natural gas / biomethane": "Natural gas / biomethane",
        "Other": "Other / unclassified",
    }
    return pd.Series(raw, index=frame.index).map(mapping).fillna("Other / unclassified")


def load_year(year: int) -> pd.DataFrame:
    """Load selected columns using chunks, including the large 2024 source."""
    path = EEA_YEAR_FILES[year]
    pieces = []
    for chunk in pd.read_csv(path, usecols=lambda name: name in READ_COLUMNS,
                             chunksize=150_000, low_memory=False):
        country_col = "Country" if "Country" in chunk else "MS"
        chunk = chunk[
            chunk[country_col].astype("string").str.strip().str.upper().eq("FR")
            & chunk["Status"].astype("string").str.strip().str.upper().eq("F")
        ].copy()
        if chunk.empty:
            continue
        for col in ["r", "year", "Enedc (g/km)", "Ewltp (g/km)", "m (kg)"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        chunk["Ft"] = chunk["Ft"].astype("string").str.strip().str.lower()
        chunk["Fm"] = chunk["Fm"].astype("string").str.strip().str.upper()
        chunk["source_file"] = path.name
        chunk["motorisation"] = motorisation_labels(chunk)
        pieces.append(chunk)
    if not pieces:
        raise ValueError(f"No French final-status rows found for {year}: {path}")
    data = pd.concat(pieces, ignore_index=True)
    if set(data["year"].dropna().astype(int).unique()) != {year}:
        raise ValueError(f"Unexpected year values in {path}")
    return data


def estimate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Append scenario estimates; never replace the original NEDC observations."""
    d = frame.copy()
    fuel = d["motorisation"]
    petrol_proxy = fuel.isin([
        "Petrol - conventional", "Petrol - hybrid (HEV/PHEV)",
        "LPG", "E85", "Natural gas / biomethane",
    ])
    diesel_proxy = fuel.isin(["Diesel - conventional", "Diesel - hybrid (HEV/PHEV)"])
    direct_observed = fuel.isin(["Battery electric", "Hydrogen / fuel cell"])
    correction = pd.Series(np.nan, index=d.index, dtype=float)
    correction.loc[petrol_proxy] = 15.8 + 0.0064 * d.loc[petrol_proxy, "m (kg)"]
    correction.loc[diesel_proxy] = 1.20 + 0.0176 * d.loc[diesel_proxy, "m (kg)"]
    usable_nedc = d["Enedc (g/km)"].ge(0)
    converted = (petrol_proxy | diesel_proxy) & usable_nedc & d["m (kg)"].gt(0)
    direct = direct_observed & usable_nedc
    for name, factor in SCENARIOS.items():
        values = pd.Series(np.nan, index=d.index, dtype=float)
        values.loc[converted] = d.loc[converted, "Enedc (g/km)"] + factor * correction.loc[converted]
        # Observed zeros are valid; missing NEDC values remain missing.
        values.loc[direct] = d.loc[direct, "Enedc (g/km)"]
        d[f"WLTP_est_{name}_g_km"] = values
    d["conversion_rule"] = np.select(
        [petrol_proxy, diesel_proxy, direct_observed],
        ["Petrol correction proxy", "Diesel correction proxy", "Observed NEDC tailpipe value"],
        default="Not covered by this approximation",
    )
    return d


def prepare_2024(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    observed = d["Ewltp (g/km)"].where(d["Ewltp (g/km)"].ge(0))
    for name in SCENARIOS:
        d[f"WLTP_est_{name}_g_km"] = observed
    d["conversion_rule"] = "Observed 2024 WLTP"
    return d


def summarize(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    rows = []
    for category, group in frame.groupby("motorisation", dropna=False, sort=True):
        weight = group["r"].where(group["r"].ge(0), 0).fillna(0)
        row = {"year": year, "motorisation": category, "rows": len(group),
               "registrations_all": float(weight.sum())}
        for name in SCENARIOS:
            col = f"WLTP_est_{name}_g_km"
            valid = group[col].notna() & weight.gt(0)
            covered = float(weight[valid].sum())
            row[f"registrations_with_value_{name}"] = covered
            row[f"coverage_within_category_pct_{name}"] = (
                covered / row["registrations_all"] * 100 if row["registrations_all"] else np.nan
            )
            row[f"mean_g_km_{name}"] = (
                float(np.average(group.loc[valid, col], weights=weight[valid])) if covered else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def make_decomposition(means: pd.DataFrame, coverage: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Symmetric Kitagawa decomposition on categories with data in both years."""
    details, summaries = [], []
    for base_year in (2015, 2016):
        for scenario in SCENARIOS:
            value_col = f"mean_g_km_{scenario}"
            reg_col = f"registrations_with_value_{scenario}"
            wide_mean = means.pivot(index="motorisation", columns="year", values=value_col)
            wide_reg = means.pivot(index="motorisation", columns="year", values=reg_col)
            common = wide_mean.reindex(columns=[base_year, 2024]).notna().all(axis=1)
            common &= wide_reg.reindex(columns=[base_year, 2024]).gt(0).all(axis=1)
            categories = list(wide_mean.index[common])
            if not categories:
                raise ValueError(f"No common motorisation categories for {base_year}-2024")
            n0, n1 = wide_reg.loc[categories, base_year], wide_reg.loc[categories, 2024]
            s0, s1 = n0 / n0.sum(), n1 / n1.sum()
            m0, m1 = wide_mean.loc[categories, base_year], wide_mean.loc[categories, 2024]
            mix = (s1 - s0) * (m1 + m0) / 2
            within = (m1 - m0) * (s1 + s0) / 2
            total0, total1 = float((s0 * m0).sum()), float((s1 * m1).sum())
            change = total1 - total0
            for category in categories:
                details.append({
                    "comparison": f"{base_year}-2024", "scenario": scenario,
                    "motorisation": category,
                    f"share_{base_year}_common_pct": float(s0[category] * 100),
                    "share_2024_common_pct": float(s1[category] * 100),
                    f"mean_{base_year}_g_km": float(m0[category]),
                    "mean_2024_g_km": float(m1[category]),
                    "mix_contribution_g_km": float(mix[category]),
                    "within_contribution_g_km": float(within[category]),
                    "mix_contribution_pct_total_change": float(mix[category] / change * 100) if change else np.nan,
                    "within_contribution_pct_total_change": float(within[category] / change * 100) if change else np.nan,
                })
            cov_idx = coverage.set_index(["year", "motorisation"])
            def support_coverage(year: int) -> tuple[float, float, float]:
                part = cov_idx.loc[[(year, category) for category in categories]]
                observed = float(part[reg_col].sum())
                within_classes = float(part["registrations_all"].sum())
                all_year = float(coverage.loc[coverage.year.eq(year), "registrations_all"].sum())
                return observed, observed / all_year * 100, observed / within_classes * 100
            cov0, share0, inner0 = support_coverage(base_year)
            cov1, share1, inner1 = support_coverage(2024)
            mix_total, within_total = float(mix.sum()), float(within.sum())
            summaries.append({
                "comparison": f"{base_year}-2024", "scenario": scenario,
                "base_year": base_year,
                "common_motorisations": "; ".join(categories), "common_support_count": len(categories),
                "mean_base_year_g_km": total0, "mean_2024_g_km": total1,
                "total_change_g_km": change,
                "mix_contribution_g_km": mix_total, "within_contribution_g_km": within_total,
                "mix_contribution_pct_total_change": mix_total / change * 100 if change else np.nan,
                "within_contribution_pct_total_change": within_total / change * 100 if change else np.nan,
                f"common_support_registrations_{base_year}": cov0,
                f"common_support_share_of_all_registrations_{base_year}_pct": share0,
                f"common_support_coverage_within_categories_{base_year}_pct": inner0,
                "common_support_registrations_2024": cov1,
                "common_support_share_of_all_registrations_2024_pct": share1,
                "common_support_coverage_within_categories_2024_pct": inner1,
            })
    return pd.DataFrame(summaries), pd.DataFrame(details)


def eurostat_crosscheck(eea_shares: pd.DataFrame) -> pd.DataFrame:
    long = load_eurostat_custom_workbook(EUROSTAT_WORKBOOK)
    leaf = build_eurostat_market_shares(long)
    leaf = leaf[(leaf.geo == "France") & leaf.year.isin(YEARS)].copy()
    mapping = {
        "Petrol - conventional": "Petrol - conventional",
        "Petrol - full hybrid": "Petrol - hybrid (HEV/PHEV)",
        "Petrol - plug-in hybrid": "Petrol - hybrid (HEV/PHEV)",
        "Diesel - conventional": "Diesel - conventional",
        "Diesel - full hybrid": "Diesel - hybrid (HEV/PHEV)",
        "Diesel - plug-in hybrid": "Diesel - hybrid (HEV/PHEV)",
        "Battery electric": "Battery electric",
        "Hydrogen / fuel cell": "Hydrogen / fuel cell",
        "LPG": "LPG",
        "Other renewable fuels": "E85",
        "Natural gas": "Natural gas / biomethane",
        "Other reported energy": "Other / unclassified",
    }
    leaf["motorisation"] = leaf["powertrain"].map(mapping)
    euro = leaf.groupby(["year", "motorisation"], as_index=False).agg(
        eurostat_registrations=("registrations", lambda values: values.sum(min_count=1)),
        eurostat_share_pct=("market_share_pct", lambda values: values.sum(min_count=1)),
        eurostat_coverage_pct=("coverage_pct", "first"),
    )
    out = eea_shares.merge(euro, on=["year", "motorisation"], how="outer")
    out["share_difference_eea_minus_eurostat_pp"] = out.eea_share_pct - out.eurostat_share_pct
    return out.sort_values(["year", "motorisation"]).reset_index(drop=True)


EXPECTED = {
    "Petrol - conventional", "Petrol - hybrid (HEV/PHEV)",
    "Diesel - conventional", "Diesel - hybrid (HEV/PHEV)",
    "Battery electric", "Hydrogen / fuel cell", "LPG", "E85",
    "Natural gas / biomethane",
}
SCENARIO_NAMES = list(SCENARIOS)


def validate_tno(means, coverage, summary, detail, vehicles) -> pd.DataFrame:
    """Targeted checks of the TNO results; raises AssertionError on any failure."""
    checks = []

    def check(name, passed, observed, expected):
        checks.append({"check": name, "status": "PASS" if passed else "FAIL",
                       "observed": str(observed), "expected": str(expected)})
        if not passed:
            raise AssertionError(f"{name}: observed {observed}; expected {expected}")

    catsets = {int(y): set(g.motorisation) for y, g in means.groupby("year")}
    check("Same nine categories in 2015, 2016 and 2024",
          all(catsets.get(y) == EXPECTED for y in [2015, 2016, 2024]),
          {y: sorted(c) for y, c in catsets.items()}, sorted(EXPECTED))
    totals = means.groupby("year").registrations_all.sum()
    wanted = {2015: 2010922, 2016: 2167061, 2024: 1820622}
    check("EEA registration denominators",
          all(np.isclose(totals.loc[y], v, atol=.5) for y, v in wanted.items()),
          totals.to_dict(), wanted)
    share_sums = coverage.groupby("year").eea_share_pct.sum()
    check("EEA shares sum to 100 percent", np.allclose(share_sums, 100, atol=1e-9),
          share_sums.to_dict(), "100 percent per year")
    covcols = [f"coverage_within_category_pct_{s}" for s in SCENARIO_NAMES]
    check("All nine categories have complete registration-weighted outcomes",
          np.allclose(means[covcols], 100, atol=1e-9),
          float(means[covcols].min().min()), "100 percent")
    check("All 2015/2016 EEA rows retained",
          len(vehicles) == 58455 and vehicles.groupby("year").size().to_dict() == {2015: 28051, 2016: 30404},
          vehicles.groupby("year").size().to_dict(), "2015: 28051; 2016: 30404")
    check("NEDC, mass and registrations usable",
          vehicles[["Enedc (g/km)", "m (kg)", "r"]].notna().all().all()
          and vehicles["m (kg)"].gt(0).all() and vehicles["r"].gt(0).all(),
          int(vehicles[["Enedc (g/km)", "m (kg)", "r"]].isna().any(axis=1).sum()),
          "no missing values; mass and r positive")

    converted = vehicles[vehicles.conversion_rule.isin(
        ["Petrol correction proxy", "Diesel correction proxy"])]
    diesel = converted.motorisation.str.startswith("Diesel")
    correction = np.where(diesel, 1.20 + .0176 * converted["m (kg)"],
                          15.8 + .0064 * converted["m (kg)"])
    errors = {}
    for scenario, factor in zip(SCENARIO_NAMES, [.8, 1., 1.2]):
        actual = converted[f"WLTP_est_{scenario}_g_km"].to_numpy()
        expected = converted["Enedc (g/km)"].to_numpy() + factor * correction
        errors[scenario] = float(np.max(np.abs(actual - expected)))
    ordered = (
        vehicles["WLTP_est_low_minus20pct_g_km"].le(vehicles["WLTP_est_central_g_km"]).all()
        and vehicles["WLTP_est_central_g_km"].le(vehicles["WLTP_est_high_plus20pct_g_km"]).all()
    )
    check("TNO formula and ordered scenarios", max(errors.values()) < 1e-10 and ordered,
          f"formula errors={errors}; ordered={ordered}", "error < 1e-10; low <= central <= high")
    direct = vehicles.conversion_rule.eq("Observed NEDC tailpipe value")
    check("EV/hydrogen direct emissions retained",
          vehicles.loc[direct, "WLTP_est_low_minus20pct_g_km"].eq(
              vehicles.loc[direct, "Enedc (g/km)"]).all()
          and vehicles.loc[direct, "WLTP_est_high_plus20pct_g_km"].eq(
              vehicles.loc[direct, "Enedc (g/km)"]).all(),
          "observed source values unchanged; no missing estimates imputed", "unchanged")
    proxy_rules = {
        "Petrol - conventional": "Petrol correction proxy",
        "Petrol - hybrid (HEV/PHEV)": "Petrol correction proxy",
        "Diesel - conventional": "Diesel correction proxy",
        "Diesel - hybrid (HEV/PHEV)": "Diesel correction proxy",
        "LPG": "Petrol correction proxy",
        "E85": "Petrol correction proxy",
        "Natural gas / biomethane": "Petrol correction proxy",
    }
    proxy_mapping_ok = all(
        vehicles.loc[vehicles.motorisation.eq(category), "conversion_rule"].eq(rule).all()
        for category, rule in proxy_rules.items()
    )
    check("HEV/PHEV thermal-fuel and alternative-fuel proxy assignments",
          proxy_mapping_ok,
          vehicles.groupby(["motorisation", "conversion_rule"]).size().to_dict(),
          proxy_rules)

    iderr, detailerr, shareerr = [], [], []
    for _, row in summary.iterrows():
        d = detail[(detail.comparison == row.comparison) & (detail.scenario == row.scenario)]
        base = int(row.base_year)
        shareerr += [abs(d[f"share_{base}_common_pct"].sum() - 100),
                     abs(d.share_2024_common_pct.sum() - 100)]
        iderr.append(abs(row.total_change_g_km - row.mix_contribution_g_km
                         - row.within_contribution_g_km))
        detailerr += [abs(d.mix_contribution_g_km.sum() - row.mix_contribution_g_km),
                      abs(d.within_contribution_g_km.sum() - row.within_contribution_g_km)]
    maxima = (max(iderr), max(detailerr), max(shareerr))
    check("Kitagawa identities, category contributions and denominators",
          max(maxima) < 1e-9, maxima, "all errors < 1e-9")

    # Independently re-aggregate the 2024 source in chunks and compare the
    # observed WLTP means and registration weights used by the analysis.
    raw_path = EEA_YEAR_FILES[2024]
    source_2024 = {}
    label_map = {
        "Petrol": "Petrol - conventional",
        "Hybrid petrol": "Petrol - hybrid (HEV/PHEV)",
        "Plug-in hybrid petrol": "Petrol - hybrid (HEV/PHEV)",
        "Legacy petrol-electric": "Petrol - hybrid (HEV/PHEV)",
        "Diesel": "Diesel - conventional",
        "Hybrid diesel": "Diesel - hybrid (HEV/PHEV)",
        "Plug-in hybrid diesel": "Diesel - hybrid (HEV/PHEV)",
        "Legacy diesel-electric": "Diesel - hybrid (HEV/PHEV)",
        "Electric": "Battery electric",
        "Hydrogen": "Hydrogen / fuel cell",
        "LPG": "LPG",
        "E85 - Flexfuel": "E85",
        "E85 - Hybrid": "E85",
        "Natural gas / biomethane": "Natural gas / biomethane",
        "Other": "Other / unclassified",
    }
    selected = {"Country", "Status", "year", "Ft", "Fm", "r", "Ewltp (g/km)"}
    for chunk in pd.read_csv(raw_path, usecols=lambda c: c in selected,
                             chunksize=150_000, low_memory=False):
        chunk = chunk[
            chunk.Country.astype("string").str.upper().eq("FR")
            & chunk.Status.astype("string").str.upper().eq("F")
        ].copy()
        chunk["r"] = pd.to_numeric(chunk["r"], errors="coerce")
        chunk["Ewltp (g/km)"] = pd.to_numeric(chunk["Ewltp (g/km)"], errors="coerce")
        labels = [
            label_map.get(classify_eea_motorisation(ft, fm), "Other / unclassified")
            for ft, fm in zip(chunk.Ft.astype(str), chunk.Fm.astype(str))
        ]
        chunk["motorisation"] = labels
        for cat, group in chunk.groupby("motorisation"):
            weight = group.r.where(group.r.ge(0), 0).fillna(0)
            valid = group["Ewltp (g/km)"].ge(0) & weight.gt(0)
            item = source_2024.setdefault(cat, {"rows": 0, "registrations": 0.0,
                                                "valid_registrations": 0.0, "weighted_sum": 0.0})
            item["rows"] += len(group)
            item["registrations"] += float(weight.sum())
            item["valid_registrations"] += float(weight[valid].sum())
            item["weighted_sum"] += float((group.loc[valid, "Ewltp (g/km)"] * weight[valid]).sum())
    result_2024 = means[means.year.eq(2024)].set_index("motorisation")
    source_category_match = set(source_2024) == set(result_2024.index)
    source_error = 0.0
    for cat, values in source_2024.items():
        if cat not in result_2024.index:
            continue
        observed_mean = values["weighted_sum"] / values["valid_registrations"]
        source_error = max(source_error, abs(
            observed_mean - result_2024.loc[cat, "mean_g_km_central"]
        ))
        source_error = max(source_error, abs(
            values["registrations"] - result_2024.loc[cat, "registrations_all"]
        ))
    check("2024 observed WLTP means and weights match the raw EEA CSV",
          source_category_match and source_error < 1e-9,
          f"category match={source_category_match}; max absolute discrepancy={source_error:.3g}",
          "same categories; mean/weight discrepancy < 1e-9")
    return pd.DataFrame(checks)


def final_tables(means, summary) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reader-friendly results by comparison/scenario and means by powertrain."""
    columns = [
        "comparison", "scenario", "base_year", "mean_base_year_g_km", "mean_2024_g_km",
        "total_change_g_km", "mix_contribution_g_km", "within_contribution_g_km",
        "mix_contribution_pct_total_change", "within_contribution_pct_total_change",
        "common_support_count",
    ]
    rows = []
    for _, r in summary.iterrows():
        base = int(r.base_year)
        rows.append({**{col: r[col] for col in columns},
                     "common_support_registrations_base_year": r[f"common_support_registrations_{base}"],
                     "common_support_share_of_all_registrations_base_year_pct":
                         r[f"common_support_share_of_all_registrations_{base}_pct"],
                     "common_support_coverage_within_categories_base_year_pct":
                         r[f"common_support_coverage_within_categories_{base}_pct"],
                     "common_support_registrations_2024": r.common_support_registrations_2024,
                     "common_support_share_of_all_registrations_2024_pct":
                         r.common_support_share_of_all_registrations_2024_pct,
                     "common_support_coverage_within_categories_2024_pct":
                         r.common_support_coverage_within_categories_2024_pct})
    results = pd.DataFrame(rows)
    rows = []
    for _, r in means.iterrows():
        for scenario in SCENARIO_NAMES:
            rows.append({
                "year": int(r.year), "motorisation": r.motorisation, "scenario": scenario,
                "mean_g_km": r[f"mean_g_km_{scenario}"],
                "registrations_all": r.registrations_all,
                "registrations_with_value": r[f"registrations_with_value_{scenario}"],
                "measurement_coverage_pct": r[f"coverage_within_category_pct_{scenario}"],
                "interpretation": "Observed WLTP" if r.year == 2024 else "Estimated WLTP",
            })
    return results, pd.DataFrame(rows)


def run_tno_analysis() -> dict[str, pd.DataFrame]:
    """TNO scenario means, coverage, Kitagawa 2015/2016-2024 and checks (in memory)."""
    summaries, estimates, shares = [], [], []
    for year in YEARS:
        raw = load_year(year)
        data = estimate_rows(raw) if year < 2024 else prepare_2024(raw)
        summaries.append(summarize(data, year))
        weight = data["r"].where(data["r"].ge(0), 0).fillna(0)
        total = float(weight.sum())
        share = data.assign(registrations=weight).groupby("motorisation", as_index=False).agg(
            registrations_all=("registrations", "sum")
        )
        share["year"] = year
        share["eea_share_pct"] = share.registrations_all / total * 100 if total else np.nan
        shares.append(share)
        if year < 2024:
            estimates.append(data)

    means = pd.concat(summaries, ignore_index=True)
    coverage = pd.concat(shares, ignore_index=True)
    availability = means[["year", "motorisation", *[
        f"registrations_with_value_{scenario}" for scenario in SCENARIOS
    ]]]
    coverage = coverage.merge(availability, on=["year", "motorisation"], how="left")
    decomp_summary, decomp_detail = make_decomposition(means, coverage)
    vehicles = pd.concat(estimates, ignore_index=True)
    checks = validate_tno(means, coverage, decomp_summary, decomp_detail, vehicles)
    results, final_means = final_tables(means, decomp_summary)
    return {
        "motorisation_scenario_means": means,
        "coverage_and_eea_market_shares": coverage,
        "kitagawa_summary": decomp_summary,
        "kitagawa_by_motorisation": decomp_detail,
        "eurostat_market_share_crosscheck": eurostat_crosscheck(coverage),
        "validation_checks": checks,
        "final_results_summary": results,
        "final_motorisation_means": final_means,
    }


METHODOLOGY_NOTE = """# Methodology note: approximate NEDC-WLTP decomposition

## Sources and scope
Weights come from the final-status French EEA files for 2015, 2016 and 2024.
2024 emissions are observed WLTP values. The local Eurostat workbook is a
secondary check on market shares; its weights do not replace the EEA weights.
No data were downloaded.

## Formulas and scenarios
Following TNO 2021 R11642, Appendix B, the petrol estimate is
NEDC + 15.8 + 0.0064 x mass (kg), and the diesel estimate is
NEDC + 1.20 + 0.0176 x mass (kg). The low scenario reduces the whole
correction by 20 %, the high scenario increases it by 20 %. These are
sensitivity assumptions, not confidence intervals.

HEVs and PHEVs use the proxy of their thermal fuel. LPG, E85 and natural gas
use the petrol proxy. HEV/PHEV groups are then pooled by thermal fuel to
compare years. Battery-electric and hydrogen cars keep their observed direct
NEDC emissions in 2015/2016; in 2024 their observed WLTP values are kept.
Missing values stay missing. Weighted measurement coverage is 100 % in all
nine harmonised categories.

## Weighting and Kitagawa
Means and shares are weighted by EEA registrations r. The nine categories
cover the final EEA denominators of 2,010,922 (2015), 2,167,061 (2016) and
1,820,622 (2024). The symmetric formula is:
mix = sum[(s2024 - sbase)(m2024 + mbase)/2];
within = sum[(m2024 - mbase)(s2024 + sbase)/2].
The sum equals the change in the weighted mean. Percentages express each
effect relative to the total change; they can exceed 100 % when one effect
offsets the other.

## Reclassification of full hybrids (2015/2016)
In the 2015 and 2016 EEA files only plug-in hybrids carry a hybrid fuel label.
Full (non plug-in) hybrids are recorded as petrol and therefore fall into
"Petrol - conventional", whereas in 2024 they are identified by fuel mode "H".
A heuristic flags them: petrol cars that are Toyota with a hybrid engine size
(1497, 1798, 2487, 2493 or 2494 cm3), any Lexus, or a commercial name
containing "HYBRID". Flagged cars are moved to "Petrol - hybrid (HEV/PHEV)".
The flagged registrations (37,652 in 2015, 47,202 in 2016) are close to
Eurostat's counts of petrol full hybrids (35,950 and 46,301); see
tno_hev_flagged_vs_eurostat.csv. The decomposition with this reclassification
is the corrected version used for the paper tables (paper_*_2015_2024.csv,
tno_hev_reclassified_*.csv); the decomposition with the raw EEA labels
(tno_kitagawa_*.csv) is the uncorrected version.

## Limitations
TNO estimates a relation for an average European fleet based on 2020 EEA
data. Transferring it to the 2015/2016 French fleet assumes that fleet and
technology differences do not change the corrections. No coefficient specific
to hybrids, LPG, E85 or natural gas is estimated. Pooling HEV/PHEV hides their
separate trends. The hybrid reclassification is a heuristic based on make,
name and engine size. The Eurostat check shows notable gaps for some
alternative fuels: it does not validate the EEA shares category by category.
2015/2016 results are estimates, not observed WLTP measurements.

Reference: TNO (2021), Trends in energy efficiency of conventional petrol and
diesel passenger cars, report 2021 R11642, Appendix B:
https://publications.tno.nl/publication/34638622/ICZ1Tq/TNO-2021-R11642.pdf
"""


# ---------------------------------------------------------------------------
# Sensitivity: full hybrids recorded as ordinary petrol cars in 2015/2016.
#
# In the 2015 and 2016 EEA files, only plug-in hybrids carry a hybrid fuel label
# ("petrol-electric"). Full (non plug-in) hybrids such as the Toyota Yaris Hybrid
# are recorded with Ft = "petrol", so they fall into "Petrol - conventional",
# while in 2024 they are identified by the fuel mode "H". This rule flags them
# from the make, the commercial name and the engine size of the hybrid systems
# sold at the time (Toyota 1.5/1.8/2.5 l hybrid engines, Lexus, and models with
# "HYBRID" in their name). It is a heuristic, checked against Eurostat's count
# of petrol full hybrids, and is used only as a sensitivity analysis.
TOYOTA_HYBRID_ENGINES_CM3 = {1497, 1798, 2487, 2493, 2494}


def flag_unlabelled_full_hybrids(frame: pd.DataFrame) -> pd.Series:
    make = frame["Mk"].astype("string").str.upper().fillna("")
    name = frame["Cn"].astype("string").str.upper().fillna("")
    engine = pd.to_numeric(frame["ec (cm3)"], errors="coerce")
    petrol = frame["motorisation"].eq("Petrol - conventional")
    toyota_hybrid = make.str.contains("TOYOTA") & engine.isin(TOYOTA_HYBRID_ENGINES_CM3)
    lexus = make.str.contains("LEXUS")
    named = name.str.contains("HYBRID")
    return (petrol & (toyota_hybrid | lexus | named)).fillna(False).astype(bool)


def add_relative_mix(detail: pd.DataFrame, share0: str, share1: str, mean0: str, mean1: str) -> pd.DataFrame:
    """Add each group's mix contribution measured against the average car.

    The raw Kitagawa term (s1 - s0) * (m0 + m1) / 2 is only meaningful summed over
    groups: a zero-emission group always gets 0, however much it grows. Because
    share changes sum to zero, the overall mean can be subtracted from each group
    mean without changing the total mix effect. Shares are fractions.
    """
    d = detail.copy()
    d["average_car_g_km"] = d.groupby("scenario")[mean0].transform("size") * 0.0
    for _, idx in d.groupby("scenario").groups.items():
        g = d.loc[idx]
        average = ((g[share0] * g[mean0]).sum() + (g[share1] * g[mean1]).sum()) / 2
        d.loc[idx, "average_car_g_km"] = average
        d.loc[idx, "mix_relative_to_average_g_km"] = (
            (g[share1] - g[share0]) * ((g[mean0] + g[mean1]) / 2 - average))
    return d


def full_hybrid_sensitivity() -> dict[str, pd.DataFrame]:
    """Kitagawa 2015/2016-2024 after moving flagged 2015/2016 full hybrids to the hybrid group."""
    summaries, shares, flagged_rows = [], [], []
    for year in YEARS:
        raw = load_year(year)
        if year < 2024:
            flag = flag_unlabelled_full_hybrids(raw)
            weight = raw["r"].where(raw["r"].ge(0), 0).fillna(0)
            flagged_rows.append({
                "year": year, "flagged_rows": int(flag.sum()),
                "flagged_registrations": float(weight[flag].sum()),
                "flagged_share_pct": float(weight[flag].sum() / weight.sum() * 100),
                "flagged_mean_nedc_g_km": float(np.average(raw.loc[flag, "Enedc (g/km)"], weights=weight[flag])),
            })
            raw.loc[flag, "motorisation"] = "Petrol - hybrid (HEV/PHEV)"
            data = estimate_rows(raw)
        else:
            data = prepare_2024(raw)
        summaries.append(summarize(data, year))
        weight = data["r"].where(data["r"].ge(0), 0).fillna(0)
        share = data.assign(registrations=weight).groupby("motorisation", as_index=False).agg(
            registrations_all=("registrations", "sum"))
        share["year"] = year
        shares.append(share)
    means = pd.concat(summaries, ignore_index=True)
    coverage = pd.concat(shares, ignore_index=True)
    coverage["eea_share_pct"] = (coverage["registrations_all"]
                                 / coverage.groupby("year")["registrations_all"].transform("sum") * 100)
    availability = means[["year", "motorisation", *[f"registrations_with_value_{s}" for s in SCENARIOS]]]
    coverage = coverage.merge(availability, on=["year", "motorisation"], how="left")
    summary, detail = make_decomposition(means, coverage)
    flagged = pd.DataFrame(flagged_rows)
    # Eurostat benchmark: petrol full hybrids (excluding plug-ins), France.
    long = load_eurostat_custom_workbook(EUROSTAT_WORKBOOK)
    fr = long[long["geo"].eq("France")]
    hev = fr[fr["motor_energy"].str.contains("Hybrid electric-petrol", case=False, na=False)
             & ~fr["motor_energy"].str.contains("plug", case=False, na=False)]
    total = fr[fr["motor_energy"].str.strip().str.lower().eq("total")]
    for col, src in [("eurostat_petrol_full_hybrids", hev), ("eurostat_total", total)]:
        flagged[col] = flagged["year"].map(src.groupby("year")["registrations"].sum())
    flagged["eurostat_full_hybrid_share_pct"] = flagged["eurostat_petrol_full_hybrids"] / flagged["eurostat_total"] * 100
    main = detail[detail["comparison"].eq("2015-2024")].copy()
    main["share_2015"] = main["share_2015_common_pct"] / 100
    main["share_2024"] = main["share_2024_common_pct"] / 100
    main = add_relative_mix(main, "share_2015", "share_2024", "mean_2015_g_km", "mean_2024_g_km")
    main = main[["scenario", "motorisation", "share_2015", "share_2024", "mean_2015_g_km", "mean_2024_g_km",
                 "average_car_g_km", "mix_relative_to_average_g_km", "within_contribution_g_km"]]
    return {"kitagawa_summary": summary, "kitagawa_by_motorisation": detail, "flagged_hybrids": flagged,
            "coverage": coverage, "powertrain_contributions": main}
