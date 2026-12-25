from __future__ import annotations

import numpy as np
import pandas as pd

# Non-overlapping detailed categories from the Eurostat custom workbook.
EUROSTAT_LEAF_CATEGORIES = {
    "Petrol (excluding hybrids)": "Petrol - conventional",
    "Hybrid electric-petrol": "Petrol - full hybrid",
    "Plug-in hybrid petrol-electric": "Petrol - plug-in hybrid",
    "Diesel (excluding hybrids)": "Diesel - conventional",
    "Hybrid diesel-electric": "Diesel - full hybrid",
    "Plug-in hybrid diesel-electric": "Diesel - plug-in hybrid",
    "Electricity": "Battery electric",
    "Hydrogen and fuel cells": "Hydrogen / fuel cell",
    "Other renewable fuels": "Other renewable fuels",
    "Natural gas": "Natural gas",
    "Liquefied petroleum gases (LPG)": "LPG",
    "Other": "Other reported energy",
}

EEA_TO_EUROSTAT_POWERTRAIN = {
    "Petrol": "Petrol - conventional",
    "Hybrid petrol": "Petrol - full hybrid",
    "Plug-in hybrid petrol": "Petrol - plug-in hybrid",
    "Diesel": "Diesel - conventional",
    "Hybrid diesel": "Diesel - full hybrid",
    "Plug-in hybrid diesel": "Diesel - plug-in hybrid",
    "Electric": "Battery electric",
    "Hydrogen": "Hydrogen / fuel cell",
    "LPG": "LPG",
    "Natural gas / biomethane": "Natural gas",
    "E85 - Flexfuel": "Other renewable fuels",
    "E85 - Hybrid": "Other renewable fuels",
    "Other": "Other reported energy",
    "Legacy petrol-electric": "Petrol - full hybrid",
    "Legacy diesel-electric": "Diesel - full hybrid",
}


def build_eurostat_market_shares(long_df: pd.DataFrame) -> pd.DataFrame:
    """Create non-overlapping powertrain shares using Total as denominator.

    Missing category values are retained as missing; the coverage field makes
    incomplete breakdowns visible rather than silently reclassifying them.
    """
    # Rows with no geography are preserved in the tidy source table and quality
    # report, but cannot be assigned a market denominator or country share.
    df = long_df[long_df["geo"].notna()].copy()
    df["motor_energy_clean"] = df["motor_energy"].astype(str).str.strip()
    totals = df[df["motor_energy_clean"].str.casefold().eq("total")][
        ["geo", "year", "registrations"]
    ].rename(columns={"registrations": "total_registrations"})
    leaves = df[df["motor_energy_clean"].isin(EUROSTAT_LEAF_CATEGORIES)].copy()
    leaves["powertrain"] = leaves["motor_energy_clean"].map(EUROSTAT_LEAF_CATEGORIES)
    out = leaves.merge(totals, on=["geo", "year"], how="left", validate="many_to_one")
    out["market_share_pct"] = out["registrations"] / out["total_registrations"] * 100
    out["observed_registrations"] = out["registrations"].fillna(0)
    out["observed_leaf_sum"] = out.groupby(["geo", "year"])["observed_registrations"].transform("sum")
    out["coverage_pct"] = out["observed_leaf_sum"] / out["total_registrations"] * 100
    out["unallocated_or_unreported"] = (out["total_registrations"] - out["observed_leaf_sum"]).clip(lower=0)
    out["unallocated_share_pct"] = out["unallocated_or_unreported"] / out["total_registrations"] * 100
    return out.sort_values(["geo", "year", "powertrain"]).reset_index(drop=True)


def build_eurostat_fuel_family_shares(long_df: pd.DataFrame) -> pd.DataFrame:
    """Create broad fuel-family shares from parent categories (not leaf rows)."""
    parents = {
        "Petrol": "Petrol energy family (incl. hybrids)",
        "Diesel": "Diesel energy family (incl. hybrids)",
        "Alternative energy": "Alternative energy family",
    }
    df = long_df[long_df["motor_energy"].isin(parents) & long_df["geo"].notna()].copy()
    totals = long_df[long_df["motor_energy"].str.casefold().eq("total") & long_df["geo"].notna()][
        ["geo", "year", "registrations"]
    ].rename(columns={"registrations": "total_registrations"})
    df = df.merge(totals, on=["geo", "year"], how="left", validate="many_to_one")
    df["fuel_family"] = df["motor_energy"].map(parents)
    df["market_share_pct"] = df["registrations"] / df["total_registrations"] * 100
    return df.sort_values(["geo", "year", "fuel_family"]).reset_index(drop=True)


def classify_eea_motorisation(ft: str, fm: str) -> str:
    """Harmonise EEA fuel type and fuel mode values for descriptive grouping."""
    ft = str(ft).strip().lower()
    fm = str(fm).strip().upper()
    if ft == "diesel":
        return "Hybrid diesel" if fm == "H" else "Diesel"
    if ft == "petrol":
        return "Hybrid petrol" if fm == "H" else "Petrol"
    if ft == "petrol/electric" and fm == "P":
        return "Plug-in hybrid petrol"
    if ft == "diesel/electric" and fm == "P":
        return "Plug-in hybrid diesel"
    if ft in {"petrol-electric", "hybrid/petrol/e"}:
        return "Legacy petrol-electric"
    if ft == "diesel-electric":
        return "Legacy diesel-electric"
    if ft == "electric":
        return "Electric"
    if ft == "e85":
        return "E85 - Hybrid" if fm == "H" else "E85 - Flexfuel"
    if ft == "lpg":
        return "LPG"
    if ft in {"ng", "ng-biomethane"}:
        return "Natural gas / biomethane"
    if ft == "hydrogen":
        return "Hydrogen"
    return "Other"


def aggregate_eea_vehicle_file(
    path, year: int | None = None, chunksize: int = 100_000,
    country_code: str | None = "FR",
) -> pd.DataFrame:
    """Aggregate a full EEA vehicle file without loading the whole file at once.

    Returns registration-weighted NEDC and WLTP means by harmonised powertrain.
    The raw EEA fields are kept in the calculation; electric vehicles with 0 g/km
    tailpipe emissions remain valid zeros rather than being treated as missing.
    """
    import pandas as pd
    from pathlib import Path

    path = Path(path)
    cols = [
        "Country", "MS", "Status", "year", "Ft", "Fm", "r",
        "Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)",
        "ec (cm3)", "Mt", "Cn", "Mk", "Mp", "Mh", "ID",
    ]
    summaries = []
    for chunk in pd.read_csv(path, usecols=lambda c: c in cols, chunksize=chunksize, low_memory=False):
        if country_code is not None and "Country" in chunk.columns:
            chunk = chunk[chunk["Country"].astype(str).str.upper().eq(country_code.upper())]
        elif country_code is not None and "MS" in chunk.columns:
            chunk = chunk[chunk["MS"].astype(str).str.upper().eq(country_code.upper())]
        if "Status" in chunk.columns:
            chunk = chunk[chunk["Status"].astype(str).str.upper().eq("F")]
        chunk["r"] = pd.to_numeric(chunk["r"], errors="coerce")
        valid_weight = chunk["r"].notna() & chunk["r"].ge(0)
        chunk.loc[~valid_weight, "r"] = np.nan
        for col in ["Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "ec (cm3)", "Mt"]:
            if col not in chunk:
                chunk[col] = np.nan
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        chunk["NEDC_reg"] = chunk["r"].where(chunk["Enedc (g/km)"].ge(0), 0)
        chunk["WLTP_reg"] = chunk["r"].where(chunk["Ewltp (g/km)"].ge(0), 0)
        chunk["NEDC_weighted"] = chunk["Enedc (g/km)"].where(chunk["Enedc (g/km)"].ge(0), 0) * chunk["r"]
        chunk["WLTP_weighted"] = chunk["Ewltp (g/km)"].where(chunk["Ewltp (g/km)"].ge(0), 0) * chunk["r"]
        for col, label in [("m (kg)", "Mass"), ("ep (KW)", "Power"), ("ec (cm3)", "Displacement"), ("Mt", "Mass_type_approval")]:
            valid = chunk[col].gt(0)
            chunk[f"{label}_reg"] = chunk["r"].where(valid, 0)
            chunk[f"{label}_weighted"] = chunk[col].where(valid, 0) * chunk["r"]
        if year is not None:
            chunk["Year"] = int(year)
        elif "year" in chunk:
            chunk["Year"] = pd.to_numeric(chunk["year"], errors="coerce")
        else:
            raise ValueError("Year must be supplied if the EEA file has no year column.")
        chunk["Motorisation_clean"] = [classify_eea_motorisation(a, b) for a, b in zip(chunk["Ft"], chunk["Fm"])]
        g = chunk.groupby(["Year", "Motorisation_clean"], dropna=False).agg(
            Rows=("r", "size"),
            Registrations=("r", "sum"),
            NEDC_reg=("NEDC_reg", "sum"),
            WLTP_reg=("WLTP_reg", "sum"),
            NEDC_weighted=("NEDC_weighted", "sum"),
            WLTP_weighted=("WLTP_weighted", "sum"),
            Mass_reg=("Mass_reg", "sum"), Mass_weighted=("Mass_weighted", "sum"),
            Power_reg=("Power_reg", "sum"), Power_weighted=("Power_weighted", "sum"),
            Displacement_reg=("Displacement_reg", "sum"), Displacement_weighted=("Displacement_weighted", "sum"),
            Mass_type_approval_reg=("Mass_type_approval_reg", "sum"),
            Mass_type_approval_weighted=("Mass_type_approval_weighted", "sum"),
        )
        summaries.append(g)
    if not summaries:
        scope = f"{country_code} " if country_code else ""
        raise ValueError(f"No {scope}final-status rows found in {path}")
    out = pd.concat(summaries).groupby(level=[0, 1]).sum().reset_index()
    out["Powertrain_Eurostat"] = out["Motorisation_clean"].map(EEA_TO_EUROSTAT_POWERTRAIN).fillna("Unmatched / unknown")
    out["NEDC_mean"] = out["NEDC_weighted"] / out["NEDC_reg"].replace(0, np.nan)
    out["WLTP_mean"] = out["WLTP_weighted"] / out["WLTP_reg"].replace(0, np.nan)
    for label in ["Mass", "Power", "Displacement", "Mass_type_approval"]:
        out[f"{label}_mean"] = out[f"{label}_weighted"] / out[f"{label}_reg"].replace(0, np.nan)
    out["Share (%)"] = out["Registrations"] / out.groupby("Year")["Registrations"].transform("sum") * 100
    out["NEDC_coverage (%)"] = out["NEDC_reg"] / out["Registrations"].replace(0, np.nan) * 100
    out["WLTP_coverage (%)"] = out["WLTP_reg"] / out["Registrations"].replace(0, np.nan) * 100
    for label in ["Mass", "Power", "Displacement", "Mass_type_approval"]:
        out[f"{label}_coverage (%)"] = out[f"{label}_reg"] / out["Registrations"].replace(0, np.nan) * 100
    return out.sort_values(["Year", "Registrations"], ascending=[True, False]).reset_index(drop=True)
