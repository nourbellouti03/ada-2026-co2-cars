"""Read-only, chunked quality audits for the archived EEA vehicle files."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import classify_eea_motorisation


QUALITY_COLUMNS = [
    "ID", "Country", "MS", "Status", "year", "r", "Ft", "Fm",
    "Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "ec (cm3)",
    "Cn", "Mk", "IT", "Vf",
]
NUMERIC_COLUMNS = [
    "year", "r", "Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "ec (cm3)",
]


def audit_eea_file(
    path: str | Path, expected_year: int, chunksize: int = 100_000,
    country_code: str = "FR",
) -> pd.DataFrame:
    """Report coverage, ID duplication and invalid values without changing rows.

    SQLite stores only the observed IDs in the operating-system temporary folder,
    so duplicate IDs are counted across chunk boundaries without retaining the
    2024 file as a large in-memory dataframe. CSV quoting is handled by pandas.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    metrics = {
        "records": 0,
        "registrations_nonmissing": 0.0,
        "negative_registrations": 0,
        "zero_registrations": 0,
        "unexpected_year": 0,
        "non_final_status": 0,
        "not_france": 0,
        "not_requested_country": 0,
    }
    missings = {c: 0 for c in QUALITY_COLUMNS}
    invalid = {c: 0 for c in ["Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "ec (cm3)"]}
    nonpositive_characteristics = {c: 0 for c in ["m (kg)", "ep (KW)", "ec (cm3)"]}
    reg_coverage = {c: 0.0 for c in ["Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "ec (cm3)"]}
    statuses: dict[str, int] = {}
    countries: dict[str, int] = {}
    available_fields: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="eea_id_audit_") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "ids.sqlite")
        db.execute("CREATE TABLE ids (id TEXT PRIMARY KEY)")
        for chunk in pd.read_csv(
            path, usecols=lambda c: c in QUALITY_COLUMNS, chunksize=chunksize,
            low_memory=False, on_bad_lines="error",
        ):
            available_fields.update(chunk.columns)
            for col in NUMERIC_COLUMNS:
                if col in chunk:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            metrics["records"] += len(chunk)
            r = chunk["r"] if "r" in chunk else pd.Series(float("nan"), index=chunk.index)
            metrics["registrations_nonmissing"] += float(r.sum(skipna=True))
            metrics["negative_registrations"] += int(r.lt(0).sum())
            metrics["zero_registrations"] += int(r.eq(0).sum())
            if "year" in chunk:
                metrics["unexpected_year"] += int(chunk["year"].notna().mul(chunk["year"].ne(expected_year)).sum())
            if "Status" in chunk:
                normalized = chunk["Status"].astype("string").str.strip().str.upper()
                metrics["non_final_status"] += int(normalized.ne("F").sum())
                statuses.update({str(k): statuses.get(str(k), 0) + int(v) for k, v in normalized.value_counts(dropna=False).items()})
            country_col = "Country" if "Country" in chunk else "MS" if "MS" in chunk else None
            if country_col:
                normalized_country = chunk[country_col].astype("string").str.strip().str.upper()
                metrics["not_france"] += int(normalized_country.ne("FR").sum())
                metrics["not_requested_country"] += int(normalized_country.ne(country_code.upper()).sum())
                countries.update({str(k): countries.get(str(k), 0) + int(v) for k, v in normalized_country.value_counts(dropna=False).items()})
            for col in missings:
                if col in chunk:
                    missings[col] += int(chunk[col].isna().sum())
            for col in invalid:
                if col in chunk:
                    values = chunk[col]
                    invalid[col] += int(values.lt(0 if "CO2" in col else 0).sum())
                    if col in nonpositive_characteristics:
                        nonpositive_characteristics[col] += int(values.le(0).sum())
                    reg_coverage[col] += float(r.where(values.notna() & values.ge(0), 0).sum())
            if "ID" in chunk:
                id_values = chunk["ID"].dropna().astype(str)
                ids = id_values.drop_duplicates().tolist()
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO ids(id) VALUES (?)", ((x,) for x in ids))
                db.commit()
                metrics["duplicate_ID_rows"] = metrics.get("duplicate_ID_rows", 0) + len(id_values) - (db.total_changes - before)
        db.close()

    denominator = metrics["registrations_nonmissing"]
    result = {
        "year": int(expected_year), "source_file": path.name,
        "records": int(metrics["records"]),
        "registrations_nonmissing": denominator,
        "duplicate_ID_rows": int(metrics.get("duplicate_ID_rows", 0)),
        "duplicate_ID_pct": (metrics.get("duplicate_ID_rows", 0) / metrics["records"] * 100) if metrics["records"] else 0.0,
        "negative_registrations": int(metrics["negative_registrations"]),
        "zero_registrations": int(metrics["zero_registrations"]),
        "unexpected_year_rows": int(metrics["unexpected_year"]),
        "non_final_status_rows": int(metrics["non_final_status"]),
        "non_france_rows": int(metrics["not_france"]),
        "country_code_audited": country_code.upper(),
        "non_requested_country_rows": int(metrics["not_requested_country"]),
        "status_counts": json.dumps(statuses, ensure_ascii=False, sort_keys=True),
        "country_counts": json.dumps(countries, ensure_ascii=False, sort_keys=True),
    }
    for col, count in missings.items():
        key = col.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
        result[f"missing_{key}_rows"] = int(count) if col in available_fields else None
        result[f"missing_{key}_pct"] = count / metrics["records"] * 100 if col in available_fields and metrics["records"] else None
    for col, count in invalid.items():
        key = col.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
        result[f"negative_{key}_rows"] = int(count)
        result[f"registration_coverage_{key}_pct"] = reg_coverage[col] / denominator * 100 if denominator else 0.0
    for col, count in nonpositive_characteristics.items():
        key = col.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
        result[f"nonpositive_{key}_rows"] = int(count)
    return pd.DataFrame([result])


def eea_distribution_summary(
    path: str | Path, expected_year: int, chunksize: int = 100_000,
    country_code: str = "FR",
) -> pd.DataFrame:
    """Summarise vehicle-variable distributions and Tukey outliers by powertrain.

    Values are retained in compact numeric arrays only; the full source file is
    never loaded. Outliers are flagged, not discarded. CO2 fields are kept
    protocol-specific and zero-emission values remain valid observations.
    """
    path = Path(path)
    variables = {
        "NEDC_CO2": "Enedc (g/km)", "WLTP_CO2": "Ewltp (g/km)",
        "mass_kg": "m (kg)", "power_kw": "ep (KW)",
        "displacement_cm3": "ec (cm3)",
    }
    keep = ["Country", "MS", "Status", "Ft", "Fm", "r", *variables.values()]
    store: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for chunk in pd.read_csv(path, usecols=lambda c: c in keep, chunksize=chunksize, low_memory=False):
        country_col = "Country" if "Country" in chunk else "MS" if "MS" in chunk else None
        if country_col:
            chunk = chunk[chunk[country_col].astype(str).str.upper().eq(country_code.upper())]
        if "Status" in chunk:
            chunk = chunk[chunk["Status"].astype(str).str.upper().eq("F")]
        if chunk.empty:
            continue
        chunk["r"] = pd.to_numeric(chunk["r"], errors="coerce")
        chunk = chunk[chunk["r"].notna() & chunk["r"].ge(0)].copy()
        chunk["powertrain"] = [classify_eea_motorisation(a, b) for a, b in zip(chunk["Ft"], chunk["Fm"])]
        for label, col in variables.items():
            if col not in chunk:
                continue
            values = pd.to_numeric(chunk[col], errors="coerce")
            valid = values.ge(0) if "CO2" in label else values.gt(0)
            sub = chunk.loc[valid, ["powertrain", "r"]].copy()
            sub["value"] = values.loc[valid]
            for powertrain, group in sub.groupby("powertrain", sort=False):
                store.setdefault((str(powertrain), label), []).append(
                    (group["value"].to_numpy(dtype=float), group["r"].to_numpy(dtype=float))
                )

    records = []
    for (powertrain, variable), chunks in sorted(store.items()):
        values = np.concatenate([part[0] for part in chunks])
        weights = np.concatenate([part[1] for part in chunks])
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        records.append({
            "year": expected_year, "powertrain": powertrain, "variable": variable,
            "valid_rows": int(len(values)), "valid_registrations": float(weights.sum()),
            "weighted_mean": float(np.average(values, weights=weights)) if weights.sum() > 0 else np.nan,
            "minimum": float(values.min()), "q1": float(q1), "median": float(median),
            "q3": float(q3), "maximum": float(values.max()), "iqr": float(iqr),
            "tukey_outlier_rows": int(((values < low) | (values > high)).sum()),
            "tukey_outlier_pct": float(((values < low) | (values > high)).mean() * 100),
            "outlier_rule": "outside Q1 - 1.5*IQR / Q3 + 1.5*IQR; flagged only",
        })
    return pd.DataFrame(records)
