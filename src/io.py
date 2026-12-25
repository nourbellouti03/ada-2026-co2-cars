from __future__ import annotations

from pathlib import Path
import re
import warnings
import pandas as pd

from .config import EUROSTAT_WORKBOOK, EEA_2015_FILE, EEA_YEAR_FILES, EEA_INDICATOR_FILE


def _parse_year(value):
    """Parse an Excel year cell while rejecting headers and missing values."""
    try:
        year = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    return year if 1900 <= year <= 2100 else None


def _as_number(value):
    """Convert Eurostat values to numeric; ':' and flags remain missing."""
    if pd.isna(value):
        return float("nan")
    if isinstance(value, str):
        value = value.strip()
        if value in {"", ":", "-", "…"}:
            return float("nan")
        # Eurostat custom exports can add flags after a value; this preserves
        # purely numeric cells and leaves non-standard cells missing.
    return pd.to_numeric(value, errors="coerce")


def load_eurostat_custom_workbook(path: str | Path = EUROSTAT_WORKBOOK) -> pd.DataFrame:
    """Read the 16-sheet Eurostat custom extract into tidy long format.

    The workbook is a custom export of ROAD_EQR_CARPDA. Every sheet contains
    one motor-energy category, countries in rows, and years in columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Eurostat workbook not found: {path}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style, apply openpyxl's default", category=UserWarning)
        book = pd.ExcelFile(path)
    frames = []
    for sheet in book.sheet_names:
        if not sheet.startswith("Sheet "):
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Workbook contains no default style, apply openpyxl's default", category=UserWarning)
            raw = pd.read_excel(path, sheet_name=sheet, header=None)
        if raw.shape[0] < 11 or raw.shape[1] < 3:
            continue
        category = str(raw.iloc[6, 2]).strip()
        years = [_parse_year(x) for x in raw.iloc[8, 1:].tolist()]
        year_positions = [(i + 1, y) for i, y in enumerate(years) if y is not None]
        if not year_positions:
            continue
        for _, row in raw.iloc[10:].iterrows():
            geo = row.iloc[0]
            if pd.isna(geo):
                continue
            geo = str(geo).strip()
            if not geo or geo in {"GEO (Labels)", "TIME"}:
                continue
            for col_idx, year in year_positions:
                value = _as_number(row.iloc[col_idx])
                frames.append({
                    "geo": geo,
                    "year": int(year),
                    "motor_energy": category,
                    "registrations": value,
                    "source_sheet": sheet,
                })
    out = pd.DataFrame(frames)
    if out.empty:
        raise ValueError("No Eurostat observations were parsed from the workbook.")
    out["registrations"] = pd.to_numeric(out["registrations"], errors="coerce")
    # Eurostat uses ':' and 'Special value' as empty geography placeholders in
    # this custom export. Preserve those observations with a missing geo key.
    out["geo_source"] = out["geo"]
    out["geo"] = out["geo"].replace({":": pd.NA, "Special value": pd.NA})
    duplicate_key = out["geo"].notna() & out.duplicated(["geo", "year", "motor_energy"], keep=False)
    if duplicate_key.any():
        examples = out.loc[duplicate_key, ["geo", "year", "motor_energy", "source_sheet"]].head(10)
        raise ValueError(
            "Eurostat workbook contains repeated geo/year/category observations; "
            "refusing to discard them. Examples: " + examples.to_dict(orient="records").__repr__()
        )
    return out.sort_values(["geo", "year", "motor_energy"]).reset_index(drop=True)


def load_eea_indicator(path: str | Path = EEA_INDICATOR_FILE) -> pd.DataFrame:
    """Load EEA SDG 13.31 country-year mean CO2 indicator."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"EEA indicator file not found: {path}")
    df = pd.read_csv(path)
    df["time"] = pd.to_numeric(df["time"], errors="coerce").astype("Int64")
    df["obs_value"] = pd.to_numeric(df["obs_value"], errors="coerce")
    df["obs_status"] = df["obs_status"].fillna("").astype(str)
    return df


EEA_ANALYSIS_COLUMNS = [
    "ID", "Country", "MS", "Status", "year", "Ft", "Fm", "r",
    "Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "ep (KW)", "ec (cm3)",
    "Cn", "Mk", "Mp", "Mh", "Mt", "IT", "Vf", "VFN", "T", "Va", "Ve",
]
EEA_NUMERIC_COLUMNS = [
    "year", "r", "Enedc (g/km)", "Ewltp (g/km)", "m (kg)",
    "ep (KW)", "ec (cm3)", "Mt",
]


def load_eea_raw(
    path: str | Path,
    chunksize: int = 100_000,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load selected EEA fields using the CSV quote rules, in bounded chunks.

    The 2024 file contains commas inside correctly quoted type fields. Pandas' CSV
    parser respects those quotes; splitting lines on commas does not.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"EEA raw data not found: {path}")
    chunks = []
    selected = columns or EEA_ANALYSIS_COLUMNS
    for chunk in pd.read_csv(path, usecols=lambda c: c in selected, chunksize=chunksize, low_memory=False):
        for c in EEA_NUMERIC_COLUMNS:
            if c in chunk:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        chunks.append(chunk)
    if not chunks:
        raise ValueError(f"No rows found in EEA file: {path}")
    df = pd.concat(chunks, ignore_index=True)
    for col in ["Ft", "Fm", "Cn", "Mk", "Country", "Status"]:
        if col in df:
            df[col] = df[col].astype("string").str.strip()
    if "Ft" in df:
        df["Ft"] = df["Ft"].fillna("Unknown").str.lower()
    if "Fm" in df:
        df["Fm"] = df["Fm"].fillna("Unknown").str.upper()
    if "Cn" in df:
        df["Cn"] = df["Cn"].fillna("Unknown")
    return df


def load_eea_2015_raw(path: str | Path = EEA_2015_FILE, chunksize: int = 100_000) -> pd.DataFrame:
    """Load the 2015 French EEA microdata for vehicle-level models."""
    return load_eea_raw(path, chunksize=chunksize)
