from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io import load_eurostat_custom_workbook, load_eea_indicator, load_eea_2015_raw
from src.cleaning import build_eurostat_market_shares, aggregate_eea_vehicle_file, EEA_TO_EUROSTAT_POWERTRAIN
from src.analysis import kitagawa_decomposition, fixed_intensity_mix_counterfactual, weighted_regression_and_forest
from src.config import EEA_2015_FILE, EEA_YEAR_FILES
from src.config import RAW
from src.quality import audit_eea_file
import pandas as pd
import pytest


def test_eurostat_workbook_parses_and_has_france_2015_2024():
    df = load_eurostat_custom_workbook()
    assert {2015, 2024}.issubset(set(df.year.unique()))
    assert "France" in set(df.geo)
    assert df.geo.isna().sum() == 416
    assert df.loc[df.geo.isna(), "registrations"].isna().all()
    assert df[(df.geo == "France") & (df.year == 2015) & (df.motor_energy == "Total")].registrations.iloc[0] == 1_886_229


def test_eurostat_leaf_coverage_is_not_silently_assumed_100_percent():
    df = build_eurostat_market_shares(load_eurostat_custom_workbook())
    row = df[(df.geo == "France") & (df.year == 2024)].iloc[0]
    assert 96.7 < row.coverage_pct < 96.9
    assert 3.0 < row.unallocated_share_pct < 3.3


def test_eea_2015_raw_weighted_mean():
    raw = load_eea_2015_raw()
    assert len(raw) == 28_051
    assert int(raw.r.sum()) == 2_010_922
    summary = aggregate_eea_vehicle_file(EEA_2015_FILE)
    total = np.average(
        summary.NEDC_weighted / summary.NEDC_reg.replace(0, np.nan),
        weights=summary.NEDC_reg,
    )
    assert abs(total - 110.99) < 0.02


def _eea_summary(years=(2015, 2016, 2024)):
    """Powertrain summary recomputed from the raw EEA files (as in prepare_data)."""
    return pd.concat([aggregate_eea_vehicle_file(EEA_YEAR_FILES[y], year=y) for y in years], ignore_index=True)


def test_kitagawa_identity_holds_for_nedc_2015_2016():
    summary = _eea_summary((2015, 2016))
    detail, total = kitagawa_decomposition(summary, 2015, 2016, "NEDC")
    r = total.iloc[0]
    assert abs(r.total_change_g_km - (r.mix_effect_g_km + r.within_effect_g_km)) < 1e-9
    assert abs(r.total_change_g_km + 1.1816) < 0.02
    assert abs(r.mix_effect_pct_of_total + r.within_effect_pct_of_total - 100) < 1e-9


def test_fixed_intensity_counterfactual_uses_a_matched_subset():
    euro = build_eurostat_market_shares(load_eurostat_custom_workbook())
    eea = _eea_summary()
    detail, result = fixed_intensity_mix_counterfactual(euro[euro.geo.eq("France")], eea)
    r = result.set_index("year")
    assert 99.7 < r.loc[2015, "matched_coverage_pct"] < 100
    assert 96.7 < r.loc[2024, "matched_coverage_pct"] < 97
    assert r.loc[2015, "counterfactual_mean_g_km"] > r.loc[2024, "counterfactual_mean_g_km"]


def test_eea_indicator_includes_2025_provisional():
    df = load_eea_indicator()
    row = df[(df.geo_label == "France") & (df.time == 2025)].iloc[0]
    assert row.obs_status == "P"
    assert abs(row.obs_value - 89.1) < 1e-6


def test_2024_quoted_comma_is_a_single_csv_field():
    original = RAW / "data2024fr.csv"
    if not original.exists():
        pytest.skip("Original 434 MB EEA 2024 file is not in the repository; see README.")
    sample = pd.read_csv(original, nrows=100, low_memory=False)
    assert sample.shape[1] == 37
    assert sample["year"].eq(2024).all()
    assert sample["Status"].eq("F").all()
    assert sample["T"].astype(str).str.contains(",", regex=False).any()


def test_2024_extract_has_analysis_columns():
    from src.config import EEA_YEAR_FILES
    sample = pd.read_csv(EEA_YEAR_FILES[2024], nrows=1000, low_memory=False)
    for col in ["ID", "Country", "Status", "year", "Ft", "Fm", "r", "Ewltp (g/km)", "m (kg)", "ep (KW)"]:
        assert col in sample.columns
    assert sample["year"].eq(2024).all()
    assert sample["Status"].eq("F").all()


def test_chunked_quality_audit_counts_duplicate_ids_across_chunks(tmp_path):
    source = tmp_path / "tiny_eea.csv"
    source.write_text(
        "ID,Country,Status,year,r,Ft,Fm,Enedc (g/km),Ewltp (g/km),m (kg),ep (KW),ec (cm3),Cn,T\n"
        'a,FR,F,2024,1,petrol,H,,120,1200,70,1200,Model,"XPA1F(EU,M)"\n'
        "a,FR,F,2024,2,petrol,H,,121,1210,71,1200,Model,X\n"
        "b,FR,F,2024,-1,petrol,M,,125,1200,70,1200,Other,Y\n",
        encoding="utf-8",
    )
    quality = audit_eea_file(source, expected_year=2024, chunksize=1).iloc[0]
    assert quality.records == 3
    assert quality.duplicate_ID_rows == 1
    assert quality.negative_registrations == 1
    assert quality.unexpected_year_rows == 0


def test_legacy_hybrid_codes_map_to_common_powertrain_categories():
    assert EEA_TO_EUROSTAT_POWERTRAIN["Legacy petrol-electric"] == "Petrol - full hybrid"
    assert EEA_TO_EUROSTAT_POWERTRAIN["Legacy diesel-electric"] == "Diesel - full hybrid"


def test_vehicle_models_include_weighted_and_permutation_metrics():
    raw = load_eea_2015_raw()
    metrics, coefficients, importance, metadata, permutation = weighted_regression_and_forest(raw)
    assert {"OLS", "Weighted least squares", "Random forest"}.issubset(set(metrics.model))
    assert {"R2", "RMSE_g_km", "MAE_g_km", "weighted_R2"}.issubset(metrics.columns)
    assert {"mass", "power", "displacement", "Ft", "Mk"}.issubset(set(permutation.feature))
    assert metadata.iloc[0].test_rows > 0
