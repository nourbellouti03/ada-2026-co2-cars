from __future__ import annotations

import json
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PROCESSED, TABLES, FIGURES, MODELS


def main() -> dict:
    checks: dict[str, dict] = {}
    quality = pd.read_csv(TABLES / "eea_source_quality.csv")
    checks["all_eea_source_rows_final_france_and_expected_year"] = {
        "pass": bool(
            quality["non_final_status_rows"].eq(0).all()
            and quality["non_france_rows"].eq(0).all()
            and quality["unexpected_year_rows"].eq(0).all()
        ),
        "records_by_year": dict(zip(quality["year"].astype(str), quality["records"].astype(int))),
    }
    checks["no_duplicate_eea_ids"] = {
        "pass": bool(quality["duplicate_ID_rows"].eq(0).all()),
        "duplicate_ID_rows_by_year": dict(zip(quality["year"].astype(str), quality["duplicate_ID_rows"].astype(int))),
    }

    summary = pd.read_csv(PROCESSED / "eea_harmonised_powertrain_summary.csv")
    protocols = summary.groupby("Year").agg(NEDC_reg=("NEDC_reg", "sum"), WLTP_reg=("WLTP_reg", "sum"))
    protocol_ok = (
        protocols.loc[2015, "NEDC_reg"] > 0 and protocols.loc[2015, "WLTP_reg"] == 0
        and protocols.loc[2016, "NEDC_reg"] > 0 and protocols.loc[2016, "WLTP_reg"] == 0
        and protocols.loc[2024, "WLTP_reg"] > 0 and protocols.loc[2024, "NEDC_reg"] == 0
    )
    checks["protocols_kept_separate"] = {"pass": bool(protocol_ok), "registrations_by_protocol": protocols.to_dict(orient="index")}

    decomposition = pd.read_csv(TABLES / "kitagawa_2015_2016_summary.csv").iloc[0]
    identity_error = abs(decomposition["total_change_g_km"] - decomposition["mix_effect_g_km"] - decomposition["within_effect_g_km"])
    checks["kitagawa_identity_and_percentages"] = {
        "pass": bool(identity_error < 1e-8 and abs(decomposition["mix_effect_pct_of_total"] + decomposition["within_effect_pct_of_total"] - 100) < 1e-8),
        "identity_error_g_km": float(identity_error),
        "mix_effect_g_km": float(decomposition["mix_effect_g_km"]),
        "within_effect_g_km": float(decomposition["within_effect_g_km"]),
    }

    eurostat = pd.read_csv(PROCESSED / "eurostat_motor_energy_long.csv")
    checks["eurostat_year_and_geography_coverage"] = {
        "pass": bool(eurostat["year"].min() <= 2013 and eurostat["year"].max() >= 2025 and eurostat["geo"].nunique(dropna=True) >= 27),
        "rows": int(len(eurostat)), "year_min": int(eurostat["year"].min()),
        "year_max": int(eurostat["year"].max()), "geographies": int(eurostat["geo"].nunique(dropna=True)),
    }

    model_path = MODELS / "vehicle_model_test_metrics.csv"
    model_metadata_path = MODELS / "vehicle_model_metadata.csv"
    if model_path.exists() and model_metadata_path.exists():
        metrics = pd.read_csv(model_path)
        model_meta = pd.read_csv(model_metadata_path).iloc[0]
        required_metrics = ["weighted_RMSE_g_km", "weighted_MAE_g_km", "weighted_R2", "RMSE_g_km", "MAE_g_km", "R2"]
        checks["model_metrics_and_group_holdout"] = {
            "pass": bool(
                set(required_metrics).issubset(metrics.columns)
                and np.isfinite(metrics[required_metrics].to_numpy(dtype=float)).all()
                and model_meta["train_test_commercial_name_overlap"] == 0
            ),
            "models": metrics["model"].tolist(),
            "train_test_commercial_name_overlap": int(model_meta["train_test_commercial_name_overlap"]),
        }

    cv_path = MODELS / "vehicle_model_groupkfold_folds.csv"
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        checks["groupkfold_cv_no_name_overlap"] = {
            "pass": bool(cv["train_test_commercial_name_overlap"].eq(0).all() and cv["fold"].nunique() >= 5),
            "folds": int(cv["fold"].nunique()), "models": cv["model"].unique().tolist(),
        }

    kmeans_path = TABLES / "kitagawa_kmeans_by_k.csv"
    if kmeans_path.exists():
        km = pd.read_csv(kmeans_path)
        gap = (km[["mean_year0_g_km", "mean_year1_g_km"]] - decomposition[["mean_year0_g_km", "mean_year1_g_km"]].to_numpy(dtype=float)).abs().to_numpy().max()
        km_identity = (km["total_change_g_km"] - km["mix_effect_g_km"] - km["within_effect_g_km"]).abs().max()
        checks["kmeans_kitagawa_matches_main_means"] = {
            "pass": bool(gap < 1e-8 and km_identity < 1e-8),
            "max_mean_gap_g_km": float(gap), "max_identity_error_g_km": float(km_identity),
        }

    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    nb_results = []
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        errors = [out for cell in nb.cells for out in cell.get("outputs", []) if out.get("output_type") == "error"]
        nb_results.append({"notebook": path.name, "cells": len(nb.cells), "execution_errors": len(errors)})
    checks["notebooks_valid"] = {
        "pass": bool(len(notebooks) >= 4 and all(row["execution_errors"] == 0 for row in nb_results)),
        "notebooks": nb_results,
    }

    generated_figures = sorted(FIGURES.glob("*.png"))
    checks["figures_generated"] = {"pass": bool(generated_figures), "count": len(generated_figures)}
    limitations = [
        "2015-2016 uses NEDC; 2024 uses WLTP. 2015/2016-2024 comparisons rely on the TNO NEDC-to-WLTP "
        "approximation and are reported for three scenarios (-20 %, central, +20 %).",
    ]
    result = {
        "validation_passed": all(item["pass"] for item in checks.values()),
        "checks": checks,
        "scientific_scope_and_limits": limitations,
    }
    (TABLES / "technical_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    if not result["validation_passed"]:
        raise SystemExit("One or more technical validation checks failed.")
    return result


if __name__ == "__main__":
    main()
