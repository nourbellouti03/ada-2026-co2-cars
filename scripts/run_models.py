from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODELS, TABLES, EEA_2015_FILE
from src.io import load_eea_2015_raw
from src.analysis import weighted_regression_and_forest
from src.model_selection import grouped_cv_comparison
from src.figures import plot_model_metrics, plot_feature_importance, plot_cv_comparison


def main() -> None:
    print("Loading vehicle-level EEA 2015 data...")
    eea_2015 = load_eea_2015_raw(EEA_2015_FILE)
    print("Fitting weighted OLS and random forest with model-level holdout...")
    metrics, coefficients, importance, model_meta, permutation = weighted_regression_and_forest(eea_2015)
    metrics.to_csv(MODELS / "vehicle_model_test_metrics.csv", index=False)
    coefficients.to_csv(MODELS / "vehicle_wls_coefficients.csv", index=False)
    importance.to_csv(MODELS / "vehicle_rf_feature_importance.csv", index=False)
    permutation.to_csv(MODELS / "vehicle_rf_permutation_importance.csv", index=False)
    model_meta.to_csv(MODELS / "vehicle_model_metadata.csv", index=False)
    plot_model_metrics(metrics)
    plot_feature_importance(importance)
    print("Grouped 5-fold cross-validation by commercial name (WLS, Ridge, Lasso, RF, gradient boosting)...")
    cv_folds, cv_summary = grouped_cv_comparison(eea_2015)
    cv_folds.to_csv(MODELS / "vehicle_model_groupkfold_folds.csv", index=False)
    cv_summary.to_csv(MODELS / "vehicle_model_groupkfold_summary.csv", index=False)
    plot_cv_comparison(cv_summary)

    summary_path = TABLES / "research_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}
    summary["vehicle_level_models"] = metrics.to_dict(orient="records")
    summary["vehicle_level_permutation_importance"] = permutation.to_dict(orient="records")
    summary["vehicle_level_model_metadata"] = model_meta.iloc[0].to_dict()
    summary["vehicle_level_groupkfold_cv"] = cv_summary.to_dict(orient="records")
    summary["vehicle_level_model_scope_warning"] = (
        "The weighted linear model and Random Forest use only 2015 French EEA vehicle-level data (NEDC). "
        "The holdout is grouped by commercial model name. These are cross-sectional predictive/associational "
        "results, not a causal estimate or a measure of technological progress over time."
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("Model outputs saved.")
    print(metrics.to_string(index=False))
    print("\nGrouped CV (mean across folds):\n", cv_summary[["model", "weighted_RMSE_g_km_mean", "weighted_RMSE_g_km_std", "weighted_R2_mean"]].to_string(index=False))
    print("\nFeature importance:\n", importance.to_string(index=False))


if __name__ == "__main__":
    main()
