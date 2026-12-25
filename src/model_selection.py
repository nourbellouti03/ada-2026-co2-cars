"""Grouped cross-validation of vehicle-level CO2 models (2015, NEDC).

Every split keeps all variants of one commercial model name (Cn) on the same
side, as in the main holdout, so no model is scored on variants of cars it was
trained on. Fitting and outer-fold metrics use registrations as weights.
Penalties (Ridge, Lasso) and boosting settings are chosen by an inner
GroupKFold on the outer training folds only (nested cross-validation). The
inner selection score is the registration-weighted RMSE, as are the fits and
the outer-fold metrics: weights reach the scorer and the estimators through
scikit-learn metadata routing, enabled only inside grouped_cv_comparison (the
standardisation steps stay unweighted).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis import prepare_vehicle_model_frame, weighted_metrics

NUM_COLS = ["mass", "power", "displacement"]
CAT_COLS = ["Ft", "Mk"]


def _candidate_models(random_state: int, inner_splits: int) -> dict:
    """Return {name: (estimator, features, tuned)} for the comparison."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Lasso, LinearRegression, Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import make_scorer, root_mean_squared_error
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

    # Requires metadata routing (see grouped_cv_comparison).
    inner = GroupKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    weighted_rmse = make_scorer(root_mean_squared_error, greater_is_better=False).set_score_request(sample_weight=True)
    scaler = lambda: StandardScaler().set_fit_request(sample_weight=False)  # noqa: E731
    onehot = lambda: OneHotEncoder(handle_unknown="ignore")  # noqa: E731

    # Same specification as the WLS benchmark: linear in mass, power, displacement + fuel type.
    wls = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUM_COLS), ("ft", onehot(), ["Ft"])])),
        ("model", LinearRegression().set_fit_request(sample_weight=True)),
    ])

    # Degree-2 polynomial (squares and interactions) of standardised characteristics,
    # plus fuel type and make dummies; scaling after expansion so the penalty is fair.
    def poly_prep():
        return ColumnTransformer([
            ("num", Pipeline([
                ("scale", scaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("rescale", scaler()),
            ]), NUM_COLS),
            ("cat", onehot(), CAT_COLS),
        ], sparse_threshold=0)

    ridge = GridSearchCV(
        Pipeline([("prep", poly_prep()), ("model", Ridge().set_fit_request(sample_weight=True))]),
        {"model__alpha": [1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0]},
        cv=inner, scoring=weighted_rmse, n_jobs=-1,
    )
    lasso = GridSearchCV(
        Pipeline([("prep", poly_prep()), ("model", Lasso(max_iter=50_000, random_state=random_state).set_fit_request(sample_weight=True))]),
        {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1.0, 3.0]},
        cv=inner, scoring=weighted_rmse, n_jobs=-1,
    )
    forest = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUM_COLS), ("cat", onehot(), CAT_COLS)])),
        ("model", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=10, max_features=0.8, n_jobs=-1, random_state=random_state,
        ).set_fit_request(sample_weight=True)),
    ])
    boosting = GridSearchCV(
        Pipeline([
            ("prep", ColumnTransformer([
                ("num", "passthrough", NUM_COLS),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                       encoded_missing_value=np.nan, max_categories=200), CAT_COLS),
            ])),
            ("model", HistGradientBoostingRegressor(
                categorical_features=[3, 4], max_iter=400, early_stopping=False,
                min_samples_leaf=20, random_state=random_state,
            ).set_fit_request(sample_weight=True)),
        ]),
        {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]},
        cv=inner, scoring=weighted_rmse, n_jobs=-1,
    )
    return {
        "Weighted least squares": (wls, NUM_COLS + ["Ft"], False),
        "Ridge, polynomial degree 2": (ridge, NUM_COLS + CAT_COLS, True),
        "Lasso, polynomial degree 2": (lasso, NUM_COLS + CAT_COLS, True),
        "Random forest": (forest, NUM_COLS + CAT_COLS, False),
        "Gradient boosting (histogram)": (boosting, NUM_COLS + CAT_COLS, True),
    }


def _describe_fit(est) -> tuple[str, float]:
    """Chosen hyperparameters and, for Lasso, the number of non-zero coefficients."""
    if not hasattr(est, "best_params_"):
        return "fixed", np.nan
    params = "; ".join(f"{k.split('__')[-1]}={v}" for k, v in est.best_params_.items())
    model = est.best_estimator_.named_steps["model"]
    nonzero = float(np.sum(model.coef_ != 0)) if model.__class__.__name__ == "Lasso" else np.nan
    return params, nonzero


def grouped_cv_comparison(
    eea_2015: pd.DataFrame, n_splits: int = 5, inner_splits: int = 3, random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested GroupKFold comparison of linear, penalised polynomial and tree models.

    Returns (fold-level results, summary with mean and standard deviation across folds).
    """
    from sklearn import config_context

    with config_context(enable_metadata_routing=True):
        return _grouped_cv(eea_2015, n_splits, inner_splits, random_state)


def _grouped_cv(eea_2015, n_splits, inner_splits, random_state):
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    d, _, _, _ = prepare_vehicle_model_frame(eea_2015)
    d = d.reset_index(drop=True)
    groups = d["Cn"].to_numpy()
    outer = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    models = _candidate_models(random_state, inner_splits)
    records = []
    for fold, (tr, te) in enumerate(outer.split(d, groups=groups), start=1):
        train, test = d.iloc[tr], d.iloc[te]
        overlap = len(set(train["Cn"]) & set(test["Cn"]))
        base = np.repeat(np.average(train["co2"], weights=train["weight"]), len(test))
        fitted = {"Weighted mean baseline": (base, "fixed", np.nan)}
        for name, (template, cols, tuned) in models.items():
            est = clone(template)
            fit_kw = {"sample_weight": train["weight"].to_numpy()}
            if tuned:
                fit_kw["groups"] = groups[tr]
            est.fit(train[cols], train["co2"], **fit_kw)
            params, nonzero = _describe_fit(est)
            fitted[name] = (est.predict(test[cols]), params, nonzero)
        for name, (pred, params, nonzero) in fitted.items():
            m = weighted_metrics(test["co2"], pred, test["weight"])
            records.append({
                "fold": fold, "model": name,
                "weighted_RMSE_g_km": m[0], "weighted_MAE_g_km": m[1], "weighted_R2": m[2],
                "RMSE_g_km": m[3], "MAE_g_km": m[4], "R2": m[5],
                "selected_hyperparameters": params, "lasso_nonzero_coefficients": nonzero,
                "train_rows": len(train), "test_rows": len(test),
                "test_commercial_names": int(test["Cn"].nunique()),
                "train_test_commercial_name_overlap": overlap,
            })
    folds = pd.DataFrame(records)
    metric_cols = ["weighted_RMSE_g_km", "weighted_MAE_g_km", "weighted_R2", "RMSE_g_km", "MAE_g_km", "R2"]
    summary = folds.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index().sort_values("weighted_RMSE_g_km_mean").reset_index(drop=True)
    summary["n_folds"] = n_splits
    summary["cv_design"] = (
        f"GroupKFold by commercial name, {n_splits} outer folds; hyperparameters by inner "
        f"{inner_splits}-fold GroupKFold; random_state={random_state}; registration-weighted fit and metrics"
    )
    return folds, summary
