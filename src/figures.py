from __future__ import annotations

from pathlib import Path
import os
import tempfile
import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "co2cars-matplotlib-cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES


def _save(fig, name: str, out_dir: Path = FIGURES) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_market_shares(shares: pd.DataFrame, geo: str, filename: str) -> Path:
    d = shares[shares["geo"].eq(geo)].copy()
    focus = [
        "Petrol - conventional", "Diesel - conventional", "Petrol - full hybrid",
        "Battery electric", "Petrol - plug-in hybrid", "Diesel - full hybrid",
        "Diesel - plug-in hybrid",
    ]
    p = d[d["powertrain"].isin(focus)].pivot_table(
        index="year", columns="powertrain", values="market_share_pct", aggfunc="first"
    ).sort_index()
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for c in focus:
        if c in p.columns:
            ax.plot(p.index, p[c], marker="o", linewidth=2, markersize=3.5, label=c)
    ax.set_title(f"New passenger-car registrations by powertrain — {geo}", pad=14, weight="bold")
    ax.set_xlabel("Registration year")
    ax.set_ylabel("Share of total registrations (%)")
    ax.set_xlim(int(p.index.min()), int(p.index.max()))
    ax.grid(axis="y", alpha=.25)
    ax.legend(ncol=2, frameon=False, fontsize=8.5, loc="upper left")
    return _save(fig, filename)


def plot_eea_indicator(indicator: pd.DataFrame, filename: str = "eea_co2_indicator_france.png") -> Path:
    d = indicator[indicator["geo_label"].eq("France")].copy()
    d = d.dropna(subset=["time", "obs_value"]).sort_values("time")
    d["time"] = d["time"].astype(int)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    # The EEA SDG series harmonises pre-2020 NEDC values into WLTP-equivalent
    # values for 2017–2019. The 2020 test-protocol transition still merits a note.
    ax.plot(d["time"], d["obs_value"], color="#1f77b4", linewidth=2.4, marker="o", markersize=4)
    ax.axvline(2016.5, color="#cc7a00", linestyle="--", linewidth=1.4, label="NEDC / WLTP-equivalent series break")
    for _, row in d[d["obs_status"].astype(str).str.strip().ne("")].iterrows():
        ax.annotate(str(row["obs_status"]), (row["time"], row["obs_value"]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_title("Average CO₂ emissions of new passenger cars — France", pad=14, weight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average CO₂ emissions (g/km)")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, loc="upper right")
    ax.text(.01, -.20,
            "Source: EEA SDG 13.31. 2017–2019 values are converted to WLTP-equivalent values; 2025 is provisional (P).",
            transform=ax.transAxes, fontsize=8, color="#555555")
    return _save(fig, filename)


def plot_eea_2024_motorisation(summary: pd.DataFrame, filename: str = "eea_2024_emissions_by_powertrain.png") -> Path:
    d = summary[summary["Year"].eq(2024)].copy()
    d = d.dropna(subset=["WLTP_mean"])
    d = d[d["WLTP_reg"].gt(0) & d["WLTP_mean"].gt(0)].sort_values("WLTP_mean")
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(d["Motorisation_clean"], d["WLTP_mean"])
    ax.set_title("Registration-weighted WLTP emissions by powertrain — France, 2024", pad=14, weight="bold")
    ax.set_xlabel("Average specific CO₂ emissions (g/km, WLTP)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=.25)
    for y, x in enumerate(d["WLTP_mean"]):
        ax.text(x + 1.2, y, f"{x:.1f}", va="center", fontsize=8)
    return _save(fig, filename)


def plot_decomposition(summary_row: pd.DataFrame, filename: str = "kitagawa_decomposition_2015_2016.png", year0: int = 2015, year1: int = 2016, protocol: str = "NEDC", group_label: str = "powertrain") -> Path:
    r = summary_row.iloc[0]
    vals = [r["mix_effect_g_km"], r["within_effect_g_km"], r["total_change_g_km"]]
    labels = ["Mix effect", f"Within-{group_label} effect", "Total change"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bars = ax.bar(labels, vals)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_title(f"Symmetric decomposition of {protocol} mean - France, {year0}-{year1}", pad=14, weight="bold")
    ax.set_ylabel("Contribution to change in average CO₂ (g/km)")
    ax.grid(axis="y", alpha=.25)
    ax.tick_params(axis="x", rotation=10)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + (0.04 if v >= 0 else -0.10), f"{v:+.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.text(.01, -.24, f"Both years use the {protocol} protocol; mix and within effects sum to the total change.",
            transform=ax.transAxes, fontsize=8, color="#555555")
    return _save(fig, filename)


def plot_model_metrics(metrics: pd.DataFrame, filename: str = "model_test_metrics.png") -> Path:
    d = metrics.copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6))
    axes[0].bar(d["model"], d["weighted_RMSE_g_km"])
    axes[0].set_title("Weighted test RMSE")
    axes[0].set_ylabel("g/km (lower is better)")
    axes[1].bar(d["model"], d["weighted_R2"])
    axes[1].set_title("Weighted test R²")
    axes[1].set_ylabel("Weighted R² (higher is better)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Vehicle-level prediction — France, 2015 (models held out by name)", weight="bold")
    return _save(fig, filename)


def plot_feature_importance(importance: pd.DataFrame, filename: str = "rf_feature_importance.png") -> Path:
    d = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    ax.barh(d["feature_group"], d["importance"])
    ax.set_title("Random-forest feature importance — France, 2015", pad=14, weight="bold")
    ax.set_xlabel("Aggregated impurity-based importance")
    ax.grid(axis="x", alpha=.25)
    return _save(fig, filename)


def plot_mix_counterfactual(summary: pd.DataFrame, filename: str = "fixed_2024_intensity_market_mix_counterfactual.png") -> Path:
    d = summary[summary["geo"].eq("France")].sort_values("year")
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    labels = [str(int(y)) for y in d["year"]]
    bars = ax.bar(labels, d["counterfactual_mean_g_km"])
    ax.set_title("Market-mix counterfactual with fixed 2024 WLTP intensities", pad=14, weight="bold")
    ax.set_ylabel("Simulated mean emissions (g/km)")
    ax.set_xlabel("Eurostat market-share year")
    ax.grid(axis="y", alpha=.25)
    for bar, v in zip(bars, d["counterfactual_mean_g_km"]):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
    ax.text(.01, -.25,
            "Counterfactual only: each year's shares are applied to 2024 EEA WLTP powertrain means; only matched categories are renormalised.",
            transform=ax.transAxes, fontsize=8, color="#555555")
    return _save(fig, filename)


def plot_fuel_family_shares(fuel_family: pd.DataFrame, geo: str, filename: str) -> Path:
    d = fuel_family[fuel_family["geo"].eq(geo)].copy()
    p = d.pivot_table(index="year", columns="fuel_family", values="market_share_pct", aggfunc="first").sort_index()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for c in ["Petrol energy family (incl. hybrids)", "Diesel energy family (incl. hybrids)", "Alternative energy family"]:
        if c in p.columns:
            ax.plot(p.index, p[c], marker="o", linewidth=2.2, markersize=4, label=c)
    ax.set_title(f"New passenger-car registrations by broad fuel family — {geo}", pad=14, weight="bold")
    ax.set_xlabel("Registration year")
    ax.set_ylabel("Share of total registrations (%)")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, fontsize=8.5)
    if not d.empty:
        years = sorted(d["year"].dropna().unique())
        if len(years) and min(years) > 2013:
            ax.text(.01, -.19, f"Source category breakdown is available from {int(min(years))} in this extract.",
                    transform=ax.transAxes, fontsize=8, color="#555555")
    return _save(fig, filename)


def plot_eea_vehicle_distribution(distributions: pd.DataFrame, variable: str, filename: str) -> Path:
    """Plot median and IQR by powertrain and year; do not suppress outliers."""
    d = distributions[distributions["variable"].eq(variable)].copy()
    years = sorted(d["year"].dropna().unique())
    if d.empty or not years:
        return None
    fig, axes = plt.subplots(1, len(years), figsize=(5.2 * len(years), 6.0), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, year in zip(axes, years):
        part = d[d["year"].eq(year)].sort_values("median")
        y = np.arange(len(part))
        left = part["median"] - part["q1"]
        right = part["q3"] - part["median"]
        ax.errorbar(part["median"], y, xerr=np.vstack([left, right]), fmt="o", capsize=3, color="#2878a5")
        ax.set_yticks(y, part["powertrain"])
        ax.set_title(str(int(year)))
        ax.set_xlabel(variable.replace("_", " "))
        ax.grid(axis="x", alpha=.25)
    fig.suptitle(f"Vehicle-level distributions by powertrain — median and interquartile range ({variable})", weight="bold")
    fig.tight_layout()
    return _save(fig, filename)


def plot_cv_comparison(summary: pd.DataFrame, filename: str = "model_groupkfold_cv.png") -> Path:
    d = summary.sort_values("weighted_RMSE_g_km_mean", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, metric, title in [(axes[0], "weighted_RMSE_g_km", "Weighted RMSE (g/km, lower is better)"),
                              (axes[1], "weighted_R2", "Weighted R² (higher is better)")]:
        ax.barh(d["model"], d[f"{metric}_mean"], xerr=d[f"{metric}_std"], capsize=3)
        ax.set_title(title)
        ax.grid(axis="x", alpha=.25)
    axes[1].set_yticklabels([])
    fig.suptitle("Grouped 5-fold cross-validation by commercial model — France, 2015 (NEDC)", weight="bold")
    fig.text(.01, -.02, "Bars: mean across outer folds; error bars: one standard deviation across folds.",
             fontsize=8, color="#555555")
    return _save(fig, filename)


def plot_kmeans_selection(table: pd.DataFrame, filename: str = "kmeans_k_selection.png") -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    axes[0].plot(table["k"], table["weighted_inertia"], marker="o")
    axes[0].axvline(table["elbow_k"].iloc[0], color="#888888", linestyle="--", label="elbow")
    axes[0].set_title("Elbow: registration-weighted inertia")
    axes[1].plot(table["k"], table["silhouette_weighted_sample"], marker="o")
    axes[1].axvline(table["silhouette_k"].iloc[0], color="#888888", linestyle="--", label="max silhouette")
    axes[1].set_title("Silhouette score (weighted subsample)")
    for ax in axes:
        ax.set_xlabel("Number of segments k")
        ax.grid(alpha=.25)
        ax.legend(frameon=False)
    fig.suptitle("Choosing k for k-means segments (mass, power, displacement) — France, 2015-2016", weight="bold")
    return _save(fig, filename)


TNO_SCENARIOS = ["low_minus20pct", "central", "high_plus20pct"]
TNO_COLORS = {"low_minus20pct": "#4C78A8", "central": "#222222", "high_plus20pct": "#E07B39"}


def _save_png_pdf(fig, stem: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIGURES / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return FIGURES / f"{stem}.png"


def plot_tno_mix(coverage):
    data = coverage.pivot(index="year", columns="motorisation", values="eea_share_pct").reindex([2015, 2016, 2024])
    order = [
        "Diesel - conventional", "Petrol - conventional", "Petrol - hybrid (HEV/PHEV)",
        "Battery electric", "Diesel - hybrid (HEV/PHEV)", "LPG", "E85",
        "Natural gas / biomethane", "Hydrogen / fuel cell",
    ]
    colors = ["#4C78A8", "#F2A541", "#8E6BBE", "#36A37C", "#6B8E23",
              "#D95F59", "#A87942", "#57A6C2", "#777777"]
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    bottom = np.zeros(len(data))
    for cat, color in zip(order, colors):
        vals = data[cat].to_numpy()
        ax.bar(data.index.astype(str), vals, bottom=bottom, label=cat, color=color, width=.62)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of new registrations (%)")
    ax.set_xlabel("Registration year")
    ax.set_title("Powertrain mix of new cars in France")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3, frameon=False, fontsize=8)
    fig.text(.01, .01, "2015/2016 full hybrids, recorded as petrol in the EEA files, are moved to the hybrid group.", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, .09, 1, 1))
    _save_png_pdf(fig, "tno_01_evolution_mix_motorisations")


def plot_tno_decomposition(summary):
    data = summary[summary.scenario.eq("central")].sort_values("base_year")
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    records = []
    for _, r in data.iterrows():
        year = int(r.base_year)
        records.extend([
            (f"{year}–2024 · Mix effect", r.mix_contribution_g_km, "#356A9A"),
            (f"{year}–2024 · Within effect", r.within_contribution_g_km, "#E38B3C"),
            (f"{year}–2024 · Total change", r.total_change_g_km, "#777777"),
        ])
    ypos = np.arange(len(records))[::-1]
    for y, (label, value, color) in zip(ypos, records):
        ax.barh(y, value, height=.62, color=color)
        if abs(value) < 1:
            ax.annotate(f"{value:+.2f}", (value, y), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=9, color="#333")
        else:
            ax.annotate(f"{value:+.2f}", (value, y), xytext=(-5, 0),
                        textcoords="offset points", va="center", ha="right",
                        fontsize=9, color="white")
    ax.axvline(0, color="black", linewidth=.8)
    ax.set_yticks(ypos, [r[0] for r in records])
    ax.set_xlabel("Contribution to the change in mean CO$_2$ (g/km)")
    ax.set_title("Kitagawa decomposition by powertrain, central TNO scenario")
    ax.grid(axis="x", alpha=.25)
    ax.set_axisbelow(True)
    ax.set_xlim(-48, 7)
    fig.text(.01, .01, "2015/2016: WLTP estimated from NEDC with TNO proxies; 2024: observed WLTP. The two effects add up to the total change.", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, .05, 1, 1))
    _save_png_pdf(fig, "tno_02_decomposition_kitagawa_centrale")


def plot_tno_sensitivity(summary):
    rows = []
    for base in [2015, 2016]:
        for label, column in [
            ("Total change", "total_change_g_km"),
            ("Mix effect", "mix_contribution_g_km"),
            ("Within-powertrain effect", "within_contribution_g_km"),
        ]:
            rows.append((f"{base}–2024 · {label}", base, column))
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    yvals = np.arange(len(rows))[::-1]
    offsets = {"low_minus20pct": -.16, "central": 0, "high_plus20pct": .16}
    for scenario in TNO_SCENARIOS:
        for y, (_, base, col) in zip(yvals, rows):
            r = summary[summary.base_year.eq(base) & summary.scenario.eq(scenario)].iloc[0]
            ax.scatter(r[col], y+offsets[scenario], color=TNO_COLORS[scenario], s=54, zorder=3)
    ax.axvline(0, color="#333", linewidth=.9)
    ax.set_yticks(yvals, [r[0] for r in rows])
    ax.set_xlabel("Contribution (g/km)")
    ax.set_title("Sensitivity to the NEDC-to-WLTP conversion scenario")
    ax.grid(axis="x", alpha=.25)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TNO_COLORS[s], markersize=8)
               for s in TNO_SCENARIOS]
    fig.legend(handles, ["Low (−20%)", "Central", "High (+20%)"],
               frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(.5, .99))
    fig.text(.01, .01, "2015/2016: estimated WLTP; 2024: observed WLTP, held fixed. Scenarios scale the TNO correction by ±20%.", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, .04, 1, .91))
    _save_png_pdf(fig, "tno_03_sensibilite_scenarios")


def plot_two_lenses(powertrain_summary, segment_summary, corrected_summary=None,
                    filename: str = "decomposition_powertrain_vs_segment_2015_2024.png") -> Path:
    """Mix and within effects, 2015-2024, for the two groupings side by side.

    Bars show the central TNO scenario; whiskers span the low and high scenarios.
    """
    pt = powertrain_summary[powertrain_summary["base_year"].eq(2015)].set_index("scenario")
    pt = pt.rename(columns={"mix_contribution_g_km": "mix", "within_contribution_g_km": "within",
                            "total_change_g_km": "total"})
    sg = segment_summary.set_index("scenario").rename(columns={"mix_effect_g_km": "mix",
                                                               "within_effect_g_km": "within",
                                                               "total_change_g_km": "total"})
    groups = [("By powertrain\n(EEA labels as recorded)", pt)]
    if corrected_summary is not None:
        pc = corrected_summary[corrected_summary["base_year"].eq(2015)].set_index("scenario")
        pc = pc.rename(columns={"mix_contribution_g_km": "mix", "within_contribution_g_km": "within",
                                "total_change_g_km": "total"})
        groups.append(("By powertrain\n(2015 full hybrids corrected)", pc))
    groups.append(("By size segment\n(k-means, k=4)", sg))
    parts = [("mix", "Mix effect", "#356A9A"), ("within", "Within-group effect", "#E38B3C"),
             ("total", "Total change", "#777777")]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    width = 0.26
    for gi, (_, table) in enumerate(groups):
        for pi, (col, label, color) in enumerate(parts):
            x = gi + (pi - 1) * width
            c = table.loc["central", col]
            lo, hi = sorted([table.loc["low_minus20pct", col], table.loc["high_plus20pct", col]])
            ax.bar(x, c, width=width * 0.92, color=color, label=label if gi == 0 else None)
            ax.errorbar(x, c, yerr=[[c - lo], [hi - c]], color="black", capsize=3, linewidth=0.9)
            if abs(c) >= 10:  # label inside the bar, near the zero line
                ax.text(x, -1.2 if c < 0 else 1.2, f"{c:+.1f}", ha="center",
                        va="top" if c < 0 else "bottom", fontsize=9, color="white", fontweight="bold")
            else:  # small bar: label beyond the whisker
                ax.text(x, (lo - 1.0) if c < 0 else (hi + 1.0), f"{c:+.1f}", ha="center",
                        va="top" if c < 0 else "bottom", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("Contribution to the 2015–2024 change (g/km)")
    ax.set_ylim(-52, 12)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17), fontsize=9)
    fig.tight_layout()
    return _save_png_pdf(fig, Path(filename).stem)
