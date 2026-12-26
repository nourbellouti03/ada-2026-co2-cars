# New passenger-car CO2 emissions in France

Reproducible technical pipeline for studying changes in the powertrain mix and
vehicle-level CO2 characteristics of newly registered passenger cars.

Video: [recording.mp4](recording.mp4) (about 14 minutes)

## Main result (2015-2024)

Fleet-average CO2 of new cars registered in France, WLTP-equivalent g/km
(2015 converted from NEDC with the TNO approximation; tables
`outputs/tables/paper_powertrain_contributions_2015_2024.csv` and
`outputs/tables/paper_segment_contributions_2015_2024.csv`):

| TNO scenario | 2015 | 2024 | Change | Powertrain mix | Within powertrain | Segment mix | Within segment |
|---|---:|---:|---:|---:|---:|---:|---:|
| -20 % | 130.8 | 94.1 | -36.7 | -33.7 | -3.0 | -0.8 | -35.9 |
| Central | 135.8 | 94.1 | -41.6 | -34.1 | -7.5 | -0.6 | -41.0 |
| +20 % | 140.7 | 94.1 | -46.6 | -34.5 | -12.0 | -0.5 | -46.1 |

In the central scenario, the shift in the powertrain mix (mainly towards
battery-electric and petrol hybrid cars, away from conventional diesel)
accounts for about 34 of the 42 g/km fall. Across k-means vehicle segments, the
fall is almost entirely within segments, not from changes in segment shares.

## Data sources

- Eurostat `road_eqr_carpda` workbook: France and EU-27 annual registrations by
  motor energy, 2013–2025.
- EEA final vehicle-level CSVs for France: 2015 (`eea_fr_2015_final.csv`), 2016
  (`data_2016_fr.csv`) and 2024 (`data2024fr_extract.csv.gz`, a lossless column extract of the 434 MB `data2024fr.csv`; see `SOURCES.md`). The 2024 input is read
  in chunks. Its 65,636 lines that appear to contain 38 comma-separated pieces
  have a comma inside a quoted `T` value (for example, `"XPA1F(EU,M)"`); a
  standards-compliant CSV parser reads all of them as the declared 37 columns.
- EEA SDG indicator 13.31, country-level annual values for 2000–2025.

The Eurostat workbook contains 416 blank geography placeholders (`:` or
`Special value`) across its category/year grid. They are retained as missing
geography keys, reported in `eurostat_source_quality.csv`, and never assigned a
country or registration count.

The EEA rows are selected for France and final status (`F`). Preparation keeps
all source rows in the raw files and records missing values, duplicate IDs,
invalid weights, status/country/year checks, and variable coverage. Negative
weights and negative emissions are excluded from the relevant weighted
statistic and remain visible in the quality tables. Zero CO2 values are valid.
The source EEA powertrain labels are mapped to Eurostat leaf categories; legacy
and unknown labels remain explicitly unmatched or grouped under other energy.

## Measurement protocols and analysis scope

- 2015 and 2016 detailed EEA emissions use NEDC. Their symmetric Kitagawa
  decomposition separates market-mix and within-powertrain changes.
- 2024 detailed EEA emissions use WLTP. Do not interpret a direct 2015–2024
  difference as technological progress.
- The EEA SDG indicator is a separate annual product. The project keeps its
  official observation status and measurement-protocol caveats.
- The Eurostat fixed-2024-intensity calculation is a composition counterfactual:
  it applies 2024 WLTP powertrain intensities to different registration mixes.
  It is not an observed historical emissions series.
- EEA and Eurostat registration totals are compared but never forced to match.

## Set up and run

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py
```

The pipeline runs preparation, descriptive analysis, vehicle-level models and
robustness checks (including the TNO-based 2015/2016-2024 decomposition and
k-means segments). It uses only the versioned files in `data/raw` and does not
need network access.

Measured run time of `python run_project.py`: about 3-4 minutes (190 s in a
fresh clone with a new virtual environment, 247 s in the working copy; Windows
11, Python 3.14). Installing the requirements takes a few extra minutes.

To run one stage:

```bash
python scripts/prepare_data.py
python scripts/run_analysis.py
python scripts/run_models.py
python scripts/run_robustness.py
```

To run the automated checks:

```bash
python -m pytest
```

The notebooks in `notebooks/` run the same individual stages from top to
bottom. They can be executed with `jupyter nbconvert --to notebook
--execute --inplace notebooks/01_data_preparation.ipynb` (and likewise for the
other numbered notebooks).

## Where to find each result

Figures and tables of `paper/main.tex`, in the order they appear:

| Paper item | File in `outputs/` | Produced by |
|---|---|---|
| Figure: official average CO2, France (`fig:indicator`) | `figures/eea_co2_indicator_france.png` (data: `tables/eea_co2_indicator_france.csv`) | `scripts/run_analysis.py` |
| Table: data used (`tab:data`) | `tables/eea_source_quality.csv` | `scripts/prepare_data.py` |
| Figure: powertrain shares 2015, 2016, 2024 (`fig:mix`) | `figures/tno_01_evolution_mix_motorisations.pdf` / `.png` (data: `tables/tno_hev_reclassified_market_shares.csv`) | `scripts/run_robustness.py` |
| Figure: powertrain vs segment decomposition 2015-2024 (`fig:twolenses`) | `figures/decomposition_powertrain_vs_segment_2015_2024.pdf` / `.png` | `scripts/run_robustness.py` |
| Table: decomposition by powertrain 2015-2024 (`tab:powertrain`) | `tables/paper_powertrain_contributions_2015_2024.csv` (hybrid check: `tables/tno_hev_flagged_vs_eurostat.csv`) | `scripts/run_robustness.py` |
| Figure: choice of k for k-means (`fig:kselection`) | `figures/kmeans_k_selection.png` (data: `tables/kmeans_k_selection.csv`) | `scripts/run_robustness.py` |
| Table: k-means segments and contributions (`tab:segments`) | `tables/paper_segment_contributions_2015_2024.csv`, `tables/kmeans_tno_2015_2024_segment_profiles.csv` | `scripts/run_robustness.py` |
| Figure: grouped cross-validation (`fig:cv`) | `figures/model_groupkfold_cv.png` | `scripts/run_models.py` |

The TNO conversion and the full-hybrid reclassification are described in
`outputs/tables/tno_methodology_note.md`.

## Technical methods

- Eurostat category shares use the non-overlapping detailed categories and the
  official `Total` as denominator. Coverage is reported explicitly.
- EEA intensity, mass, power and displacement means are weighted by
  registrations. Protocol-specific coverage is reported separately.
- Vehicle distributions include medians, quartiles, ranges and Tukey outlier
  flags. Outlier flags do not remove rows from the main estimates.
- Vehicle-level models use 2015 NEDC observations and hold out commercial model
  names as groups. OLS, registration-weighted least squares and a weighted
  Random Forest report R2, RMSE and MAE. The Random Forest reports impurity and
  weighted permutation importance; results are predictive associations, not
  causal effects.
- Robustness outputs compare alternate powertrain groupings, weighted and
  unweighted means, IQR-screened sensitivity estimates, and rare-category
  pooling. Every sensitivity is labelled separately from the main estimate.

## Project layout

```text
data/raw/             Original source files; never rewritten by the pipeline
data/processed/       Parsed Eurostat tables and harmonised EEA summaries
src/                  Reusable ingestion, cleaning, analysis and plotting code
scripts/              Preparation, descriptive, model and robustness stages
notebooks/            Executable stage notebooks
outputs/tables/       Quality audits, summaries, decompositions and metrics
outputs/figures/      Generated charts
outputs/models/       Model metrics, coefficients and importance tables
tests/                Automated reproducibility and data-integrity checks
```

Key outputs include `eea_source_quality.csv`, `eea_vehicle_distributions.csv`,
`eea_powertrain_characteristics.csv`, Eurostat France/EU-27 share tables,
`kitagawa_2015_2016_summary.csv`, model test metrics and robustness tables.
