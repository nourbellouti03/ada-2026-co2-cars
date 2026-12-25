from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
MODELS = ROOT / "outputs" / "models"

EU27_LABEL = "European Union - 27 countries (from 2020)"
FRANCE_LABEL = "France"

EUROSTAT_WORKBOOK = RAW / "eurostat_road_eqr_carpda_custom_2026-11-15.xlsx"
EEA_2015_FILE = RAW / "eea_fr_2015_final.csv"
EEA_YEAR_FILES = {
    2015: EEA_2015_FILE,
    2016: RAW / "data_2016_fr.csv",
    # The original 2024 EEA file (data2024fr.csv, about 434 MB) is above
    # GitHub's 100 MB limit. The pipeline reads a lossless column extract built
    # by scripts/make_2024_extract.py; see README, section "Data sources".
    2024: RAW / "data2024fr_extract.csv.gz",
}
EEA_2024_ORIGINAL_FILE = RAW / "data2024fr.csv"
EEA_2024_EXTRACT_FILE = EEA_YEAR_FILES[2024]
EEA_INDICATOR_FILE = RAW / "eea_sdg_13_31_2000-2025_provisional.csv"

for folder in [PROCESSED, TABLES, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)
