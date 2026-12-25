"""Reproduce every table, figure and model of the project, in four stages.

    python run_project.py

Stages (one script per notebook): 1 data preparation, 2 descriptive analysis,
3 vehicle-level models, 4 robustness (TNO 2015/2016-2024, k-means segments),
then a technical validation of the outputs.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_data import main as prepare_main  # noqa: E402
from scripts.run_analysis import main as analysis_main  # noqa: E402
from scripts.run_models import main as models_main  # noqa: E402
from scripts.run_robustness import main as robustness_main  # noqa: E402
from scripts.validate_project import main as validation_main  # noqa: E402


def main() -> None:
    prepare_main()
    analysis_main()
    models_main()
    robustness_main()
    validation_main()


if __name__ == "__main__":
    main()
