"""Folders and data for all studies. Change the folders with the two variables below."""

import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

from clinical_survival_bench.datasets import breast_cancer_table, cache_folder  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = cache_folder()  # downloaded files; variable CSB_DATA
OUT = Path(os.environ.get("STUDY_OUTPUT", HERE / "output"))  # new tables, figures and stored models
JOBS = int(os.environ.get("STUDY_JOBS", os.cpu_count() or 1))
YR = 365.25
DS = ["Rotterdam", "GBSG2", "METABRIC"]


def folder(name):
    """Output folder of one study, and its folder for stored models."""
    out = OUT / name
    (out / "cache").mkdir(parents=True, exist_ok=True)
    return out, out / "cache"


def table():
    """The 5,471 patients, in the same form as in the published studies."""
    file = DATA / "combined_breast_3_datasets.csv"
    if not file.exists():
        breast_cancer_table(DATA).to_csv(file, index=False)
    import pandas as pd

    return pd.read_csv(file)
