"""Download three public breast cancer cohorts and make one table with the same columns.

No patient data is in this package. The data comes from its public sources when you call
`load_breast_cancer`:

- Rotterdam and GBSG2: the R package `survival`, as CSV files in the Rdatasets collection.
- METABRIC: cBioPortal, study `brca_metabric` (Open Database License, credit is necessary).
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SurvivalData
from .features import Feature

RDATASETS = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/{}.csv"
CBIOPORTAL = (
    "https://www.cbioportal.org/api/studies/brca_metabric/clinical-data"
    "?clinicalDataType={}&projection=SUMMARY&pageSize=10000000&pageNumber=0"
)
SOURCES = {
    "rotterdam.csv": RDATASETS.format("rotterdam"),
    "gbsg.csv": RDATASETS.format("gbsg"),
    "metabric_PATIENT.json": CBIOPORTAL.format("PATIENT"),
    "metabric_SAMPLE.json": CBIOPORTAL.format("SAMPLE"),
}
# Version of 2026-12-27, used for the published results. Checksum of the finished table.
PATIENTS = {"Rotterdam": 2982, "GBSG2": 686, "METABRIC": 1803}
CHECKSUM = "7625547475cd7a89ad9a68036ffd05acc541e9974636f4ebb31aaab45352d5d7"

CREDIT = """Data credit
- METABRIC: Curtis et al., Nature 2012; Pereira et al., Nature Communications 2016; Rueda et al.,
  Nature 2019. From cBioPortal (Cerami et al. 2012; Gao et al. 2013; de Bruijn et al. 2023), Open
  Database License.
- Rotterdam: Royston and Altman, BMC Medical Research Methodology 2013. GBSG2: Schumacher et al.,
  Journal of Clinical Oncology 1994. From the R package `survival`."""


def cache_folder() -> Path:
    """Default folder for the downloaded files. Change it with the variable CSB_DATA."""
    return Path(os.environ.get("CSB_DATA") or Path.home() / ".cache" / "clinical_survival_bench")


def _download(name: str, folder: Path) -> Path:
    file = folder / name
    if file.exists():
        return file
    folder.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SOURCES[name], headers={"User-Agent": "clinical-survival-bench"})
    try:
        with urllib.request.urlopen(request, timeout=300) as answer:
            content = answer.read()
    except OSError as error:
        raise RuntimeError(
            f"Could not download {name} from {SOURCES[name]} ({error}). "
            f"You can download it with a browser and save it as {file}."
        ) from error
    part = file.with_name(f"{name}.{os.getpid()}.part")
    part.write_bytes(content)
    part.replace(file)
    return file


def _size_group(mm):
    return np.select([mm <= 20, mm <= 50], ["<=20", "20-50"], ">50")


def _rotterdam(folder):
    r = pd.read_csv(_download("rotterdam.csv", folder))
    # Some patients died after the end of the relapse follow-up. They are censored at that end.
    late = (r.recur == 0) & (r.death == 1) & (r.dtime > r.rtime)
    return pd.DataFrame(
        {
            "dataset": "Rotterdam",
            "id": "R" + r.pid.astype(str),
            "age": r.age,
            "meno": r.meno,
            "size": r["size"],
            "grade3": (r.grade == 3) * 1,
            "nodes": r.nodes,
            "er_pos": (r.er >= 10) * 1,
            "er_pos20": (r.er >= 20) * 1,
            "pr_pos": (r.pgr >= 10) * 1,
            "hormon": r.hormon,
            "chemo": r.chemo,
            "time": r.rtime,
            "event": np.where(r.recur == 1, 1, np.where(late, 0, r.death)),
            "time_lib": np.where(r.recur == 1, r.rtime, r.dtime),
            "event_lib": np.maximum(r.recur, r.death),
            "relapse": r.recur,
        }
    )


def _gbsg2(folder):
    g = pd.read_csv(_download("gbsg.csv", folder))
    return pd.DataFrame(
        {
            "dataset": "GBSG2",
            "id": "G" + g.pid.astype(str),
            "age": g.age,
            "meno": g.meno,
            "size": _size_group(g["size"]),
            "grade3": (g.grade == 3) * 1,
            "nodes": g.nodes,
            "er_pos": (g.er >= 10) * 1,
            "er_pos20": (g.er >= 20) * 1,
            "pr_pos": (g.pgr >= 10) * 1,
            "hormon": g.hormon,
            "chemo": np.nan,
            "time": g.rfstime,
            "event": g.status,
            "time_lib": g.rfstime,
            "event_lib": g.status,
            "relapse": np.nan,
        }
    )


def _metabric(folder, complete=True):
    """METABRIC patients and the selection steps. complete=False keeps patients with empty cells."""

    def table(kind):
        rows = pd.DataFrame(json.loads(_download(f"metabric_{kind}.json", folder).read_bytes()))
        return rows.pivot(index="patientId", columns="clinicalAttributeId", values="value")

    m, sample = table("PATIENT"), table("SAMPLE")
    m = m.join(sample[[c for c in sample if c not in m]])
    flow = [("all patients", len(m))]
    needed = ["OS_MONTHS", "RFS_MONTHS", "VITAL_STATUS", "HORMONE_THERAPY"]
    m = m[m[needed].notna().all(axis=1)]
    flow.append(("survival and treatment known", len(m)))
    m = m[m.TUMOR_STAGE.astype(float).ne(4)]
    flow.append(("not stage 4", len(m)))
    m = m[~m.CANCER_TYPE_DETAILED.str.contains("Angiosarcoma")]
    flow.append(("not angiosarcoma", len(m)))

    def number(column):
        return pd.to_numeric(m[column])

    relapse = m.RFS_STATUS.str.startswith("1")
    dead = m.VITAL_STATUS.str.startswith("Died")
    er = m.ER_IHC.map({"Positve": 1, "Negative": 0})  # the source has this spelling
    er = er.fillna(m.ER_STATUS.map({"Positive": 1, "Negative": 0}))
    size = number("TUMOR_SIZE")
    out = pd.DataFrame(
        {
            "dataset": "METABRIC",
            "id": m.index,
            "age": number("AGE_AT_DIAGNOSIS"),
            "meno": (m.INFERRED_MENOPAUSAL_STATE == "Post") * 1,
            "size_mm": size,
            "size": pd.Series(_size_group(size), index=m.index).where(size.notna()),
            "grade3": number("GRADE").map({1: 0, 2: 0, 3: 1}),
            "nodes": number("LYMPH_NODES_EXAMINED_POSITIVE"),
            "er_pos": er,
            "er_pos20": er,
            "pr_pos": (m.PR_STATUS == "Positive") * 1,
            "hormon": (m.HORMONE_THERAPY == "YES") * 1,
            "chemo": (m.CHEMOTHERAPY == "YES") * 1,
            "time": number("RFS_MONTHS") * 30.4375,
            "event": (relapse | dead) * 1,
            "relapse": relapse * 1,
        }
    )
    out["time_lib"], out["event_lib"] = out.time, out.event
    out = out[out.time > 0]
    flow.append(("follow-up above 0", len(out)))
    if not complete:
        return out, flow
    out = out.dropna(subset=["size", "grade3", "nodes", "er_pos"])
    flow.append(("no empty cell in the shared columns", len(out)))
    return out, flow


def breast_cancer_table(folder: str | Path | None = None) -> pd.DataFrame:
    """One table of Rotterdam, GBSG2 and METABRIC: 5,471 patients, times in days.

    The event is the first relapse, or death from any cause (relapse-free survival). The files are
    kept in `folder`, thus the second call needs no internet.
    """
    folder = Path(folder) if folder else cache_folder()
    metabric, flow = _metabric(folder)
    rotterdam = _rotterdam(folder)
    table = pd.concat([rotterdam, _gbsg2(folder), metabric[rotterdam.columns]], ignore_index=True)
    table.attrs["metabric_selection"] = flow
    found = table.groupby("dataset").size().to_dict()
    if found != PATIENTS or table_checksum(table) != CHECKSUM:
        warnings.warn(
            f"The data is not the same as the version of 2026-12-27 (now {found}, then {PATIENTS}). "
            "A source changed. The results can be different from the published results.",
            stacklevel=2,
        )
    return table


def table_checksum(table: pd.DataFrame) -> str:
    """Checksum that does not change with small rounding differences between computers."""
    text = table.to_csv(index=False, float_format="%.6g", lineterminator="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def breast_cancer_features() -> list[Feature]:
    """The six factors that all three cohorts have, as in the published study."""
    return [
        Feature("age", spline=(36, 50, 60, 75)),
        Feature("nodes", transform="log2p1"),
        Feature("size", kind="ordinal", levels=["<=20", "20-50", ">50"]),
        Feature("grade3", kind="binary"),
        Feature("er_pos", kind="binary"),
        Feature("hormon", kind="binary"),
    ]


def load_breast_cancer(folder: str | Path | None = None) -> SurvivalData:
    """Rotterdam, GBSG2 and METABRIC, ready for a benchmark. The time unit is days.

    Downloads approximately 15 MB at the first call. Read `clinical_survival_bench.datasets.CREDIT` before you
    publish results: the sources need credit.
    """
    return SurvivalData(breast_cancer_table(folder), breast_cancer_features(), cohort="dataset")
