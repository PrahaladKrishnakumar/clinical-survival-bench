"""Runs the package on one dataset and one design. Usage: study.py dataset design [cores]"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

import clinical_survival_bench as csb

F = csb.Feature
B = lambda n: F(n, kind="binary")
N = lambda n, **k: F(n, kind="nominal", **k)
O = lambda n, l: F(n, kind="ordinal", levels=l)
HERE = Path(os.environ.get("EXT", "validation_output"))
SETS = dict(
    aids=(365, [F("age", spline=True), N("sex"), N("route"), F("diag_day")], 11),
    lung=(24, [F("age", spline=True), N("sex"), O("stage", ["I", "II", "III", "IV"])], 12),
    colorectal=(24, [F("age", spline=True), N("sex"), O("stage", ["I", "II", "III"])], 12),
    wilms=(730, [F("age_months", spline=True), O("stage", ["1", "2", "3", "4"]), B("unfavourable")], 11),
    pbc=(
        1095,
        [
            F("age"),
            N("sex"),
            O("edema", ["0.0", "0.5", "1.0"]),
            F("bili", transform="log"),
            F("albumin"),
            F("protime", transform="log"),
            F("platelet"),
            O("stage", ["1", "2", "3", "4"]),
        ],
        12,
    ),
    colon_trial=(
        1095,
        [
            F("age", spline=True),
            B("sex"),
            B("obstruct"),
            B("perfor"),
            B("adhere"),
            F("nodes", transform="log2p1"),
            O("differ", ["well", "moderate", "poor"]),
            O("extent", ["1", "2", "3", "4"]),
            B("surg"),
            N("rx"),
        ],
        12,
    ),
    flchain=(
        1826,
        [
            F("age", spline=True),
            N("sex"),
            F("kappa", transform="log"),
            F("lam", transform="log"),
            F("creatinine", transform="log"),
            B("mgus"),
        ],
        11,
    ),
    veteran=(
        90,
        [F("age"), F("karno"), F("diagtime", transform="log2p1"), N("celltype"), B("prior"), N("trt")],
        12,
    ),
)


def data(name):
    h, f, _ = SETS[name]
    d = pd.read_csv(
        HERE / "tab" / f"{name}.csv", dtype={x.name: str for x in f if x.kind in ("nominal", "ordinal")}
    )
    return csb.SurvivalData(d, f, missing="impute"), h


def design(d, h, kind):
    return dict(
        cross=lambda: csb.cross_cohort(d),
        split=lambda: csb.split(d, h, combine=len(d.cohorts) > 1),
        curve=lambda: csb.learning_curve(
            d, h, sizes=tuple(map(int, os.environ.get("SIZES", "50,100,200").split(","))), include_others=True
        ),
    )[kind]()


def models(name):
    m = [x.name for x in csb.get_models("all")]
    return m if SETS[name][2] == 12 else [x for x in m if x != "TabICL"]


if __name__ == "__main__":
    name, kind = sys.argv[1:3]
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    d, h = data(name)
    t = time.time()
    out = HERE / "res" / f"{name}_{kind}"
    out.mkdir(parents=True, exist_ok=True)
    b = csb.Benchmark(
        d, design(d, h, kind), h, models=models(name), cache=HERE / "cache" / f"{name}_{kind}", jobs=jobs
    )
    (out / "plan.md").write_text(b.plan())
    r = b.run()
    r.save(out)
    print(r.answer())
    print("SECONDS", round(time.time() - t))
