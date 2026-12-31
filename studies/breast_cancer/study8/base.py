"""Shared parts of study 8. It uses the functions of study 7 and its own output folder."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.append(str(Path(__file__).resolve().parents[1] / "study7"))
from common import *

T, W = (str(x) for x in folder("8_stronger_checks"))
T += "/"  # new tables, stored repeats
NEW7 = str(OUT / "7_after_review") + "/"  # tables of study 7


def rotterdam():
    r = pd.read_csv(DATA / "rotterdam.csv")
    r.index = "R" + r.pid.astype(str)
    return r


def gbsg():
    g = pd.read_csv(DATA / "gbsg.csv")
    g.index = "G" + g.pid.astype(str)
    return g


def metabric(kind):
    """clinical table of METABRIC; kind: PATIENT or SAMPLE"""
    rows = pd.DataFrame(json.loads((DATA / f"metabric_{kind}.json").read_bytes()))
    return rows.pivot(index="patientId", columns="clinicalAttributeId", values="value")
