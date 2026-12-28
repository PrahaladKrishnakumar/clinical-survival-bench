"""Checks of the download step with small made-up files. No internet is necessary."""

import json

import numpy as np
import pandas as pd
import pytest

from clinical_survival_bench import datasets


@pytest.fixture
def folder(tmp_path):
    pd.DataFrame(
        dict(pid=[1, 2, 3], age=[50, 60, 70], meno=[0, 1, 1], size=["<=20", "20-50", ">50"], grade=[2, 3, 3],
             nodes=[0, 2, 5], er=[10, 9, 30], pgr=[0, 10, 5], hormon=[0, 1, 0], chemo=[1, 0, 0],
             rtime=[100, 200, 300], recur=[1, 0, 0], dtime=[150, 200, 400], death=[1, 1, 1])
    ).to_csv(tmp_path / "rotterdam.csv")  # fmt: skip
    pd.DataFrame(
        dict(pid=[1, 2], age=[40, 55], meno=[0, 1], size=[20, 51], grade=[1, 3], nodes=[1, 2], er=[0, 20],
             pgr=[0, 10], hormon=[0, 1], rfstime=[500, 600], status=[0, 1])
    ).to_csv(tmp_path / "gbsg.csv")  # fmt: skip
    good = dict(
        OS_MONTHS="40", RFS_MONTHS="20", VITAL_STATUS="Living", HORMONE_THERAPY="YES", CHEMOTHERAPY="NO",
        RFS_STATUS="1:Recurred", INFERRED_MENOPAUSAL_STATE="Post", AGE_AT_DIAGNOSIS="61.5",
        LYMPH_NODES_EXAMINED_POSITIVE="3", ER_IHC="Positve",
    )  # fmt: skip
    tumor = dict(TUMOR_STAGE="2", CANCER_TYPE_DETAILED="Breast Cancer", ER_STATUS="Positive", TUMOR_SIZE="50",
                 GRADE="3", PR_STATUS="Negative")  # fmt: skip
    changes = {"ok": {}, "stage4": dict(TUMOR_STAGE="4"), "no_size": dict(TUMOR_SIZE=None),
               "zero": dict(RFS_MONTHS="0"), "no_time": dict(RFS_MONTHS=None)}  # fmt: skip
    for kind, base in (("PATIENT", good), ("SAMPLE", tumor)):
        rows = [
            dict(patientId=p, clinicalAttributeId=k, value=v)
            for p, change in changes.items()
            for k, v in {**base, **{k: v for k, v in change.items() if k in base}}.items()
            if v is not None
        ]
        (tmp_path / f"metabric_{kind}.json").write_text(json.dumps(rows))
    return tmp_path


def test_table_has_the_correct_patients_and_events(folder):
    with pytest.warns(UserWarning, match="not the same as the version"):
        t = datasets.breast_cancer_table(folder).set_index("id")
    assert list(t.index) == ["R1", "R2", "R3", "G1", "G2", "ok"]
    # R1 has a relapse; R2 died at the end of the relapse follow-up; R3 died later, thus censored
    assert t.event[["R1", "R2", "R3"]].tolist() == [1, 1, 0]
    assert t.event_lib["R3"] == 1 and t.time_lib["R3"] == 400
    assert t["size"].tolist() == ["<=20", "20-50", ">50", "<=20", ">50", "20-50"]
    assert t.er_pos[["R1", "R2"]].tolist() == [1, 0] and t.er_pos["ok"] == 1
    assert np.isclose(t.time["ok"], 20 * 30.4375)


def test_download_error_says_what_to_do(tmp_path, monkeypatch):
    def no_internet(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(datasets.urllib.request, "urlopen", no_internet)
    with pytest.raises(RuntimeError, match="download it with a browser"):
        datasets.load_breast_cancer(tmp_path)
