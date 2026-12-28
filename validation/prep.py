"""Makes one table for each dataset from the public files. No score is calculated here.

The R datasets are downloaded from Rdatasets. The clinical data of the eight cBioPortal studies must be
in the folder `cb`, as STUDY_PATIENT.json and STUDY_SAMPLE.json (API: /api/studies/STUDY/clinical-data).
"""

import json
import os
import urllib.request

import numpy as np
import pandas as pd

E = os.environ.get("EXT", "validation_output")
R, C, O = E + "/raw/", E + "/cb/", E + "/tab/"
for f in (R, C, O):
    os.makedirs(f, exist_ok=True)
U = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"


def rd(p, n):
    f = R + n + ".csv"
    if not os.path.exists(f):
        urllib.request.urlretrieve(U + p + "/" + n + ".csv", f)
    return pd.read_csv(f)


def cb(s):
    F = []
    for lv in ("PATIENT", "SAMPLE"):
        d = pd.DataFrame(json.load(open(C + s + "_" + lv + ".json")))
        F.append(
            d.drop_duplicates(["patientId", "clinicalAttributeId"]).pivot(
                index="patientId", columns="clinicalAttributeId", values="value"
            )
        )
    return pd.concat([F[0], F[1][[c for c in F[1] if c not in F[0]]]], axis=1)


def num(x):
    return pd.to_numeric(x.astype(str).str.replace("[<>]", "", regex=True), errors="coerce")


def ev(x):
    return x.str[0].map({"0": 0, "1": 1})


def stage(x):
    s = (
        x.astype(str)
        .str.upper()
        .str.replace("STAGE", "")
        .str.strip()
        .str.extract(r"^(IV|III|II|I|4|3|2|1)(?=[ABC0-9 ]|$)")[0]
    )
    return s.replace({"1": "I", "2": "II", "3": "III", "4": "IV"})


T = {}


def keep(name, d, need=("cohort", "time", "event")):
    n0 = d.groupby("cohort").size()
    d = d.dropna(subset=list(need))
    d = d[d.time > 0].reset_index(drop=True)
    T[name] = d
    d.to_csv(O + name + ".csv", index=False)
    print("\n##", name, "before", n0.to_dict())
    print(
        d.groupby("cohort")
        .agg(n=("time", "size"), events=("event", "sum"), med=("time", "median"), max=("time", "max"))
        .to_string()
    )
    print(d.isna().mean().round(3).to_dict())


if __name__ == "__main__":
    a = rd("MASS", "Aids2")
    keep(
        "aids",
        pd.DataFrame(
            dict(
                cohort=a.state,
                time=a.death - a.diag,
                event=(a.status == "D") * 1,
                age=a.age,
                sex=a.sex,
                route=a["T.categ"],
                diag_day=a.diag,
            )
        ),
    )
    a = rd("survival", "nwtco")
    keep(
        "wilms",
        pd.DataFrame(
            dict(
                cohort="NWTS-" + a.study.astype(str),
                time=a.edrel,
                event=a.rel,
                age_months=a.age,
                stage=a.stage.astype(str),
                unfavourable=(a.histol == 2) * 1,
            )
        ),
    )
    a = rd("survival", "pbc")
    keep(
        "pbc",
        pd.DataFrame(
            dict(
                cohort=np.where(a.trt.notna(), "trial", "not in trial"),
                time=a.time,
                event=(a.status == 2) * 1,
                age=a.age,
                sex=a.sex,
                edema=a.edema.astype(str),
                bili=a.bili,
                albumin=a.albumin,
                protime=a.protime,
                platelet=a.platelet,
                stage=a.stage.map(lambda x: str(int(x)) if x == x else None),
            )
        ),
    )
    a = rd("survival", "colon")
    a = a[a.etype == 2]
    keep(
        "colon_trial",
        pd.DataFrame(
            dict(
                cohort="colon trial",
                time=a.time,
                event=a.status,
                age=a.age,
                sex=a.sex,
                obstruct=a.obstruct,
                perfor=a.perfor,
                adhere=a.adhere,
                nodes=a.nodes,
                differ=a.differ.map({1: "well", 2: "moderate", 3: "poor"}),
                extent=a.extent.astype(str),
                surg=a.surg,
                rx=a.rx,
            )
        ),
    )
    a = rd("survival", "flchain")
    keep(
        "flchain",
        pd.DataFrame(
            dict(
                cohort="Olmsted County",
                time=a.futime,
                event=a.death,
                age=a.age,
                sex=a.sex,
                kappa=a.kappa,
                lam=a["lambda"],
                creatinine=a.creatinine,
                mgus=a.mgus,
            )
        ),
    )
    a = rd("survival", "veteran")
    keep(
        "veteran",
        pd.DataFrame(
            dict(
                cohort="VA lung",
                time=a.time,
                event=a.status,
                age=a.age,
                karno=a.karno,
                diagtime=a.diagtime,
                celltype=a.celltype,
                prior=(a.prior > 0) * 1,
                trt=a.trt.astype(str),
            )
        ),
    )
    L = []
    for s, nm, ag, st in (
        ("luad_tcga_pan_can_atlas_2018", "TCGA", "AGE", "AJCC_PATHOLOGIC_TUMOR_STAGE"),
        ("luad_oncosg_2020", "OncoSG", "AGE", "STAGE"),
        ("luad_mskcc_2020", "MSK", "AGE_AT_SURGERY", "PATHOLOGIC_STAGE"),
        ("lung_nci_2022", "NCI never smokers", "AGE", "TUMOR_STAGE"),
        ("luad_cas_2020", "CAS", "AGE", "TUMOR_STAGE"),
    ):
        d = cb(s)
        print(
            s,
            d[st].value_counts(dropna=False).to_dict(),
            d.OS_STATUS.value_counts().to_dict(),
            d.index[:3].tolist(),
            d.CANCER_TYPE_DETAILED.value_counts().to_dict(),
        )
        L.append(
            pd.DataFrame(
                dict(
                    id=d.index,
                    cohort=nm,
                    time=num(d.OS_MONTHS),
                    event=ev(d.OS_STATUS),
                    age=num(d[ag]),
                    sex=d.SEX.str.lower(),
                    stage=stage(d[st]),
                    histology=d.CANCER_TYPE_DETAILED,
                )
            )
        )
    L = pd.concat(L)
    L = L[L.histology == "Lung Adenocarcinoma"].drop(columns="histology")
    print("repeated ids", L.id.duplicated().sum())
    keep("lung", L.drop(columns="id"))
    K = []
    for s, nm, ag, st, t, e in (
        (
            "coadread_tcga_pan_can_atlas_2018",
            "TCGA",
            "AGE",
            "AJCC_PATHOLOGIC_TUMOR_STAGE",
            "PFS_MONTHS",
            "PFS_STATUS",
        ),
        ("coad_silu_2022", "AC-ICAM", "AGE_AT_DX", "AJCC_PATH_STAGE", "PFS_MONTHS", "PFS_STATUS"),
        ("crc_sysucc_2022", "SYSUCC", "AGE", "PATHOLOGICAL_STAGE", "DFS_MONTHS", "DFS_STATUS"),
    ):
        d = cb(s)
        print(
            s,
            d[st].value_counts(dropna=False).to_dict(),
            d[e].value_counts().to_dict(),
            d.CANCER_TYPE_DETAILED.value_counts().to_dict(),
        )
        K.append(
            pd.DataFrame(
                dict(
                    cohort=nm,
                    time=num(d[t]),
                    event=ev(d[e]),
                    age=num(d[ag]),
                    sex=d.SEX.str.lower(),
                    stage=stage(d[st]),
                )
            )
        )
    K = pd.concat(K)
    keep("colorectal", K[K.stage.isin(["I", "II", "III"])])
