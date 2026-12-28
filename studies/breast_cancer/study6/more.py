"""Study 6, options 1 to 4: factor lists, models and training runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import *
import json, pickle, time as tm, numpy as np, pandas as pd
import paper_models as B
from paper_models import MODELS, YR, GRID, ipcw, cut, wll, rcs
from sklearn.model_selection import StratifiedKFold

CACHE = folder("6_more_factors")[1]
C = str(CACHE)
T = str(folder("6_more_factors")[0]) + "/"
LISTS = str(HERE / "gene_lists")
H = 3 * YR
O16 = json.load(open(LISTS + "/o16.json"))


def load():
    A = table()
    r = pd.read_csv(DATA / "rotterdam.csv").assign(id=lambda d: "R" + d.pid.astype(str)).set_index("id")
    g = pd.read_csv(DATA / "gbsg.csv").assign(id=lambda d: "G" + d.pid.astype(str)).set_index("id")
    pv = lambda f: pd.DataFrame(json.loads((DATA / f"metabric_{f}.json").read_bytes())).pivot(
        index="patientId", columns="clinicalAttributeId", values="value"
    )
    m = pv("PATIENT").join(pv("SAMPLE"), rsuffix="_s")
    E = pd.DataFrame(json.load(open(C + "/metabric_expr.json")))
    X = pd.DataFrame(index=A.id)
    n = lambda s: pd.to_numeric(s)
    X["grade"] = pd.concat([r.grade, g.grade, n(m.GRADE)]).reindex(A.id)
    X["size_mm"] = pd.concat([g["size"], n(m.TUMOR_SIZE)]).reindex(A.id)
    X["er_level"] = np.log1p(pd.concat([r.er, g.er])).reindex(A.id)
    X["pr_level"] = np.log1p(pd.concat([r.pgr, g.pgr])).reindex(A.id)
    X["year"] = r.year.reindex(A.id)
    mm = m.reindex(A.id)
    b = lambda c, y: (mm[c] == y).where(mm[c].notna()).astype(float)
    X["her2"] = b("HER2_STATUS", "Positive")
    X["radio"] = b("RADIO_THERAPY", "YES")
    X["mastectomy"] = b("BREAST_SURGERY", "MASTECTOMY")
    X["her2_cn"] = mm.HER2_SNP6.map({"LOSS": -1, "NEUTRAL": 0, "GAIN": 1})
    X["cellularity"] = mm.CELLULARITY.map({"Low": 0, "Moderate": 1, "High": 2})
    X["mutations"] = np.log1p(n(mm.MUTATION_COUNT))
    for c, p, vals in (
        ("HISTOLOGICAL_SUBTYPE", "hist", ["Ductal/NST", "Lobular", "Mixed"]),
        ("CLAUDIN_SUBTYPE", "pam50", ["LumA", "LumB", "Her2", "Basal", "claudin-low", "Normal"]),
        ("INTCLUST", "ic", sorted(m.INTCLUST.dropna().unique())),
    ):
        for v in vals:
            X[f"{p}_{v}"] = b(c, v)
    for s, e in O16.items():
        X["gene_" + s] = E[e].reindex(A.id).values
    A = pd.concat([A, X.reset_index(drop=True)], axis=1)
    for d in DS:
        A["ds_" + d] = (A.dataset == d) * 1.0
    return A


S6 = ["age", "nodes", "size", "grade3", "er_pos", "hormon"]
S8 = S6 + ["meno", "pr_pos"]
MET = lambda A: [
    c
    for c in A
    if c in ("her2", "radio", "mastectomy", "her2_cn", "cellularity", "mutations")
    or c.split("_")[0] in ("hist", "pam50", "ic", "gene")
]


def sets(A):
    R = S8 + ["grade", "er_level", "pr_level", "chemo", "year"]
    G = S8 + ["grade", "er_level", "pr_level", "size_mm"]
    M = S8 + ["grade", "size_mm", "chemo"] + MET(A)
    return dict(
        Rotterdam=R,
        GBSG2=G,
        METABRIC=M,
        ALL=S8 + ["grade", "er_level", "pr_level", "size_mm", "chemo", "year"] + MET(A),
        FILL=S8 + ["grade", "er_level", "pr_level", "size_mm", "chemo"],
        DS6=S6 + ["ds_" + d for d in DS],
    )


SMAP = {"<=20": 0, "20-50": 1, ">50": 2}


def raw(d, F):
    f = {"nodes": lambda: np.log2(d.nodes + 1), "size": lambda: d["size"].map(SMAP)}
    return np.column_stack([np.asarray(f[c]() if c in f else d[c], float) for c in F])


def lin(d, F):
    f = {
        "age": lambda: rcs(d.age.values.astype(float)),
        "nodes": lambda: np.log2(d.nodes + 1),
        "size": lambda: np.c_[d["size"] == "20-50", d["size"] == ">50"],
        "size_mm": lambda: np.log(d.size_mm + 1),
        "grade": lambda: (d.grade >= 2).where(d.grade.notna()),
    }
    return np.column_stack([np.asarray(f[c]() if c in f else d[c], float) for c in F])


NEEDFULL = ["L1", "ElasticNet", "Ridge", "SVM", "NeuralNet", "Cox"]


def fp(k, par, tr, te, F):
    """same models as in the first studies, on the factor list F; few empty cells inside a dataset: median of the training part"""
    F = [c for c in F if tr[c].notna().any()]  # a factor that is empty in all training rows is not used
    L = lambda d: lin(d, F)
    R = lambda d: raw(d, F)
    if k in NEEDFULL:
        A0, R0 = L(tr), R(tr)
        ml, mr = np.nanmedian(A0, 0), np.nanmedian(R0, 0)
        fi = lambda X, m: np.where(np.isnan(X), m, X)
        keep = np.nanstd(A0, 0) > 1e-9
        kr = np.nanstd(R0, 0) > 1e-9
        L = lambda d: fi(lin(d, F), ml)[:, keep]
        R = lambda d: fi(raw(d, F), mr)[:, kr]
    B.lin, B.raw = L, R
    if k == "Cox" and len(F) > 20:  # many factors in one dataset: a small ridge penalty keeps Cox stable
        from lifelines import CoxPHFitter

        X = L(tr)
        mu, sd = X.mean(0), X.std(0)
        X = pd.DataFrame((X - mu) / sd).add_prefix("x")
        t, e = cut(tr, H)
        m = CoxPHFitter(penalizer=0.01).fit(X.assign(t=t, e=e), "t", "e")
        return 1 - np.exp(
            -m.baseline_cumulative_hazard_.iloc[-1, 0]
            * np.exp(((L(te) - mu) / sd - m._norm_mean.values) @ m.params_.values)
        )
    return B.fitpred(k, par, tr, te, H)


def job(k, tag, tr, te, F):
    """settings from 5 folds inside the training data only; result is kept on disk"""
    fn = f"{C}/pred/{tag}_{k}.pkl"
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    import torch

    torch.set_num_threads(1)
    t0 = tm.time()
    tr = tr.reset_index(drop=True)
    y, w = ipcw(tr, H)
    best = GRID[k][0]
    if len(GRID[k]) > 1:
        s = []
        fo = B.folds(tr, H)
        for p in GRID[k]:
            o = np.zeros(len(tr))
            for u, v in fo:
                o[v] = fp(k, p, tr.iloc[u], tr.iloc[v], F)
            s.append(wll(o, y, w))
        best = GRID[k][int(np.argmin(s))]
    r = dict(
        model=k,
        tag=tag,
        par=best,
        idx=te.index.values,
        pred=np.asarray(fp(k, best, tr, te.reset_index(drop=True), F), float),
        sec=tm.time() - t0,
    )
    os.makedirs(C + "/pred", exist_ok=True)
    pickle.dump(r, open(fn + ".t", "wb"))
    os.replace(fn + ".t", fn)
    return r


def splits(A):
    y, w = ipcw(A, H)
    s = A.dataset + (y + 2 * (w == 0)).astype(int).astype(str)
    return [(u, v) for r in (11, 12) for u, v in StratifiedKFold(5, shuffle=True, random_state=r).split(A, s)]


def fill(tr, te, truth):
    """iterative regression estimates of the empty cells, fitted on training rows, no outcome used"""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    F = S8 + ["grade", "er_level", "pr_level", "size_mm", "chemo"]
    f = lambda d: np.c_[raw(d, [c for c in F if c != "size_mm"]), np.log(d.size_mm + 1)]
    cols = [c for c in F if c != "size_mm"] + ["size_mm"]
    tr, te = tr.copy(), te.copy()
    if truth:
        for d in (tr, te):
            d.loc[d.dataset == "GBSG2", "chemo"] = 1.0
    X = f(tr)
    im = IterativeImputer(
        max_iter=30, random_state=0, min_value=np.nanmin(X, 0), max_value=np.nanmax(X, 0)
    ).fit(X)
    for d in (tr, te):
        Z = im.transform(f(d))
        for c in ("grade", "er_level", "pr_level", "chemo"):
            d[c] = Z[:, cols.index(c)]
        d["size_mm"] = np.exp(Z[:, -1]) - 1
    return tr, te


NAOK = ["TabICL", "Forest", "ExtraTrees", "XGBoost", "CatBoost", "LightGBM"]
ORDER = [
    "TabICL",
    "ElasticNet",
    "Forest",
    "SVM",
    "ExtraTrees",
    "NeuralNet",
    "XGBoost",
    "CatBoost",
    "LightGBM",
    "L1",
    "Ridge",
    "Cox",
]


def tasks(A):
    """all runs of options 1 to 4 (tag, models, training rows, test rows, factors, fill)"""
    FS = sets(A)
    SP = splits(A)
    J = []
    n = np.arange(len(A))
    ds = A.dataset.values
    J += [
        (f"{t}_s{i}", ORDER, u, v, F, None)
        for t, F in (("ref6", S6), ("opt1", S8))
        for i, (u, v) in enumerate(SP)
    ]
    J += [
        (f"{t}_s{i}", NAOK, u, v, F, None)
        for t, F in (("opt2", FS["ALL"]), ("opt2name", FS["DS6"]))
        for i, (u, v) in enumerate(SP)
    ]
    J += [
        (f"{t}_s{i}", ORDER, u, v, FS["FILL"], x)
        for t, x in (("opt3a", False), ("opt3b", True))
        for i, (u, v) in enumerate(SP)
    ]
    for i, (u, v) in enumerate(SP):
        for d in DS:
            for c in DS:
                F = FS[d] if c == d else [f for f in FS[c] if f in FS[d]]
                J.append((f"opt4_{c}_to_{d}_s{i}", ORDER, u[ds[u] == c], v[ds[v] == d], F, None))
    for d in DS:
        u, v = n[ds != d], n[ds == d]
        J += [
            (f"new_{t}_{d}", M, u, v, F, x)
            for t, M, F, x in (
                ("ref6", ORDER, S6, None),
                ("opt1", ORDER, S8, None),
                ("opt2", NAOK, FS["ALL"], None),
                ("opt3a", ORDER, FS["FILL"], False),
                ("opt3b", ORDER, FS["FILL"], True),
            )
        ]
    return J


def one(A, t, k):
    tag, M, u, v, F, x = t
    tr, te = A.iloc[u], A.iloc[v]
    if x is not None and not os.path.exists(f"{C}/pred/{tag}_{k}.pkl"):
        tr, te = fill(tr, te, x)
    r = job(k, tag, tr, te, F)
    return tag, k, r["sec"]
