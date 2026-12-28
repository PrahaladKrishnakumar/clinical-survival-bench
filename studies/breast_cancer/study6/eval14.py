"""Scores of options 1 to 4 against the six-factor reference"""

from score import *

COMP = {
    1: [("main: 8 factors - 6 factors", "opt1", "ref6", MODELS)],
    2: [
        ("main: all factors - 6 factors", "opt2", "ref6", NAOK),
        ("all factors - (6 factors + dataset name)", "opt2", "opt2name", NAOK),
        ("6 factors + dataset name - 6 factors", "opt2name", "ref6", NAOK),
        ("all factors - 8 factors", "opt2", "opt1", NAOK),
        ("all factors combined - own data only, all factors", "opt2", "own", NAOK),
    ],
    3: [
        ("main: filled, estimated chemotherapy - 6 factors", "opt3a", "ref6", MODELS),
        ("filled, true chemotherapy - 6 factors", "opt3b", "ref6", MODELS),
        ("filled, estimated chemotherapy - 8 factors", "opt3a", "opt1", MODELS),
        ("true - estimated chemotherapy", "opt3b", "opt3a", MODELS),
    ],
    4: [
        ("main: mean of dataset models - 6 factors", "opt4", "ref6", MODELS),
        ("own data only, all factors - 6 factors", "own", "ref6", MODELS),
        ("mean of dataset models - own data only", "opt4", "own", MODELS),
        ("own model weight 1/2 - 6 factors", "opt4half", "ref6", MODELS),
        ("own model weight 1/2 - own data only", "opt4half", "own", MODELS),
    ],
}
NEED = {
    1: ["ref6", "opt1"],
    2: ["ref6", "opt1", "opt2", "opt2name", "opt4", "own"],
    3: ["ref6", "opt1", "opt3a", "opt3b"],
    4: ["ref6", "opt4", "own"],
}


def run(o, A=None):
    A = load() if A is None else A
    arms = NEED[o]
    O = collect(A, arms)
    R = []
    K = []
    names = [x for x in arms] + (["opt4half"] if "opt4" in arms else [])
    for a in names:
        for k in ARMS.get(a, MODELS):
            for d in DS:
                K.append(
                    dict(
                        option=o,
                        arm=a,
                        model=k,
                        dataset=d,
                        C=agg(O, d, a, k, "C"),
                        AUC=agg(O, d, a, k, "AUC"),
                        brier=agg(O, d, a, k, "brier"),
                        mean_risk=agg(O, d, a, k, "risk"),
                    )
                )
    for nm, a, b, M in COMP[o]:
        for sc, pt, bt in (("C-index", "C", "bC"), ("Brier", "brier", "bB")):
            for d, (v, bb) in diff(O, a, b, M, pt, bt).items():
                l, h = ci(bb)
                l9, h9 = ci(bb, 99)
                R.append(
                    dict(
                        option=o,
                        comparison=nm,
                        score=sc,
                        where=d,
                        models=len(M),
                        diff=v,
                        lo95=l,
                        hi95=h,
                        lo99=l9,
                        hi99=h9,
                    )
                )
        if nm.startswith("main"):
            for k in M:
                v, bb = diff(O, a, b, [k])["Mean of 3"]
                l, h = ci(bb)
                l9, h9 = ci(bb, 99)
                R.append(
                    dict(
                        option=o,
                        comparison=nm,
                        score="C-index",
                        where="Mean of 3, " + k,
                        models=1,
                        diff=v,
                        lo95=l,
                        hi95=h,
                        lo99=l9,
                        hi99=h9,
                    )
                )
    R, K = pd.DataFrame(R), pd.DataFrame(K)
    R.to_csv(f"{T}option{o}_differences.csv", index=False, float_format="%.5f")
    K.to_csv(f"{T}option{o}_scores.csv", index=False, float_format="%.5f")
    return R, K


def unseen(arms=("ref6", "opt1", "opt2", "opt3a", "opt3b"), A=None):
    """trained on two datasets, tested on the complete third dataset"""
    A = load() if A is None else A
    S = Sc(A)
    O = {
        (d, 0): S.cell(d, S.IDX[d], {(a, k): P(f"new_{a}_{d}", k) for a in arms for k in ARMS[a]}) for d in DS
    }
    R = []
    for a in arms[1:]:
        M = ARMS[a]
        for sc, pt, bt in (("C-index", "C", "bC"), ("Brier", "brier", "bB")):
            for d, (v, bb) in diff(O, a, "ref6", M, pt, bt).items():
                l, h = ci(bb)
                l9, h9 = ci(bb, 99)
                R.append(
                    dict(arm=a, score=sc, where=d, models=len(M), diff=v, lo95=l, hi95=h, lo99=l9, hi99=h9)
                )
    K = pd.DataFrame(
        [
            dict(
                arm=a,
                model=k,
                dataset=d,
                C=O[d, 0][a, k]["C"],
                AUC=O[d, 0][a, k]["AUC"],
                brier=O[d, 0][a, k]["brier"],
                mean_risk=O[d, 0][a, k]["risk"],
            )
            for a in arms
            for k in ARMS[a]
            for d in DS
        ]
    )
    R = pd.DataFrame(R)
    R.to_csv(T + "unseen_dataset_differences.csv", index=False, float_format="%.5f")
    K.to_csv(T + "unseen_dataset_scores.csv", index=False, float_format="%.5f")
    return R, K
