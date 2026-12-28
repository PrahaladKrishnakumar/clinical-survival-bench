"""Full bootstrap for the results that had no wide interval: Study 1 with 12 models, Study 4 (shift) and Study 5 options 1 to 3 in a new cohort.
In each repeat all three cohorts are drawn again with replacement and all models are trained again with the settings of the planned run.
Needs the stored models and the files of the clinical part of study 6 (study 5 of the paper). Usage: full_boot.py FIRST LAST fast|tabicl (repeat 0 = original patients; TabICL is slow and runs separately)"""

import os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "study6"))
import more as Q, numpy as np, pandas as pd, pickle, ast, re, time as tm, warnings

warnings.filterwarnings("ignore")
from more import MODELS, NAOK, DS, S6, S8, H, ipcw, cut
from common import cs, shift, sig, logit, C6, JOBS, PUBLISHED, W

OUT = W + "/full_boot"
PRED = C6 + "/pred"
os.makedirs(OUT, exist_ok=True)
A = Q.load()
FS = Q.sets(A)
IX = {d: np.where(A.dataset == d)[0] for d in DS}
ARM = {"ref6": (MODELS, S6), "opt1": (MODELS, S8), "opt2": (NAOK, FS["ALL"]), "opt3a": (MODELS, FS["FILL"])}
_s = pd.read_csv(PUBLISHED + "2_benchmark/benchmark_settings.csv")
_s = _s[_s.h == 3]
PAR1 = {(r.model, r.train): eval(r.settings, {"np": np}) for r in _s.itertuples()}
PAR5 = {
    (a, d, k): pickle.load(open(f"{PRED}/new_{a}_{d}_{k}.pkl", "rb"))["par"]
    for a in ARM
    for d in DS
    for k in ARM[a][0]
}
NS = (25, 50, 100, 200, 400)
DRAWS = 60


def job(b, what, k):
    """one model of one repeat; what = (arm, test cohort) or ('single', training cohort)"""
    import torch

    torch.set_num_threads(1)
    fn = f"{OUT}/{b}_{what[0]}_{what[1]}_{k}.pkl"
    if os.path.exists(fn):
        return
    t0 = tm.time()
    rg = np.random.default_rng([31, b])
    J = {d: (i if b == 0 else rg.choice(i, len(i))) for d, i in IX.items()}
    a, d = what
    if a == "single":
        tr = A.iloc[J[d]].reset_index(drop=True)
        p = {
            x: np.asarray(Q.fp(k, PAR1[k, d], tr, A.iloc[J[x]].reset_index(drop=True), S6), float)
            for x in DS
            if x != d
        }
    else:
        tr = A.iloc[np.concatenate([J[x] for x in DS if x != d])].reset_index(drop=True)
        te = A.iloc[J[d]].reset_index(drop=True)
        if a == "opt3a":
            tr, te = Q.fill(tr, te, False)
        p = {d: np.asarray(Q.fp(k, PAR5[a, d, k], tr, te, ARM[a][1]), float)}
    pickle.dump(dict(p=p, sec=tm.time() - t0), open(fn + ".t", "wb"))
    os.replace(fn + ".t", fn)


def jobs(b):
    return [(b, ("single", d), k) for d in DS for k in MODELS] + [
        (b, (a, d), k) for a in ARM for d in DS for k in ARM[a][0]
    ]


if __name__ == "__main__":
    from joblib import Parallel, delayed

    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    T = sys.argv[3] == "tabicl"
    O = {m: i for i, m in enumerate(Q.ORDER)}
    j = [
        x
        for b in range(lo, hi)
        for x in sorted(jobs(b), key=lambda x: O[x[2]])
        if (x[2] == "TabICL") == T and not (T and x[1][0] in ("opt2", "opt3a"))
    ]
    t0 = tm.time()
    Parallel(JOBS, batch_size=1)(delayed(job)(*x) for x in j)
    print("repeats", lo, "to", hi - 1, round(tm.time() - t0), "s")
