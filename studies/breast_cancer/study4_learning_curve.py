"""Study 4: learning curve. How many own patients are necessary before other cohorts stop helping?"""

from learning_curve_setup import *
import numpy as np, pandas as pd
from clinical_survival_bench.benchmark import _interval

if __name__ == "__main__":
    F = folder("4_learning_curve")[0]
    b = bench(ALL)
    r = b.run(verbose=True)
    r.save(F)
    names = [m for m in ALL if m != "SVM"]
    T = ["Rotterdam", "GBSG2", "METABRIC"]
    rows = []
    ks = list(dict.fromkeys((g, t) for g, t, _ in r.arms))

    def dif(g, t, ms, met="c_index", minus="own"):
        x = [r._difference((g, t, "combined", m), (g, t, minus, m), met) for m in ms]
        return np.mean([a for a, _ in x]), np.mean([c for _, c in x], 0)

    for minus in ("own", "others only"):
        for lab, ms in (("all 12", ALL), ("without SVM", names), ("Cox only", ["Cox"])):
            for g in dict.fromkeys(g for g, _ in ks):
                ts = [t for t in T if (g, t) in ks]
                z = [dif(g, t, ms, minus=minus) for t in ts]
                for t, (v, bo) in zip(ts, z):
                    rows.append((minus, lab, g, t, v, *_interval(bo)))
                if len(ts) == 3:
                    rows.append(
                        (
                            minus,
                            lab,
                            g,
                            "MEAN OF 3",
                            np.mean([v for v, _ in z]),
                            *_interval(np.mean([c for _, c in z], 0)),
                        )
                    )
    pd.DataFrame(rows, columns="minus models n test difference low high".split()).to_csv(
        F / "tables/summary.csv", index=False
    )
