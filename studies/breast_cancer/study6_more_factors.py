"""Study 6: do more factors, or gene data, make the predictions better?

    python study6_more_factors.py clinical   # options 1 to 4, approximately 70 minutes on 4 cores
    python study6_more_factors.py genes      # option 5, after study6/download.py and study6/genes.py
    python study6_more_factors.py genes GSE19615   # option 5 again without this cohort
    python study6_more_factors.py stability  # option 5 with other random divisions (exploratory)

Options 1 to 4 use the METABRIC gene file for 16 genes: run `study6/download.py metabric` first.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent / "study6"))
from joblib import Parallel, delayed  # noqa: E402


def clinical():
    from eval14 import T, fill, load, np, one, pd, run, tasks, unseen
    from sklearn.metrics import roc_auc_score
    from settings import JOBS

    A = load()
    jobs = [(t, k) for t in tasks(A) for k in t[1]]
    Parallel(JOBS, batch_size=1, verbose=1)(delayed(one)(A, t, k) for t, k in jobs)
    scores = [run(option, A)[1] for option in (1, 2, 3, 4)]
    pd.concat(scores).drop_duplicates(["arm", "model", "dataset"]).to_csv(
        T + "all_scores_options_1_to_4.csv", index=False
    )
    unseen(A=A)
    rows = []  # option 3: hide known values, estimate them, compare
    places = dict(
        chemo=["Rotterdam", "METABRIC"],
        size_mm=["GBSG2", "METABRIC"],
        er_level=["Rotterdam", "GBSG2"],
        pr_level=["Rotterdam", "GBSG2"],
    )
    for column, cohorts in places.items():
        for d in cohorts:
            hidden = A.copy()
            q = hidden.dataset == d
            true = hidden.loc[q, column].copy()
            hidden.loc[q, column] = np.nan
            guess = fill(hidden, hidden.iloc[:5], False)[0].loc[q, column]
            row = dict(
                factor=column,
                hidden_in=d,
                n=int(q.sum()),
                true_mean=true.mean(),
                estimated_mean=guess.mean(),
                correlation=np.corrcoef(true, guess)[0, 1],
            )
            if column == "chemo":
                row["AUC"] = roc_auc_score(true, guess)
            if column in ("er_level", "pr_level"):
                positive = A.loc[q, "er_pos" if column == "er_level" else "pr_pos"] == 1
                row["correlation inside positives"] = np.corrcoef(true[positive], guess[positive])[0, 1]
            if column == "size_mm":
                middle = A.loc[q, "size"] == "20-50"
                row["correlation inside 20-50 mm"] = np.corrcoef(true[middle], guess[middle])[0, 1]
            rows.append(row)
    pd.DataFrame(rows).to_csv(T + "opt3_estimate_quality.csv", index=False)


def genes(without=()):
    from eval5 import T, data, loco, met10, met_table, scanb_test, scores, table

    D = data(without=without)
    tag = "".join(f"_without_{c}" for c in without)
    cohorts = sorted(D[0].coh.unique())
    save = lambda x, name: x.to_csv(T + name.replace(".csv", tag + ".csv"), index=False, float_format="%.5f")  # noqa: E731
    save(table(scores(D, loco(D, "loco" + tag)), cohorts), "option5_leave_one_cohort_out.csv")
    a, b = met_table(D, met10(D, "met10" + tag, years=(3, 5)), (3, 5))
    save(a, "option5_metabric_ten_splits.csv")
    save(b, "option5_metabric_ten_splits_scores.csv")
    S = data(scanb=True, without=without)
    save(table(scores(S, scanb_test(S)), ["SCANB"]), "option5_scanb.csv")


def stability():
    from opt5 import GEO
    from stability import arrays, checks, seed_intervals
    from eval5 import T

    P = {x: arrays((x,) if x else ()) for x in [None, *GEO]}
    checks(P).to_csv(T + "option5_checks.csv", index=False, float_format="%.5f")
    seed_intervals(P).to_csv(T + "option5_seed_intervals.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part not in ("clinical", "genes", "stability"):
        sys.exit(__doc__)
    if part == "clinical":
        clinical()
    elif part == "stability":
        stability()
    else:
        genes(tuple(sys.argv[2:]))
