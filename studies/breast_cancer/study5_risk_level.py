"""Study 5: correct the risk level of models from other cohorts with a few own patients.

Run study 4 first: this study uses its stored predictions and trains no new model.
"""

from learning_curve_setup import *
import numpy as np, pandas as pd
from clinical_survival_bench.censoring import horizon_labels, kaplan_meier, cut_at
from clinical_survival_bench.metrics import Scorer, bootstrap_counts

F = folder("5_risk_level")[0]
DRAWS = 500
BOOT = 2000
PRIOR = 0.5
SIZES = (25, 50, 100, 200, 400, 800, 1400)


def outside_predictions():
    """For each patient, the risk from the models that learned only from the other two cohorts."""
    b = bench(ALL, all_sets=False, bootstrap=2)
    r = b.run(verbose=False)
    d = b.data
    P = np.full((len(d), 12), np.nan)
    tasks = []
    for t, x in zip(b.design.tasks, r.risks):
        if t.arm == "others only":
            seen = ~np.isnan(P[t.test, 0])
            assert np.allclose(P[t.test][seen], x[seen])
            P[t.test] = x
        tasks.append((t.group, t.test_cohort, t.arm, t.split, t.train, t.test, x))
    assert not np.isnan(P).any()
    y, w = d.labels(H)
    return dict(P=P, tasks=tasks, time=d.time, event=d.event, cohort=d.cohort, y=y, w=w, models=ALL)


D = outside_predictions()
time, event, cohort, y, w = (D[k] for k in ("time", "event", "cohort", "y", "w"))
P = np.column_stack([D["P"], D["P"].mean(1)])
NAMES = D["models"] + ["Blend of all models"]
M = len(D["models"])
COHORTS = list(dict.fromkeys(cohort))
METHODS = ("shift", "careful shift", "shift and slope")
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -35, 35)))
logit = lambda p: np.log((q := np.clip(p, 1e-4, 1 - 1e-4)) / (1 - q))


def fit(L, yy, ww, method):
    """L, yy, ww: repeats x patients. Returns shift a and slope b for each repeat."""
    k = len(L)
    a, b = np.zeros(k), np.ones(k)
    ev = ((ww > 0) & (yy == 1)).sum(1)
    no = ((ww > 0) & (yy == 0)).sum(1)
    ok = (ev > 0) & (no > 0)
    if method == "careful shift":
        ok = np.ones(k, bool)
    prior = 1 / PRIOR**2 if method == "careful shift" else 0
    for _ in range(60):
        p = sig(L + a[:, None])
        g = (ww * (yy - p)).sum(1) - prior * a
        h = (ww * p * (1 - p)).sum(1) + prior
        s = np.where(ok, np.clip(g / np.maximum(h, 1e-9), -1, 1), 0)
        a += s
        if np.abs(s).max() < 1e-9:
            break
    else:
        raise RuntimeError("shift did not converge")
    if method == "shift and slope":
        two = (ev >= 5) & (no >= 5)

        def ll(a, b):
            z = a[:, None] + b[:, None] * L
            return (ww * (yy * z - np.logaddexp(0, z))).sum(1)

        for _ in range(200):
            p = sig(a[:, None] + b[:, None] * L)
            r = ww * (yy - p)
            v = ww * p * (1 - p)
            g0, g1 = r.sum(1), (r * L).sum(1)
            h00, h01, h11 = v.sum(1), (v * L).sum(1), (v * L * L).sum(1) + 1e-9
            det = np.maximum(h00 * h11 - h01**2, 1e-12)
            da = np.where(two, (h11 * g0 - h01 * g1) / det, 0)
            db = np.where(two, (h00 * g1 - h01 * g0) / det, 0)
            old = ll(a, b)
            step = np.ones(k)
            for _ in range(30):  # smaller step if the likelihood becomes worse
                bad = ll(a + step * da, b + step * db) < old - 1e-10
                if not bad.any():
                    break
                step[bad] /= 2
            a += step * da
            b += step * db
            if max(np.abs(da).max(), np.abs(db).max()) < 1e-7:
                break
        else:
            print("  slope: largest last step", np.abs(db).max())
    return a, b


def ci(x):
    return np.percentile(x, [2.5, 97.5])


if __name__ == "__main__":
    level, brier, boots, truth = [], [], {}, []
    for ci_, c in enumerate(COHORTS):
        r = np.flatnonzero(cohort == c)
        N = len(r)
        L = logit(P[r])
        yr, wr = y[r], w[r]
        cnt = bootstrap_counts(N, BOOT, [0, ci_])
        cw = cnt * wr
        obs = 1 - kaplan_meier(time[r], event[r])(H)
        for m, name in enumerate(NAMES):
            a0, _ = fit(L[None, :, m], yr[None], wr[None], "shift")
            a, b = fit(L[None, :, m], yr[None], wr[None], "shift and slope")
            truth.append(
                dict(
                    cohort=c,
                    model=name,
                    predicted=P[r, m].mean(),
                    observed=obs,
                    shift=a0[0],
                    slope=b[0],
                    brier=(wr * (yr - P[r, m]) ** 2).sum() / wr.sum(),
                )
            )
        order = np.argsort(np.random.default_rng([2026, ci_]).random((DRAWS, N)), 1)
        for n in SIZES:
            if n > 400 and N < 1500:
                continue
            idx = order[:, :n]
            test = np.ones((DRAWS, N), bool)
            np.put_along_axis(test, idx, False, 1)
            lab = [horizon_labels(time[r[i]], event[r[i]], cohort[r[i]], H) for i in idx]
            yy = np.array([l[0] for l in lab])
            ww = np.array([l[1] for l in lab])
            o = np.array([1 - kaplan_meier(time[r[t]], event[r[t]])(H) for t in test])
            nt = test.sum(1)
            times = np.maximum(test.sum(0), 1)
            if n == 25:
                print(c, "repeats without event at n=25:", int((((ww > 0) & (yy == 1)).sum(1) == 0).sum()))
            ev = ((ww > 0) & (yy == 1)).sum(1)
            print(c, n, "events in own set (min, median, max)", ev.min(), np.median(ev), ev.max())
            for me in METHODS:
                d = np.zeros((N, len(NAMES)))
                for m, name in enumerate(NAMES):
                    a, b = fit(L[:, m][idx], yy, ww, me)
                    q = sig(a[:, None] + b[:, None] * L[None, :, m])
                    p0 = P[r, m]
                    d[:, m] = ((((yr - q) ** 2 - (yr - p0) ** 2) * test).sum(0)) / times
                    e1 = np.where(test, q, 0).sum(1) / nt - o
                    e0 = (test * p0).sum(1) / nt - o
                    level.append(
                        dict(
                            cohort=c,
                            n=n,
                            method=me,
                            model=name,
                            error_before=np.abs(e0).mean(),
                            error_after=np.abs(e1).mean(),
                            p90_before=np.quantile(np.abs(e0), 0.9),
                            p90_after=np.quantile(np.abs(e1), 0.9),
                            worse=(np.abs(e1) > np.abs(e0)).mean(),
                            bias_before=e0.mean(),
                            bias_after=e1.mean(),
                            shift_sd=a.std(),
                            slope_negative=(b < 0).mean(),
                        )
                    )
                for name, v in [
                    *zip(NAMES, d.T),
                    ("Mean of models", d[:, :M].mean(1)),
                    ("Without SVM", d[:, [i for i in range(M) if NAMES[i] != "SVM"]].mean(1)),
                ]:
                    bt = cw @ v / cw.sum(1)
                    boots[c, n, me, name] = ((wr * v).sum() / wr.sum(), bt)
    for (c, n, me, name), (v, bt) in boots.items():
        brier.append(dict(cohort=c, n=n, method=me, model=name, difference=v, low=ci(bt)[0], high=ci(bt)[1]))
    for n in SIZES:
        for me in METHODS:
            for name in NAMES + ["Mean of models", "Without SVM"]:
                g = [boots[c, n, me, name] for c in COHORTS if (c, n, me, name) in boots]
                if len(g) == len(COHORTS):
                    bt = np.mean([x[1] for x in g], 0)
                    brier.append(
                        dict(
                            cohort="Mean of cohorts",
                            n=n,
                            method=me,
                            model=name,
                            difference=np.mean([x[0] for x in g]),
                            low=ci(bt)[0],
                            high=ci(bt)[1],
                        )
                    )
    # same own patients and same test patients as the learning curve
    cut = cut_at(time, event, H)
    val = {}
    pos = {c: np.flatnonzero(cohort == c) for c in COHORTS}
    counts = {c: bootstrap_counts(len(pos[c]), BOOT, [0, i]) for i, c in enumerate(COHORTS)}
    T = {}
    for g, c, arm, s, tr, te, x in D["tasks"]:
        T.setdefault((g, c, s), {})[arm] = (tr, te, x)
    for (g, c, s), t in T.items():
        tr, te = t["own"][0], t["own"][1]
        sc = Scorer(cut[0][te], cut[1][te], y[te], w[te], counts[c][:, np.searchsorted(pos[c], te)])
        sc0 = Scorer(cut[0][te], cut[1][te], y[te], w[te])
        pr = {k: np.column_stack([v[2], v[2].mean(1)]) for k, v in t.items()}
        yt, wt = horizon_labels(time[tr], event[tr], cohort[tr], H)
        for me in METHODS:
            pr["outside, " + me] = np.column_stack(
                [
                    (lambda ab: sig(ab[0] + ab[1] * logit(P[te, m])))(
                        fit(logit(P[tr, m])[None], yt[None], wt[None], me)
                    )
                    for m in range(len(NAMES))
                ]
            )
        for arm, p in pr.items():
            for m, name in enumerate(NAMES):
                v, bt = sc.brier(p[:, m])
                val.setdefault((c, g, arm, name), []).append((v, bt, sc0.c_index(p[:, m])[0]))
    val = {
        k: (np.mean([x[0] for x in v]), np.mean([x[1] for x in v], 0), np.mean([x[2] for x in v]))
        for k, v in val.items()
    }
    for c, g, arm in {k[:3]: 0 for k in val}:
        z = [val[c, g, arm, nm] for nm in NAMES[:M]]
        val[c, g, arm, "Mean of models"] = tuple(np.mean([q[i] for q in z], 0) for i in range(3))
    rows = [
        dict(cohort=c, group=g, arm=arm, model=nm, brier=v[0], c_index=v[2])
        for (c, g, arm, nm), v in val.items()
    ]
    dif = []
    for (c, g, arm, nm), v in val.items():
        if arm.startswith("outside"):
            for base in ("own", "combined", "others only"):
                q = val[c, g, base, nm]
                l, h = ci(v[1] - q[1])
                dif.append(
                    dict(
                        cohort=c,
                        group=g,
                        arm=arm,
                        minus=base,
                        model=nm,
                        difference=v[0] - q[0],
                        low=l,
                        high=h,
                    )
                )
    for nm, x in dict(
        risk_level_error=level,
        brier_change=brier,
        true_correction=truth,
        same_test_scores=rows,
        same_test_differences=dif,
    ).items():
        pd.DataFrame(x).to_csv(F / (nm + ".csv"), index=False)
    print("Tables written to", F)
