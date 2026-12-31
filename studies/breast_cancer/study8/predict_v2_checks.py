"""Checks of the PREDICT calculation: (1) against the original R code (needs Rscript and a clone of cran/nhs.predict in NHS); (2) complete cohorts; (3) seven small cohorts; (4) risk level"""

from predict_v2 import *
import subprocess, tempfile

N = os.environ.get("NHS", "nhs.predict")
rg = np.random.default_rng(1)
n = 400
d = pd.DataFrame(
    dict(
        age=rg.integers(25, 90, n),
        screen=2,
        size=rg.integers(2, 90, n),
        grade=rg.integers(1, 4, n),
        nodes=rg.integers(0, 15, n),
        er=rg.integers(0, 2, n),
        her2=rg.choice([0, 1, 9], n),
        ki67=rg.choice([0, 1, 9], n),
        gen=rg.choice([0, 2], n),
        horm=rg.integers(0, 2, n),
        traz=0,
        bis=0,
    )
)
q = tempfile.mkdtemp()
d.to_csv(q + "/a.csv", index=False)
open(q + "/a.R", "w").write(
    f'source("{N}/R/predict.os.R"); d<-read.csv("{q}/a.csv"); r<-os.predict(d,year=5,age,screen,size,grade,nodes,er,her2,ki67,gen,horm,traz,bis); write.csv(r,"{q}/b.csv",row.names=FALSE)'
)
subprocess.run(["Rscript", q + "/a.R"], check=True)
r = pd.read_csv(q + "/b.csv").iloc[:, -5:].values
u = lambda v: v.where(v < 9).values
ours = 100 * np.exp(
    -np.exp(predict2(d.age, d["size"], d.grade, d.nodes, d.er, u(d.her2), u(d.ki67), d.horm, d.gen == 2))
)
theirs = (
    r[:, 0] + r[:, 1] * (d.horm == 1) + r[:, 2] * (d.gen == 2)
)  # survival after the treatments that each patient gets
no = (d.gen == 0) | (d.horm == 1) | (d.er == 0)
print(
    "largest difference from the R code (points of survival at 5 years)",
    np.abs(ours - theirs)[no].max().round(3),
    "patients",
    int(no.sum()),
)
Z = problems()
O = scores()
o = []
mid = lambda d: d.sg.map({"<=20": 15.0, "20-50": 30.0, ">50": 60.0}).values.astype(float)
for g, z in Z.items():
    D, E, X, XE, P, H, S, cid = z
    t, e = cut(D.time.values, D.event.values, H)
    nd = D.nodes.values if "nodes" in D else D.node.values * 2
    sh = predict2(
        D.age, mid(D), np.where(D.grade3 == 1, 3, 2), nd, D.er, horm=D.hormon.values if "hormon" in D else 0
    )
    c = lambda v: cs(t, e, np.zeros(len(t)), v)
    T0, V = cut(E.time.values, E.event.values, H)
    ext = lin(XE, T0, V, E.coh.values.astype(str), E.id.values, np.random.default_rng(3))[0](X)
    f = O.get(g, sh)
    T5, e5 = cut(D.time.values, D.event.values, 5 * YR)
    o.append(
        dict(
            test=g,
            n=len(D),
            events=int(e.sum()),
            points=c(P),
            external=c(ext),
            predict=c(f),
            predict_shared=c(sh),
            mean_risk_5y=(1 - np.exp(-np.exp(f))).mean(),
            observed_5y=km(T5, e5, 5 * YR),
        )
    )
o = pd.DataFrame(o)
o.to_csv(T + "predict_v2_whole.csv", index=False, float_format="%.6f")
print(o.round(3).to_string())
w = o[o.test.str.startswith("GSE")]
print("small", {k: round(np.average(w[k], weights=w.events), 3) for k in ("points", "external", "predict")})
p = pd.read_csv(T + "predict_v2.csv")
B = pd.concat(map(pd.read_pickle, __import__("glob").glob(W + "/predict_v2_boot_*.pkl")))
r = []
for nm, G in (("older", ["Rotterdam", "GBSG2", "METABRIC"]), ("SCAN-B", ["SCAN-B"])):
    for n in (100, 400):
        a = p[(p.n == n) & p.test.isin(G)].groupby("test")[ME].mean().mean()
        b = B[(B.n == n) & B.test.isin(G)].groupby(["seed", "test"])[ME].mean().groupby("seed").mean()
        for x, y in (
            ("predict", "own"),
            ("predict", "points"),
            ("external", "predict"),
            ("update", "predict"),
            ("update_predict", "own"),
            ("update_predict", "predict"),
            ("pooled", "predict"),
        ):
            v = a[x] - a[y]
            s = 1.959964 * (b[x] - b[y]).std()
            r.append(dict(where=nm, n=n, what=f"{x} - {y}", diff=v, lo=v - s, hi=v + s, repeats=len(b)))
r = pd.DataFrame(r)
r.to_csv(T + "predict_v2_differences.csv", index=False, float_format="%.6f")
print(r.round(3).to_string())
