"""Option 5: read the GEO cohorts, make one clinical table and one gene table for each cohort"""

from more import *
import gzip, io
from download import GEO_FILES, read_samples, platform

GF = str(GEO_FILES) + "/"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def ch(s):
    return {c["tag"]: c["value"] for c in s["characteristics"]}


SG = lambda mm: np.where(
    np.isnan(mm), None, np.select([mm <= 20, mm <= 50], ["<=20", "20-50"], ">50").astype(object)
)


def clin(g, plat=None):
    rows = []
    for s in read_samples(g):
        if plat and s["platform_id"] != plat:
            continue
        c = ch(s)
        r = dict(gsm=s["accession"], title=s["title"])
        b = lambda v, one, zero: 1.0 if v in one else 0.0 if v in zero else np.nan
        if g == "GSE7390":
            r.update(
                age=num(c["age"]),
                mm=num(c["size"]) * 10,
                grade=num(c["grade"]),
                node=num(c["node"]),
                er=num(c["er"]),
                time=num(c["t.rfs"]),
                event=num(c["e.rfs"]),
            )
        elif g == "GSE6532":
            if "e.rfs" not in c:
                continue
            r.update(
                age=num(c["age"]),
                mm=num(c["size"]) * 10,
                grade=num(c["grade"]),
                node=num(c["node"]),
                er=num(c["er"]),
                time=num(c["t.rfs"]),
                event=num(c["e.rfs"]),
            )
        elif g == "GSE4922":
            if "INDEX (ID)" not in c:
                continue
            ev = [v for k, v in c.items() if k.startswith("DFS EVENT")][0]
            r.update(
                age=num(c["age at diagnosis"]),
                mm=num(c["tumor size (mm)"]),
                grade=num(c["Elston (NGS) histologic grade"]),
                node=b(c["Lymph node status"], ["LN+"], ["LN-"]),
                er=b(c["ER status"], ["ER+"], ["ER-"]),
                time=num(c["DFS TIME (yrs)"]) * YR,
                event=num(ev),
            )
        elif g == "GSE21653":
            r.update(
                age=num(c["age at diagnosis"]),
                sg={"pT1": "<=20", "pT2": "20-50", "pT3": ">50"}.get(c.get("pt")),
                grade=num(c["sbr grade"]),
                node=num(c["pn"]),
                er=num(c["er ihc"]),
                time=num(c.get("dfs time (months)")) * 30.4375,
                event=num(c["dfs evt"]),
            )
        elif g == "GSE42568":
            r.update(
                age=num(c["age"]),
                mm=num(c["size"]) * 10,
                grade=num(c["grade"]),
                node=num(c["lymph node status"]),
                er=num(c["er_status"]),
                time=num(c["relapse free survival time_days"]),
                event=num(c["relapse free survival event"]),
            )
        elif g == "GSE45255":
            ev = [v for k, v in c.items() if k.startswith("dfs event")][0]
            r.update(
                age=num(c["patient age"]),
                mm=num(c["size (mm)"]),
                grade=num(c["histological grade"].replace("G", "")),
                node=b(c["ln status"], ["LN+"], ["LN-"]),
                er=b(c["er status"], ["ER+"], ["ER-"]),
                time=num(c["dfs time"]) * YR,
                event=num(ev),
            )
        elif g == "GSE22219":
            r.update(
                age=num(c["patient age"]),
                mm=num(c["tumour size"]) * 10,
                grade=num(c["tumour grade"]),
                node=float(num(c["nodes involved"]) > 0),
                er=num(c["er status"]),
                time=num(c["distant-relapse free survival"]) * YR,
                event=num(c["distant-relapse event"]),
            )
        elif g == "GSE19615":
            ev = b(c.get("distant recur (yn)"), ["Y"], ["N"])
            t = (
                num(c.get("distant recurrence free survival (mo)"))
                if ev == 1
                else num(c.get("time of followup (mo)"))
            )
            r.update(
                age=num(c["age"]),
                mm=num(c["tumor size (cm)"]) * 10,
                grade={"I": 1.0, "II": 2.0, "III": 3.0}.get(c["grade (modified, bloom, richardson)"]),
                node=b(c["lymph nodes"], ["positive", "pos.micromet"], ["negative"]),
                er=b(c["er"], ["pos", "pos-low"], ["neg"]),
                time=t * 30.4375,
                event=ev,
            )
        rows.append(r)
    d = pd.DataFrame(rows).set_index("gsm")
    if "mm" in d:
        d["sg"] = SG(d.mm.values.astype(float))
    d["grade3"] = (d.grade == 3).where(d.grade.isin([1, 2, 3])).astype(float)
    return d


def matrix(f):
    with gzip.open(GF + f, "rt", errors="replace") as h:
        for l in h:
            if l.startswith("!series_matrix_table_begin"):
                break
        d = pd.read_csv(h, sep="\t", index_col=0, comment="!", low_memory=False)
    return d.apply(pd.to_numeric, errors="coerce")


def genes(X, an, want):
    """probe table to gene table: log2 if needed, the probe with the highest mean for each gene"""
    X = X.dropna(how="all", axis=1)
    q = np.nanquantile(X.values, 0.99)
    lg = q > 50
    if lg:
        X = np.log2(X.clip(lower=1))
    X = X.dropna()
    an = an[an["Gene ID"].isin(want) & an.ID.isin(X.index)]
    Y = X.loc[an.ID]
    o = (
        pd.DataFrame(dict(g=an["Gene ID"].values, m=Y.mean(axis=1).values, i=range(len(an))))
        .sort_values("m", ascending=False)
        .drop_duplicates("g")
    )
    E = Y.iloc[o.i.values].T
    E.columns = o.g.values
    return E, bool(lg)


KEEP = ["age", "sg", "grade3", "node", "er", "time", "event"]
COHORTS = dict(
    GSE7390="GPL96",
    GSE4922="GPL96",
    GSE21653="GPL570",
    GSE42568="GPL570",
    GSE45255="GPL96",
    GSE19615="GPL570",
)


def entrez_numbers():
    """gene symbol to Entrez number: official symbol first, then a synonym that belongs to one gene only"""
    gi = pd.read_csv(
        GF + "Homo_sapiens.gene_info.gz", sep="\t", usecols=["GeneID", "Symbol", "Synonyms"], dtype=str
    )
    off = dict(zip(gi.Symbol, gi.GeneID))
    syn = {}
    for q, s in zip(gi.GeneID, gi.Synonyms):
        for x in s.split("|"):
            if x != "-":
                syn.setdefault(x, set()).add(q)
    return off, lambda s: off.get(s) or (next(iter(syn[s])) if s in syn and len(syn[s]) == 1 else None)


def complete(d, E):
    f = d.dropna(subset=KEEP)
    return f[(f.time > 0) & f.index.isin(E.index)]


def build_geo():
    """the seven GEO cohorts: name -> (clinical table, gene table)"""
    want = set(json.load(open(LISTS + "/want.json")))
    D = {}
    for n, p in COHORTS.items():
        f = "GSE4922-GPL96" if n == "GSE4922" else n
        E, _ = genes(matrix(f + "_series_matrix.txt.gz"), platform(GEO_FILES / f"{p}.annot.gz"), want)
        D[n] = (complete(clin(n, "GPL96" if n == "GSE4922" else None), E), E)
    rows = []
    on = False
    with gzip.open(GF + "GSE22219_family.soft.gz", "rt", errors="replace") as h:
        for l in h:
            if l.startswith("!platform_table_begin"):
                on = True
                continue
            if l.startswith("!platform_table_end"):
                break
            if on:
                rows.append(l)
    p = pd.read_csv(io.StringIO("".join(rows)), sep="\t", dtype=str)
    _, ent = entrez_numbers()
    a = pd.DataFrame(
        {"ID": p.ID, "Gene ID": p.Symbol.map(lambda s: ent(s) if isinstance(s, str) else None)}
    ).dropna()
    X = matrix("GSE22219_series_matrix.txt.gz")
    X.index = X.index.astype(str)
    E, _ = genes(X, a, want)
    D["GSE22219"] = (complete(clin("GSE22219"), E), E)
    return D


def build_scanb():
    """gene table of SCAN-B (GSE96058)"""
    want = set(json.load(open(LISTS + "/want.json")))
    off, ent = entrez_numbers()
    keep = {}
    with gzip.open(
        GF + "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz", "rt"
    ) as h:
        hd = [x.strip('"\n') for x in h.readline().split(",")]
        for l in h:
            s = l[:60].split(",", 1)[0].strip('"')
            e = ent(s)
            if e in want and (e not in keep or off.get(s) == e):
                keep[e] = np.array(l.rstrip("\n").split(",")[1:], np.float32)
    return pd.DataFrame(keep, index=hd[1:])


if __name__ == "__main__":
    D = build_geo()
    pickle.dump(D, open(C + "/geo_cohorts.pkl", "wb"))
    print({k: len(x[0]) for k, x in D.items()})
    S = build_scanb()
    S.to_pickle(C + "/scanb_expr.pkl")
    print("SCAN-B", S.shape)
