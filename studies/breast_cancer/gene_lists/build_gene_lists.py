"""Makes o16.json, hallmark.json, want.json, GPL96.csv and GPL570.csv.

Usage: python build_inputs.py SOURCE_FOLDER OUTPUT_FOLDER
SOURCE_FOLDER holds: Homo_sapiens.gene_info.gz, GPL96.annot.gz, GPL570.annot.gz and
human.sets.tsv (one gene set in each line: name, then gene symbols, tab-separated).
"""

import gzip, io, json, sys
from pathlib import Path
import pandas as pd

O16 = "MKI67 AURKA BIRC5 CCNB1 MYBL2 GRB7 ERBB2 ESR1 PGR BCL2 SCUBE2 MMP11 CTSV GSTM1 CD68 BAG1".split()


def platform(path):
    """probes of a GEO annotation file that have exactly one gene"""
    text = gzip.open(path, "rt", errors="replace").read()
    table = text.split("!platform_table_begin\n")[1].split("!platform_table_end")[0]
    d = pd.read_csv(io.StringIO(table), sep="\t", dtype=str, usecols=["ID", "Gene symbol", "Gene ID"])
    return d[d["Gene ID"].notna() & ~d["Gene ID"].str.contains("///", na=False)]


def main(src, out):
    probes = {p: platform(src / f"{p}.annot.gz") for p in ("GPL96", "GPL570")}
    for p, d in probes.items():
        d.to_csv(out / f"{p}.csv", index=False)
    gi = pd.read_csv(
        src / "Homo_sapiens.gene_info.gz", sep="\t", usecols=["GeneID", "Symbol", "Synonyms"], dtype=str
    )
    official, synonyms = dict(zip(gi.Symbol, gi.GeneID)), {}
    for g, s in zip(gi.GeneID, gi.Synonyms):
        for x in s.split("|"):
            if x != "-":
                synonyms.setdefault(x, set()).add(g)

    def entrez(symbol):
        """official symbol first, then a synonym that belongs to one gene only"""
        return official.get(symbol) or (
            next(iter(synonyms[symbol])) if len(synonyms.get(symbol, ())) == 1 else None
        )

    sets = {}
    for line in open(src / "human.sets.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0].startswith("HALLMARK_"):
            sets[f[0][9:]] = [entrez(x) for x in f[1:] if entrez(x)]
    o16 = {s: entrez(s) for s in O16}
    on_chip = set(probes["GPL96"]["Gene ID"])
    want = list(o16.values()) + sorted(({g for v in sets.values() for g in v} & on_chip) - set(o16.values()))
    for name, x in (("hallmark", sets), ("o16", o16), ("want", want)):
        json.dump(x, open(out / f"{name}.json", "w"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
