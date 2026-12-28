"""Download the gene data of study 6 (option 5).

    python study6/download.py            # GEO files, approximately 1 GB
    python study6/download.py metabric   # METABRIC genes, one request for each gene, some hours

The files come from NCBI GEO and cBioPortal. Existing files are not downloaded again.
"""

import gzip
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import DATA, HERE, folder  # noqa: E402

GEO_FILES = DATA / "geo"
FTP = "https://ftp.ncbi.nlm.nih.gov/"
SERIES = {
    "GSE7390": ["matrix/GSE7390_series_matrix.txt.gz"],
    "GSE4922": ["matrix/GSE4922-GPL96_series_matrix.txt.gz"],
    "GSE21653": ["matrix/GSE21653_series_matrix.txt.gz"],
    "GSE42568": ["matrix/GSE42568_series_matrix.txt.gz"],
    "GSE45255": ["matrix/GSE45255_series_matrix.txt.gz"],
    "GSE19615": ["matrix/GSE19615_series_matrix.txt.gz"],
    "GSE22219": ["matrix/GSE22219_series_matrix.txt.gz", "soft/GSE22219_family.soft.gz"],
    "GSE58984": ["matrix/GSE58984_series_matrix.txt.gz"],  # study 7, her2.py
    "GSE55348": ["matrix/GSE55348_series_matrix.txt.gz"],  # study 7, her2.py
    "GSE96058": [
        "matrix/GSE96058-GPL11154_series_matrix.txt.gz",
        "matrix/GSE96058-GPL18573_series_matrix.txt.gz",
        "suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz",
    ],
}
LINKS = [f"{FTP}geo/series/{g[:-3]}nnn/{g}/{f}" for g, files in SERIES.items() for f in files]
LINKS += [f"{FTP}geo/platforms/GPLnnn/{p}/annot/{p}.annot.gz" for p in ("GPL96", "GPL570")]
LINKS += [f"{FTP}gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"]
PROFILE = "https://www.cbioportal.org/api/molecular-profiles/brca_metabric_mrna/molecular-data"


def get(link):
    request = urllib.request.Request(link, headers={"User-Agent": "clinical-survival-bench"})
    return urllib.request.urlopen(request, timeout=300)


def save(link, file):
    if file.exists():
        return
    part = file.with_name(file.name + ".part")
    with get(link) as answer, open(part, "wb") as out:
        while block := answer.read(1 << 20):
            out.write(block)
    part.replace(file)


def metabric_genes(genes, pause=0.5):
    """Gene -> {patient: value}. Saves the state often, thus you can stop and start again."""
    file = folder("6_more_factors")[1] / "metabric_expr.json"
    out = json.loads(file.read_text()) if file.exists() else {}
    for number, gene in enumerate(genes, 1):
        if gene in out:
            continue
        query = dict(sampleListId="brca_metabric_mrna", entrezGeneId=int(gene), projection="SUMMARY")
        with get(PROFILE + "?" + urllib.parse.urlencode(query)) as answer:
            rows = json.load(answer)
        out[gene] = {x["sampleId"]: x["value"] for x in rows if x.get("value") is not None}
        if number % 100 == 0 or number == len(genes):
            file.write_text(json.dumps(out))
            print(number, "of", len(genes), flush=True)
        time.sleep(pause)
    file.write_text(json.dumps({g: v for g, v in out.items() if v}))


def platform(path):
    """Probes of a GEO annotation file that have exactly one gene."""
    text = gzip.open(path, "rt", errors="replace").read()
    rows = text.split("!platform_table_begin\n")[1].split("!platform_table_end")[0]
    d = pd.read_csv(io.StringIO(rows), sep="\t", dtype=str, usecols=["ID", "Gene symbol", "Gene ID"])
    return d[d["Gene ID"].notna() & ~d["Gene ID"].str.contains("///", na=False)]


def read_samples(series):
    """Samples of a GEO series, from the text at the start of its matrix files."""
    samples = []
    for file in SERIES[series]:
        if not file.startswith("matrix/"):
            continue
        rows = {}
        with gzip.open(GEO_FILES / Path(file).name, "rt", errors="replace") as text:
            for line in text:
                if line.startswith("!series_matrix_table_begin"):
                    break
                name, *values = [x.strip('"\r\n') for x in line.split("\t")]
                rows.setdefault(name, []).append(values)
        for i, accession in enumerate(rows["!Sample_geo_accession"][0]):
            cells = [v[i] for v in rows.get("!Sample_characteristics_ch1", []) if ":" in v[i]]
            samples.append(
                dict(
                    accession=accession,
                    title=rows["!Sample_title"][0][i],
                    platform_id=rows["!Sample_platform_id"][0][i],
                    characteristics=[
                        dict(tag=c.split(":", 1)[0].strip(), value=c.split(":", 1)[1].strip()) for c in cells
                    ],
                )
            )
    return samples


if __name__ == "__main__":
    if "metabric" in sys.argv[1:]:
        metabric_genes(json.loads((HERE / "gene_lists" / "want.json").read_text()))
    else:
        GEO_FILES.mkdir(parents=True, exist_ok=True)
        for link in LINKS:
            print(link, flush=True)
            save(link, GEO_FILES / link.rsplit("/", 1)[1])
