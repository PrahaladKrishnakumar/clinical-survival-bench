# Data sources, licenses and credit

This repository contains **no patient-level data**. The scripts download the data from its public sources. You must follow the terms of each source.

| Data | Source | Terms found on 2026-12-28 |
|---|---|---|
| METABRIC, clinical factors, relapse and gene values | cBioPortal, study `brca_metabric` | cBioPortal [says](https://docs.cbioportal.org/user-guide/faq/) that its data is generally under the ODC Open Database License (ODbL). It asks for credit to cBioPortal and to the original studies |
| Rotterdam, GBSG2 | R package `survival` (files `rotterdam`, `gbsg`), as CSV files from [Rdatasets](https://github.com/vincentarelbundock/Rdatasets) | The R package has the license LGPL (>= 2). We found no separate license statement for the two datasets |
| GSE7390, GSE4922, GSE21653, GSE42568, GSE45255, GSE19615, GSE22219, GSE58984, GSE55348, GSE96058 (SCAN-B) | NCBI GEO | NCBI puts no restriction on the data, but the submitters can have rights. See the [NCBI notice](https://www.ncbi.nlm.nih.gov/home/about/policies/) |
| Hallmark gene sets (`gene_lists/hallmark.json`) | MSigDB v2024.1 | [CC BY 4.0](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp). Credit: MSigDB, Broad Institute, MIT and Regents of the University of California. Change: gene symbols were changed to Entrez numbers |
| `gene_lists/o16.json` | The 16 cancer genes of the 21-gene recurrence score, as Entrez numbers | A list of names |
| `gene_lists/want.json` | Made by `gene_lists/build_gene_lists.py` from the two lists above and the GPL96 annotation file of GEO | |
| PREDICT version 2 (`study8/predict_v2.py`) | Published formula: Candido dos Reis et al. 2017, [doi:10.1186/s13058-017-0852-3](https://doi.org/10.1186/s13058-017-0852-3). The coefficients were compared with the R package `nhs.predict` 1.4.0 (CRAN, license GPL-2) | The formula was written again in Python. No file of the package is in this repository |

The MIT license of this repository is for the code and the text. It is not for the data of these sources.

## Papers to cite

- METABRIC: Curtis et al. 2012, [doi:10.1038/nature10983](https://doi.org/10.1038/nature10983). Pereira et al. 2016, [doi:10.1038/ncomms11479](https://doi.org/10.1038/ncomms11479). Relapse data: Rueda et al. 2019, [doi:10.1038/s41586-019-1007-8](https://doi.org/10.1038/s41586-019-1007-8).
- GBSG2: Schumacher et al. 1994, [doi:10.1200/JCO.1994.12.10.2086](https://doi.org/10.1200/JCO.1994.12.10.2086).
- Rotterdam: Royston and Altman 2013, [doi:10.1186/1471-2288-13-33](https://doi.org/10.1186/1471-2288-13-33).
- cBioPortal: Cerami et al. 2012, Gao et al. 2013, de Bruijn et al. 2023. The cBioPortal FAQ has the full references.

- SCAN-B: Saal et al. 2015, [doi:10.1186/s13073-015-0131-9](https://doi.org/10.1186/s13073-015-0131-9). Brueffer et al. 2018, [doi:10.1200/PO.17.00135](https://doi.org/10.1200/PO.17.00135).

## The combined table

`clinical_survival_bench.datasets.breast_cancer_table()` makes one table of 5,471 patients: Rotterdam 2,982, GBSG2 686, METABRIC 1,803. It gives a warning if the result is not the same as the table of the published studies. A source can change, and cBioPortal gives no version number for METABRIC.

| Column | Meaning |
|---|---|
| `dataset`, `id` | Cohort and patient number |
| `age`, `meno`, `size`, `grade3`, `nodes`, `er_pos`, `pr_pos`, `hormon`, `chemo` | Age, after menopause, tumor size group in mm, grade 3, positive lymph nodes, estrogen and progesterone receptor, hormone therapy, chemotherapy (empty for GBSG2: the file has no such column) |
| `time`, `event` | Relapse or death from any cause, in days |
| `time_lib`, `event_lib` | The same, but late deaths in Rotterdam also count (sensitivity analysis) |
| `er_pos20`, `relapse` | Receptor limit of 20 in place of 10; relapse only |

In METABRIC, patients with stage 4 cancer, angiosarcoma, or no survival data are left out. See `results/1_transfer/metabric_selection.csv`.
