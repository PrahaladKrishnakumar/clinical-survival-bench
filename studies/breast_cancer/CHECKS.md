# Checks of the cleaned code (2026-12-28)

The study scripts were cleaned for this repository. Then they were run again, and the new tables were compared with the published tables in `results/`.

| Study | What was run again | Result |
|---|---|---|
| Data table | Built again from the source files | The same 5,471 patients, byte for byte |
| 1 | All steps | All tables agree (largest difference 3e-13) |
| 2 | All steps (12 models trained again, 4,095 sets, 900 same-size models) | All tables agree (largest difference 4e-7) |
| 3 | All steps (480 models trained again) | All tables agree (largest difference 6e-17) |
| 4 | All scores, intervals and model sets, from the 3,156 stored model results of the published study | All tables agree exactly |
| 5 | All steps, from the stored predictions of study 4 | All tables agree exactly |
| 6, options 1 to 4 | All scores and intervals, from 1,842 stored predictions. 18 of these models were trained again | All tables agree (rounding only). The 18 models give the same predictions |
| 6, option 5 | All steps (Cox models trained again from the stored gene tables) | All four tables are the same, byte for byte |
| 6, option 5 without GSE19615 | All steps, compared with an independent run of the first code | All four tables agree exactly |
| 6, stability of option 5 | 42 runs and all the checks | Both tables agree exactly with the first code |
| 6, GEO data | The seven Affymetrix and Illumina cohorts, built again from the GEO files | The same patients and gene values |
| 7, exploratory SCAN-B analysis, 200 draws, each split of the learning curve | All steps, from the source files and the stored predictions of study 4 | All four tables agree. One of 5,070 values differs in the last digit (0.000006) |

Not checked again:

- Study 7, the four main tests: the bootstrap repeats take some hours. The tables are from the first run of the same calculations. Only the file paths and the code format changed.
- The download of the 4,062 METABRIC genes and of the SCAN-B expression file. The check used the stored gene tables of the published study.
- The addresses of the METABRIC clinical data are the same as in the study, but the check read files that were already on the computer.
- cBioPortal and `gene_info` can change. Then the numbers can be different. `datasets.py` gives a warning if the clinical table changes.
