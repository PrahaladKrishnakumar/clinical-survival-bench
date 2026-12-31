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
| 7, all estimates | All steps, from the source files and the stored predictions of study 4 | All tables agree except the values from the bootstrap repeats of the four main tests (see below). One C-index of 5,070 differs by 0.000006 |
| 7, uncertainty of the training (studies 2 to 4) | The full bootstrap, 400 repeats | The table agrees |
| 7, wide intervals (`full_boot`) | Repeats 0 to 2 of 101, all models except TabICL trained again. All standard errors, from the published repeats | The repeats and the table agree |
| 7, `measurement_checks` | All steps. The intervals of the small cohorts used only a few repeats | All estimates agree |
| 7, trastuzumab (`her2`) | The 20 repeats with the original patients and 12 of the 250 bootstrap repeats, from new downloads of the GEO files | All scores agree |
| 7, overlap of the patients (`pca`) | All steps, and the two figures drawn again | All five tables agree |
| 7, calibration and decision curves | The part with the 12 models and ten splits | All tables agree (rounding only) |
| 8, each split of the scores and simulations | Every script, with new code files and one or more splits for each mode | All matched rows are equal (largest difference 0 at six decimals) |
| 8, `choose` and `robust` | All splits | All values are equal |
| 8, summaries and intervals | From the stored bootstrap repeats of the first run. The first repeats were also calculated again | All tables are equal |

Study 8 was checked on 2026-12-31.

Not checked again:

- Study 8: most of the splits, repeats and simulations. The check used only the first ones.

- Study 7, the intervals and p values of the four main tests, and of the calibration and decision curves for the Cox model. They need 100 to 400 bootstrap repeats, and the check used only a few. The published values are from the first run of the same calculations.
- The download of the 4,062 METABRIC genes and of the SCAN-B expression file. The check used the stored gene tables of the published study.
- The addresses of the METABRIC clinical data are the same as in the study, but the check read files that were already on the computer.
- cBioPortal and `gene_info` can change. Then the numbers can be different. `datasets.py` gives a warning if the clinical table changes.
