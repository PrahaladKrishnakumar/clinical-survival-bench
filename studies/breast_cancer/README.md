# Studies on three public breast cancer cohorts

Does a model that learns from combined cohorts predict relapse better? This folder has the code, the reports and the result tables of seven studies on Rotterdam, GBSG2 and METABRIC. Studies 6 and 7 also use gene cohorts from GEO. The plan of each study was written before its scores. The plans are not public.

| Study here | Study in the paper | Question | Code | Report, tables |
|---|---|---|---|---|
| 1 | not in the paper | Does a Cox model from two cohorts work in the third? | `study1_transfer.py` | [results/1_transfer](results/1_transfer) |
| 2 | 1 | Cross-cohort benchmark: 12 models, 4,095 model sets | `study2_benchmark.py` | [results/2_benchmark](results/2_benchmark) |
| 3 | 2 | 80:20 splits: own data against combined data | `study3_split.py` | [results/3_split](results/3_split) |
| 4 | 3 | Learning curve: with how many own patients do other cohorts help? | `study4_learning_curve.py` | [results/4_learning_curve](results/4_learning_curve) |
| 5 | 4 | Can a few own patients correct the risk level? | `study5_risk_level.py` | [results/5_risk_level](results/5_risk_level) |
| 6 | 5 | Do more factors or gene data help? | `study6_more_factors.py`, `study6/` | [results/6_more_factors](results/6_more_factors) |
| 7 | 6 | After a review of the paper: real small cohorts, a cohort with modern treatment, a stable gene method, and the uncertainty of the training | `study7/` | [results/7_after_review](results/7_after_review) |

## Run

Python 3.12 was used. From the main folder of the repository:

```bash
pip install -r studies/breast_cancer/requirements.txt   # the versions of the check on 2026-12-28
pip install -e .
cd studies/breast_cancer
python study1_transfer.py
python study2_benchmark.py
python study3_split.py            # needs study 2
python study4_learning_curve.py
python study5_risk_level.py       # needs study 4
```

The first script downloads the data (15 MB). See [DATA.md](DATA.md) for the sources and the credit. New tables and figures go to `output/`. If you stop a script, the next run continues from the stored models. These variables change the folders and the number of processes: `CSB_DATA`, `STUDY_OUTPUT`, `STUDY_JOBS`.

Study 6:

```bash
python study6/download.py metabric         # METABRIC genes: 4,062 requests, more than one hour
python study6_more_factors.py clinical     # options 1 to 4
python study6/download.py                  # GEO files
python study6/genes.py                     # makes the gene tables
python study6_more_factors.py genes        # option 5
python study6_more_factors.py genes GSE19615   # option 5 again without one cohort
python study6_more_factors.py stability    # option 5 with other random divisions
```

Study 7 needs the files and the stored models of study 6 (`clinical` and `genes`) and the tables of study 4:

```bash
cd study7
python small_cohorts.py 250      # seven real small cohorts
python modern.py 300             # SCAN-B
python genes_stable.py 300       # stable gene method
python uncertainty.py            # studies 2 to 4 with the chance in the training
python why_scanb.py              # exploratory: why did other cohorts not help in SCAN-B?
python full_boot.py 0 101 fast && python full_boot.py 0 9 tabicl   # studies 2, 5 and 6: all models trained again in 100 repeats, slow
python summary_studies.py && python summary_new.py && python summary_full_boot.py && python holm.py   # the tables, in this order
python final_checks.py           # not planned: checks made after all results were known
python measurement_checks.py     # exploratory: do different measurements explain the gain?
python her2.py 250               # exploratory: patients treated with trastuzumab
python pca.py && python figure_pca.py   # how much do the patients of the cohorts overlap?
# exploratory, also after all results were known: calibration and decision curves
python clinical_value.py study3 && python clinical_value.py boot3 400
python clinical_value.py scanb 250 && python clinical_value.py small 100
python summary_clinical.py
```

The number is the count of bootstrap repeats.

**When do other cohorts help?** Study 4 found +0.046 in the C-index with 100 own patients. Study 7 found two limits. In SCAN-B (death within 5 years), other cohorts did not help: -0.016 (-0.108 to 0.076). In seven real small cohorts, the gain was +0.058 (0.004 to 0.111), which is not significant after the correction for four tests (p = 0.10) or for all 13 main tests (p = 0.20).

**The gene result with and without GSE19615.** The article behind this cohort (Li 2010, doi 10.1038/nm.2090) got an editorial expression of concern in December 2025 (doi 10.1038/s41591-025-04149-w). With all eight cohorts, genes gave +0.031 in the C-index (99% interval 0.012 to 0.051). The planned run without this cohort did not pass the main test: +0.013 (-0.011 to 0.038). Later checks, which were not planned, show the reason: one random division of the data in the selection of the penalty. The mean of 21 divisions is +0.029 with this cohort (0.010 to 0.049) and +0.030 without it (0.011 to 0.050). See [results/6_more_factors/without_GSE19615](results/6_more_factors/without_GSE19615).

`python figures_5_and_6.py` draws the figures of studies 5 and 6 from the published tables.

## Which code made which result

- Studies 1, 2, 3 and 6 use `paper_models.py`, which was written before the package. Studies 4 and 5 use the package `clinical_survival_bench`. Study 7 uses its own Cox model (`study7/common.py`), with a ridge penalty that is selected in the training data.
- The package gives the same scores as `paper_models.py` for 10 of the 12 models in study 2 (3 years). ExtraTrees and SVM differ by up to 0.0013 and 0.0026 in the C-index, because the weights are rounded in a different way.
- The study scripts were cleaned for this repository: file paths, downloads, figure style and code format. The calculations did not change. The check is in [CHECKS.md](CHECKS.md).

These models are for research only. Do not use them for the care of patients.
