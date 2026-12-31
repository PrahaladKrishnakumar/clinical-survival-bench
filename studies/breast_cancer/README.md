# Studies on three public breast cancer cohorts

Does a model that learns from combined cohorts predict relapse better? This folder has the code, the reports and the result tables of eight studies on Rotterdam, GBSG2 and METABRIC. Studies 6, 7 and 8 also use cohorts from GEO. The plan of each of the first seven studies was written before its scores. The plans are not public. Study 8 has no plan: it is exploratory.

| Study here | Study in the paper | Question | Code | Report, tables |
|---|---|---|---|---|
| 1 | not in the paper | Does a Cox model from two cohorts work in the third? | `study1_transfer.py` | [results/1_transfer](results/1_transfer) |
| 2 | 1 | Cross-cohort benchmark: 12 models, 4,095 model sets | `study2_benchmark.py` | [results/2_benchmark](results/2_benchmark) |
| 3 | 2 | 80:20 splits: own data against combined data | `study3_split.py` | [results/3_split](results/3_split) |
| 4 | 3 | Learning curve: with how many own patients do other cohorts help? | `study4_learning_curve.py` | [results/4_learning_curve](results/4_learning_curve) |
| 5 | 4 | Can a few own patients correct the risk level? | `study5_risk_level.py` | [results/5_risk_level](results/5_risk_level) |
| 6 | 5 | Do more factors or gene data help? | `study6_more_factors.py`, `study6/` | [results/6_more_factors](results/6_more_factors) |
| 7 | 6 | After a review of the paper: real small cohorts, a cohort with modern treatment, a stable gene method, and the uncertainty of the training | `study7/` | [results/7_after_review](results/7_after_review) |
| 8 | not in version 1 | Exploratory: a published model (PREDICT), a points score, an update of the external model, tests of the framework, breaking points and corrections | `study8/` | [results/8_stronger_checks](results/8_stronger_checks) |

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

Study 8 needs the files of studies 6 and 7, the predictions of study 4 and the tables of study 7:

```bash
cd study8
python baselines.py 40 points && python baselines.py 200 boot 0 200 && python baselines.py 200 s6 0 200   # slow
python summary_baselines.py && python summary_study6.py
python subgroups.py && python choose.py 60 && python sample_size.py && python robust.py 40 && python exact_index.py
python framework.py shuffle 40 && python framework.py scores 40 && python framework.py noage 40 && python framework.py coverage 1000
python framework_boot.py noage 0 100 && python framework_boot.py check 40 40 && python summary_framework.py
python framework_models.py data 40 && python framework_models.py models 10 && python framework_models.py scanb 20
python framework_models.py simmodels 0 30       # writes cache/framework_models_sim_0.csv
python predict_v2.py points 40 && python predict_v2.py boot 0 100
python predict_v2_checks.py                      # needs R and a copy of the package nhs.predict (variable NHS)
python predict_v2_shared.py && python predict_v2_scanb.py
python breaking_points.py small 60 && python breaking_points.py shift 25
python breaking_points.py theory && python breaking_points.py time && python breaking_points.py level
python corrections.py main 60 && python corrections.py trees 60 && python corrections.py time
python summary_corrections.py && python corrections_boot.py 60
```

**When do other cohorts help?** Study 4 found +0.046 in the C-index with 100 own patients. Study 7 found two limits. In SCAN-B (death within 5 years), other cohorts did not help: -0.016 (-0.108 to 0.076). In seven real small cohorts, the gain was +0.058 (0.004 to 0.111), which is not significant after the correction for four tests (p = 0.10) or for all 13 main tests (p = 0.20).

Study 8 adds a third limit: with 400 or more own patients in SCAN-B, equal mixing with the older cohorts was worse than own data (-0.036, -0.065 to -0.007). It also shows that the published model PREDICT, without any training, was almost as good as external data in the older cohorts and better in SCAN-B.

**The gene result with and without GSE19615.** The article behind this cohort (Li 2010, doi 10.1038/nm.2090) got an editorial expression of concern in December 2025 (doi 10.1038/s41591-025-04149-w). With all eight cohorts, genes gave +0.031 in the C-index (99% interval 0.012 to 0.051). The planned run without this cohort did not pass the main test: +0.013 (-0.011 to 0.038). Later checks, which were not planned, show the reason: one random division of the data in the selection of the penalty. The mean of 21 divisions is +0.029 with this cohort (0.010 to 0.049) and +0.030 without it (0.011 to 0.050). See [results/6_more_factors/without_GSE19615](results/6_more_factors/without_GSE19615).

`python figures_5_and_6.py` draws the figures of studies 5 and 6 from the published tables.

## Which code made which result

- Studies 1, 2, 3 and 6 use `paper_models.py`, which was written before the package. Studies 4 and 5 use the package `clinical_survival_bench`. Study 7 uses its own Cox model (`study7/common.py`), with a ridge penalty that is selected in the training data. Study 8 uses the functions of study 7.
- The package gives the same scores as `paper_models.py` for 10 of the 12 models in study 2 (3 years). ExtraTrees and SVM differ by up to 0.0013 and 0.0026 in the C-index, because the weights are rounded in a different way.
- The study scripts were cleaned for this repository: file paths, downloads, figure style and code format. The calculations did not change. The check is in [CHECKS.md](CHECKS.md).

These models are for research only. Do not use them for the care of patients.
