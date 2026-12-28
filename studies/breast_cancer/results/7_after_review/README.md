# Study 7: analyses after the review (2026-12-28)

Study 6 in the paper. The plan was written before the scores. "Study 1 to 5" in the tables are the numbers in the paper (here: studies 2 to 6). The code is in [study7](../../study7).

## Main tests

| Test | Difference (95% interval) | p | p after Holm correction for four tests |
|---|---|---|---|
| 1. Seven real small cohorts, C-index, combined minus own | +0.058 (0.004 to 0.111) | 0.034 | 0.102 |
| 2. SCAN-B, death within 5 years, 100 own patients, C-index, combined minus own | -0.016 (-0.108 to 0.076) | 0.73 | 0.73 |
| 3. SCAN-B, risk level corrected with 100 own patients, change of the Brier score | -0.0029 (-0.0063 to 0.0005) | 0.098 | 0.196 |
| 4. Stable gene method without GSE19615, C-index, clinical + genes minus clinical | +0.033 (0.008 to 0.057) | 0.009 | 0.037 |

Over all 13 main tests of the paper, the corrected p of test 1 is 0.20 and of test 4 is 0.10. Only the learning curve with 100 own patients stays significant (corrected p = 0.001). See `final_checks.csv`.

## Tables

| File | Contents |
|---|---|
| `new_tests.csv` | All results of the four tests, with intervals from the full bootstrap |
| `small_cohorts_scores.csv` | Test 1: scores and observed risk in each cohort |
| `modern_cohort_scores.csv` | Tests 2 and 3: SCAN-B, each number of own patients |
| `genes_stable_points.csv` | Test 4: each cohort |
| `why_scanb_draws.csv`, `death_hazard_ratios.csv` | Exploratory: the same design with death in the older cohorts, and the effect of each factor |
| `training_uncertainty.csv`, `learning_curve_each_split.csv.gz`, `draws_of_100_own_patients.csv` | Studies 1 to 3 of the paper, with the chance in the training patients |
| `options_ten_splits.csv` | Study 5 of the paper, options 1 to 4, over the ten splits |
| `full_boot.csv`, `full_boot_repeats.csv.gz` | Wide intervals for studies 1, 4 and 5 of the paper (benchmark, risk level, and options 1 to 3 in a new cohort): all patients drawn again and all models trained again. Made after the results were known |
| `measurement_checks.csv` | **Exploratory.** Do different measurements explain the gain? Without tumor grade, and without the two cohorts that recorded only distant relapse |
| `her2.csv`, `her2_scores.csv`, `her2_repeats.csv.gz` | **Exploratory.** Patients treated with trastuzumab (GSE58984, GSE55348; 146 patients) and HER2-positive patients of SCAN-B. The data is too small for a clear answer |
| `pca_overlap.csv`, `pca_directions.csv`, `pca_genes.csv`, `pca_same_patient.csv`, `pca_repeated_samples.csv` | Descriptive, no outcome is used: how much the patients of the cohorts overlap (PCA of the shared factors and of the genes), and a search for the same patient in two cohorts |
| `final_checks.csv`, `models_at_100.csv` | **Not planned: made after all results were known.** The small cohorts with one cohort removed each time, an interval from the three cohorts only, one correction for all 13 main tests, and the C-index of each model with 100 own patients |
| `clinical_value.csv`, `calibration_curve.csv`, `calibration_each_split.csv`, `decision_curve.csv`, `decision_each_split.csv.gz` | **Exploratory: made after all other results were known.** Calibration and decision curves (net benefit) with 100 own patients |
| `holm.csv` | Correction for many tests, all studies |
| `patients_until_small_gain.csv` | Number of own patients at which the gain falls below 0.01 |
