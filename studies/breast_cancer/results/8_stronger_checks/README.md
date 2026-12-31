# Study 8: stronger comparisons and breaking points (2026-12-31)

**Exploratory.** All analyses in this folder were made after all other results were known. They are in no plan, and they have no correction for the number of tests. They were made after version 1 of the paper (doi 10.5281/zenodo.25740668), so that version does not contain them. The code is in [study8](../../study8).

"Older cohorts" are Rotterdam, GBSG2 and METABRIC. "External" is a model from other cohorts only. "Combined" gives each patient the same weight. "Update" starts from the external model and changes it with the own patients.

## Results

| Question | Answer | Table |
|---|---|---|
| Is a published model without training sufficient? | PREDICT version 2, C-index with 100 own patients: 0.690 in the older cohorts (own data 0.659, external 0.697), and 0.786 in SCAN-B (own data 0.743, external 0.724). In the seven small cohorts, with shared factors only, the external model was better (0.694 against 0.667) | `predict_v2*.csv` |
| Is an own model better than a simple points score? | Not with 100 own patients in the older cohorts (0.660 against 0.664) | `baselines.csv` |
| Is equal mixing the best way to use other cohorts? | Not always. In SCAN-B with 400 or more own patients, equal mixing was **worse** than own data (400: -0.036, -0.065 to -0.007). The update did not have this problem | `study6_intervals.csv`, `baselines.csv` |
| Does the framework show a gain from useless data? | No, with 11 types of model | `framework_shuffle.csv`, `framework_models_models.csv` |
| Does the gain stay with missing values, measurement errors, one external cohort, or later patients? | Yes, +0.035 to +0.052 | `framework_models_data.csv`, `robust.csv` |
| Where does each method stop working? | An own Cox model needs approximately 30 to 60 events to pass the points score. External data fails when the effects of the factors are different (agreement 0.75 in SCAN-B, 0.98 or higher in the older cohorts). The effect of ER changes its direction after some years | `breaking_*.csv` |
| Can a correction by model fitting repair this? | In part. In the older cohorts, no correction was clearly better than the external model. Weights for similar patients helped only in SCAN-B (+0.021, 0.007 to 0.035) | `corrections_*.csv` |

The main result did not change: with 100 own patients in the older cohorts, other cohorts increased the C-index by 0.046 (0.030 to 0.061, with the chance in the training).

**What this means.** Test a published model first, because it needs no training. External patient data is the second choice when own patients are few.

## Tables

| File | Contents |
|---|---|
| `baselines.csv` | Points score, own data (with and without a penalty), external, combined, update. Differences with intervals from the full bootstrap |
| `study6_intervals.csv` | Study 7 (study 6 of the paper): more exact intervals. `lo_old`, `hi_old`: the planned interval |
| `subgroups.csv`, `choose.csv`, `sample_size.csv`, `robust.csv` | Groups of patients; can own patients select the better source; the sample size of Riley et al.; other time limits |
| `framework_shuffle.csv`, `framework_scores.csv`, `framework_noage*.csv` | False-gain control; Uno's C-index and Brier score; SCAN-B without age |
| `framework_coverage*.csv`, `framework_boot_check.csv`, `framework_models_sim.csv` | Simulations of the intervals |
| `framework_models_data.csv`, `_local.csv`, `_models.csv`, `_scanb.csv` | Changed data, smaller own models, 11 types of model, SCAN-B with ten types |
| `predict_v2.csv`, `predict_v2_differences.csv`, `predict_v2_whole.csv`, `predict_v2_shared.csv`, `predict_v2_scanb.csv` | PREDICT version 2: each split, differences, complete cohorts, shared factors only, own models with the same factors |
| `breaking_small.csv`, `breaking_shift.csv`, `breaking_theory.csv`, `breaking_time.csv`, `breaking_level.csv` | Few own patients, simulated differences, agreement and break-even point, effects by period, correction of the risk level |
| `corrections_main.csv`, `_diff.csv`, `_spread.csv`, `_boot.csv`, `_trees.csv`, `_time.csv` | Weights for similar patients, joint model with own effects, XGBoost from the external model, separate effects by period |

No file has a row for a single patient.
