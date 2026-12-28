# Learning curve: with how many own patients do other cohorts help?

2026-12-28. Three public breast cancer cohorts (METABRIC, GBSG2, Rotterdam), 12 models, made with Clinical-Survival-Bench (version 0.1.1, then named cohortbench). The plan was written before the scores. No Kaggle competition data is used.

## 1. Answer

**A small hospital gains clearly from the patients of other cohorts.** With only 100 own patients, combined data increased the C-index by **0.046** (95% interval 0.038 to 0.054; mean of 12 models and three cohorts). This was the main test, and it is proved.

- **The gain becomes smaller with more own patients:** +0.023 at 200 and +0.014 at 400.
- **It did not reach zero.** At 1,400 own patients it was still +0.005 (Rotterdam) and +0.008 (METABRIC). This is too small to be important for the care of a patient.
- **The other cohorts give almost all of the gain.** Models that saw no own patient at all were almost as good as the combined models. Own patients added only 0.001 to 0.005.
- **More own patients did not beat the other cohorts.** With up to 1,400 own patients, the mean C-index of own data stayed below the mean of "others only".

![Learning curve](learning_curve.png)

Top: mean C-index of the 12 models. Bottom: combined minus own. A value above 0 means that combined data is better. GBSG2 stops at 400, because it has only 686 patients.

## 2. Method

| Training set | Patients |
|---|---|
| Own | 100, 200, 400, 800 or 1,400 patients of the test cohort |
| Combined | The same own patients + all patients of the two other cohorts |
| Others only | All patients of the two other cohorts: 2,489 (test on Rotterdam), 4,785 (GBSG2) or 3,668 (METABRIC) |

- Ten 80:20 splits. The test patients are always the same 20% of the cohort, and no model sees them.
- Same six features, label (relapse or death within 3 years) and models as in the first benchmark. Settings were selected in the training data only.
- 100 own patients include only 12 to 37 patients with an event within 3 years.

## 3. Combined minus own

Difference in C-index, mean of the 12 models (95% interval):

| Own patients | Rotterdam | GBSG2 | METABRIC | Mean of the three |
|---|---|---|---|---|
| 100 | +0.035 (0.028 to 0.043) | +0.045 (0.028 to 0.062) | +0.057 (0.043 to 0.072) | **+0.046 (0.038 to 0.054)** |
| 200 | +0.022 (0.015 to 0.028) | +0.020 (0.008 to 0.032) | +0.026 (0.015 to 0.037) | +0.023 (0.017 to 0.029) |
| 400 | +0.012 (0.007 to 0.016) | +0.012 (0.0004 to 0.023) | +0.018 (0.009 to 0.026) | +0.014 (0.009 to 0.019) |
| 800 | +0.005 (0.002 to 0.008) | - | +0.011 (0.005 to 0.017) | - |
| 1,400 | +0.005 (0.002 to 0.007) | - | +0.008 (0.003 to 0.013) | - |

Bold: the main test. All other values are second results, with no correction for the number of tests. All 13 intervals are above 0, but GBSG2 at 400 is at the limit.

**The answer is weaker for some choices of model:**

- Without the support vector machine, the results are almost the same (+0.047 at 100, +0.013 at 400).
- For a blend of all 12 models, the gain is +0.036 at 100. It is not proved for GBSG2 at 400 (+0.007) and for METABRIC at 1,400 (+0.004).
- For the Cox model alone, the gain is +0.052 at 100. It is not proved for GBSG2 at 200 and 400, and for METABRIC at 800 and 1,400.
- In all 4,095 sets of models, combined was better than own at each size. The sets use the same patients, so they are not independent tests.

## 4. Do own patients add something?

Combined minus others only, mean of the 12 models:

| Own patients | Rotterdam | GBSG2 | METABRIC |
|---|---|---|---|
| 100 | +0.001 (-0.001 to 0.002) | +0.001 (-0.001 to 0.004) | +0.002 (0.0003 to 0.004) |
| 400 | +0.001 (-0.001 to 0.003) | +0.002 (-0.001 to 0.005) | +0.005 (0.001 to 0.008) |
| 1,400 | +0.002 (-0.001 to 0.004) | - | +0.003 (-0.002 to 0.008) |

**For the order of risk: almost nothing.** The METABRIC values come mostly from the support vector machine. Without it, no interval is above 0. For the Cox model the difference is 0.001 or less at each size.

**For the level of risk: a little.** The Brier score was slightly better with own patients (by 0.0003 to 0.0018). The mean predicted risk shows why:

| Test cohort | Observed | Others only | Combined, 100 own | Combined, 400 own | Own only, 100 to 1,400 |
|---|---|---|---|---|---|
| Rotterdam | 31.0% | 29.1% | 29.3% | 29.9% | 30.7% to 31.2% |
| GBSG2 | 35.7% | 31.7% | 32.4% | 33.2% | 35.9% to 37.3% (to 400) |
| METABRIC | 20.3% | 23.7% | 23.2% | 22.7% | 20.2% to 21.4% |

Models from other cohorts put the patients in the correct order, but their risk level is wrong. Own patients have the correct level. A small number of own patients in a large combined set does not correct this much.

## 5. What this means

- **Fewer than approximately 400 own patients:** use the other cohorts. A model from own data alone is clearly weaker.
- **More than approximately 800 own patients:** the choice has little effect on the order of risk.
- **Our interpretation, not tested here:** the best use of a few own patients is probably to correct the risk level of a model from other cohorts, not to train a new model.

This agrees with the 80:20 study. There, each cohort had approximately 549 or more own training patients, and the gain was small (+0.003 to +0.007).

## 6. Limits

- The small sets are random parts of large cohorts. A real small hospital can have other patients, other measurements and more missing values.
- Only six simple features that all three cohorts have. With gene data, more patients can be necessary.
- The ten splits use the same patients again, and the intervals do not include all of the chance in the training patients. Thus the intervals can be too narrow.
- Each patient has the same weight in the combined data. A larger weight for own patients was not tested.
- "Fewer than 400" and "more than 800" describe these three cohorts. They are not general limits.
- The cohorts are old. These models are for research, not for the care of patients.

## Files and data credit

The tables are in this folder. The code is in the folder above: see the [guide of the studies](../../README.md). For the sources and the credit, see [DATA.md](../../DATA.md).
