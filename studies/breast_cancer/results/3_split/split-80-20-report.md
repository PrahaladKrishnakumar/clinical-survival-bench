# 80:20 split: do models trained on combined data make better predictions?

2026-12-27. Follow-up of the [first benchmark](../2_benchmark/benchmark-report.md). The plan was written before the scores. No Kaggle competition data is used.

## 1. Answer

**Yes, but the gain is very small.** With an 80:20 split, combined training data increased the C-index by 0.005 on average (95% interval 0.001 to 0.009; mean of 12 models and three datasets).

- The gain is proved for Rotterdam (+0.003) and METABRIC (+0.007) by the rule in the plan. It is not proved for GBSG2 (+0.005), because its test part is small.
- When the 12 models are blended into one prediction, the mean gain is +0.002, and it is not proved (-0.002 to 0.006).
- A change of 0.005 is too small to change the care of a patient. The model puts approximately 5 more pairs of patients in 1,000 in the correct order.

## 2. Method

| Test part | Own training data (80%) | Combined training data (80% of all three) | Test patients (20%) |
|---|---|---|---|
| Rotterdam | approximately 2,385 | approximately 4,376 | approximately 597 |
| GBSG2 | approximately 549 | approximately 4,376 | approximately 137 |
| METABRIC | approximately 1,442 | approximately 4,376 | approximately 361 |

- Each model learned two times: from the 80% of one dataset (own), and from the 80% of all three datasets (combined). Both versions predicted the same 20% test patients.
- Ten different 80:20 splits were used: two rounds of five. In each round, each patient is in the test part one time. All results are means of the ten splits.
- Same 12 models, six factors and label (relapse or death within 3 years) as in the first benchmark. Settings were selected inside the 80% only.

## 3. Main result

| Test part | Own data | Combined data | Difference (95% interval) | Models with a higher score | Models with an interval above 0 |
|---|---|---|---|---|---|
| Rotterdam | 0.702 | 0.705 | **+0.003 (0.001 to 0.005)** | 12 of 12 | 6 of 12 |
| GBSG2 | 0.687 | 0.692 | +0.005 (-0.006 to 0.015) | 11 of 12 | 0 of 12 |
| METABRIC | 0.674 | 0.681 | **+0.007 (0.003 to 0.012)** | 12 of 12 | 5 of 12 |
| Mean of the three | | | **+0.005 (0.001 to 0.009)** | | |

Values are the mean C-index of the 12 models. Bold: the interval is above 0.

![C-index difference for each model](split8020_differences.png)

The figure shows combined minus own data. A point on the right of the line means that combined data is better. The lines are 95% intervals.

**Check without the weakest model.** The support vector machine has the largest gain on METABRIC (+0.031). Without it, the mean gain of the other 11 models is +0.004 (0.0002 to 0.008). This check was not in the plan. The gain stays, but it is close to the limit of proof.

## 4. Result of each model

C-index in the 20% test patients:

| Model | Rotterdam: own | Rotterdam: combined | GBSG2: own | GBSG2: combined | METABRIC: own | METABRIC: combined |
|---|---|---|---|---|---|---|
| L1 | 0.705 | 0.707 | 0.693 | 0.697 | 0.687 | 0.693 |
| ElasticNet | 0.705 | 0.707 | 0.692 | 0.696 | 0.688 | 0.693 |
| Ridge | 0.705 | 0.707 | 0.693 | 0.697 | 0.689 | 0.693 |
| ExtraTrees | 0.700 | 0.702 | 0.676 | 0.679 | 0.674 | 0.681 |
| XGBoost | 0.703 | 0.707 | 0.682 | 0.694 | 0.678 | 0.684 |
| CatBoost | 0.707 | 0.709 | 0.695 | 0.697 | 0.681 | 0.687 |
| LightGBM | 0.702 | 0.706 | 0.685 | 0.691 | 0.677 | 0.681 |
| SVM | 0.680 | 0.685 | 0.674 | 0.680 | 0.578 | 0.609 |
| NeuralNet | 0.704 | 0.710 | 0.686 | 0.691 | 0.688 | 0.693 |
| TabICL | 0.706 | 0.709 | 0.690 | 0.697 | 0.687 | 0.691 |
| Cox | 0.706 | 0.708 | 0.695 | 0.699 | 0.688 | 0.692 |
| Forest | 0.703 | 0.705 | 0.688 | 0.687 | 0.674 | 0.678 |
| Blend of all 12 | 0.707 | 0.709 | 0.694 | 0.695 | 0.687 | 0.690 |

The Cox model is again as good as the more complex models.

## 5. All 4,095 combinations of the 12 models

| Test part | Median, own data | Median, combined data | Sets where combined is better | Mean difference (95% interval) |
|---|---|---|---|---|
| Rotterdam | 0.707 | 0.709 | 100% | **+0.002 (0.0003 to 0.004)** |
| GBSG2 | 0.694 | 0.695 | 89% | +0.001 (-0.009 to 0.012) |
| METABRIC | 0.686 | 0.690 | 100% | +0.004 (-0.001 to 0.009) |

The sets use the same patients and the same models. They are not 4,095 independent tests.

## 6. Other scores

| Test part | AUC: own | AUC: combined | Brier: own | Brier: combined | Predicted risk: own | Predicted risk: combined | Observed risk |
|---|---|---|---|---|---|---|---|
| Rotterdam | 0.730 | 0.733 | 0.181 | 0.181 | 30.9% | 30.5% | 31.0% |
| GBSG2 | 0.721 | 0.727 | 0.198 | 0.196 | 36.0% | 33.7% | 35.7% |
| METABRIC | 0.694 | 0.702 | 0.146 | 0.146 | 20.2% | 21.8% | 20.3% |

Combined data makes the order of the patients a little better. But the mean predicted risk is nearer to the observed risk with own data for all three datasets. The reason is that the combined model does not know from which dataset a patient comes.

## 7. One split is not sufficient

The score depends strongly on the split. For GBSG2, the C-index with combined data was between 0.637 and 0.731 in the ten splits. The difference (combined minus own) was between -0.013 and +0.010. With only one 80:20 split, the answer could be wrong by chance.

## 8. How this agrees with the first benchmark

| Question | Answer |
|---|---|
| First benchmark: the test hospital is new, and the model has none of its patients. Is combined better than the best single dataset? | No, equal. |
| This benchmark: the model has patients of the test hospital. Does it help to add the other datasets? | Yes, by a very small quantity. |

Extra check, not in the plan: models that never saw the test dataset (trained on the other two) had a C-index of 0.703 (Rotterdam), 0.689 (GBSG2) and 0.679 (METABRIC) on the same test patients. This is approximately equal to own data. Thus the relation between the six factors and relapse is almost the same in the three datasets.

## 9. Limits

- The 80:20 split tests patients from the same datasets. It says less about a new hospital than the first benchmark.
- The intervals include the chance in the test patients. They include the chance in the training patients only in part.
- The training parts of the ten splits have many patients in common. The ten splits are not independent.
- The counts of models have no correction for the number of tests.
- Only six factors and old treatments. Do not use these models for patient care.

## Files and data credit

The tables are in this folder. The code is in the folder above: see the [guide of the studies](../../README.md). For the sources and the credit, see [DATA.md](../../DATA.md).
