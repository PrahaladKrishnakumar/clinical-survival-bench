# Does combined training data make better predictions?

Benchmark of 12 models on three public breast cancer datasets. 2026-12-27. The plan was written before the test scores. No Kaggle competition data is used.

## 1. Answer

**No, not better than the best single dataset.** Models trained on two combined datasets are as good as models trained on the better one of the two. On the mean of the 12 models, they are better than models trained on the weaker one.

- The rule in the plan was: the 95% interval of the C-index difference must be above 0 against **both** single datasets. This was true in **0 of 3 experiments** (label: relapse or death within 3 years).
- Combined data has one clear use. Before the test, you do not know which single dataset is the better one. Combined data protects you from the wrong choice.
- Two results are more positive, but they are not the main test. In experiment 1, the error of the predicted risk (Brier score) was lower than with both single datasets. In experiment 3, the 5-year mean of the 12 models was better than with both.

## 2. The experiments

| Experiment | Training | Test | Events within 3 years in the test dataset |
|---|---|---|---|
| 1 | METABRIC (1,803) + GBSG2 (686) | Rotterdam (2,982) | 31.0% |
| 2 | METABRIC (1,803) + Rotterdam (2,982) | GBSG2 (686) | 35.7% |
| 3 | GBSG2 (686) + Rotterdam (2,982) | METABRIC (1,803) | 20.3% |

- In each experiment, each model learned three times: from each single dataset, and from the two combined.
- All models use the same six factors: age, positive lymph nodes, tumor size, grade 3, estrogen receptor, hormone therapy.
- Settings were selected with 5 stratified folds on the training data only. The linear logistic models use saga with max_iter = 10,000.
- The C-index is the chance that the model puts two patients in the correct order. 0.5 is a guess and 1.0 is perfect.

## 3. Main result

Difference in C-index at 3 years, combined minus single. A value above 0 means that combined is better. The 95% interval is in parentheses.

| Experiment | Against | Mean of 12 models | Blend of all 12 | Mean of 4,095 sets |
|---|---|---|---|---|
| 1 | METABRIC | +0.004 (-0.0002 to 0.007) | -0.001 (-0.005 to 0.003) | -0.001 (-0.005 to 0.003) |
| 1 | GBSG2 | **+0.016 (0.012 to 0.021)** | **+0.008 (0.003 to 0.012)** | **+0.009 (0.004 to 0.014)** |
| 2 | METABRIC | **+0.007 (0.001 to 0.013)** | +0.002 (-0.003 to 0.009) | +0.003 (-0.003 to 0.009) |
| 2 | Rotterdam | +0.001 (-0.005 to 0.006) | 0.000 (-0.007 to 0.006) | 0.000 (-0.006 to 0.006) |
| 3 | Rotterdam | +0.001 (-0.001 to 0.004) | 0.000 (-0.003 to 0.002) | 0.000 (-0.002 to 0.003) |
| 3 | GBSG2 | **+0.023 (0.012 to 0.036)** | +0.012 (-0.001 to 0.026) | **+0.015 (0.002 to 0.029)** |

Bold: the interval is above 0. The mean of 12 models is the main test.

![Differences between combined and single training data](bench_differences.png)

## 4. Result of each model

C-index at 3 years in the test dataset. E1, E2 and E3 are the experiments.

| Model | E1 METABRIC | E1 GBSG2 | E1 combined | E2 METABRIC | E2 Rotterdam | E2 combined | E3 Rotterdam | E3 GBSG2 | E3 combined |
|---|---|---|---|---|---|---|---|---|---|
| L1 | 0.709 | 0.691 | 0.707 | 0.692 | 0.699 | 0.697 | 0.692 | 0.654 | 0.691 |
| ElasticNet | 0.709 | 0.694 | 0.708 | 0.691 | 0.699 | 0.697 | 0.693 | 0.660 | 0.691 |
| Ridge | 0.709 | 0.689 | 0.708 | 0.692 | 0.699 | 0.696 | 0.693 | 0.648 | 0.691 |
| ExtraTrees | 0.688 | 0.691 | 0.691 | 0.673 | 0.675 | 0.677 | 0.677 | 0.668 | 0.678 |
| XGBoost | 0.708 | 0.688 | 0.707 | 0.691 | 0.690 | 0.693 | 0.685 | 0.670 | 0.686 |
| CatBoost | 0.709 | 0.693 | 0.709 | 0.694 | 0.689 | 0.692 | 0.675 | 0.676 | 0.686 |
| LightGBM | 0.705 | 0.687 | 0.705 | 0.685 | 0.688 | 0.689 | 0.681 | 0.656 | 0.685 |
| SVM | 0.643 | 0.638 | 0.681 | 0.629 | 0.677 | 0.681 | 0.588 | 0.571 | 0.587 |
| NeuralNet | 0.704 | 0.701 | 0.704 | 0.688 | 0.694 | 0.693 | 0.693 | 0.684 | 0.693 |
| TabICL | 0.708 | 0.687 | 0.708 | 0.696 | 0.697 | 0.696 | 0.684 | 0.658 | 0.688 |
| Cox | 0.709 | 0.695 | 0.709 | 0.693 | 0.702 | 0.700 | 0.691 | 0.657 | 0.691 |
| Forest | 0.699 | 0.691 | 0.705 | 0.691 | 0.686 | 0.691 | 0.676 | 0.667 | 0.676 |
| Blend of all 12 | 0.711 | 0.702 | 0.709 | 0.694 | 0.696 | 0.696 | 0.690 | 0.677 | 0.690 |
| Best set by cross-validation | 0.709 | 0.695 | 0.709 | 0.693 | 0.698 | 0.699 | 0.688 | 0.657 | 0.687 |

![C-index of each model](bench_models.png)

- **The model type has little effect.** A plain Cox model is as good as the more complex models. No blend gives a clear gain over it.
- The support vector machine is the weakest model. It gains most from combined data (+0.038 against METABRIC in experiment 1). This one model causes most of the mean gain in that comparison.
- "Best set" was selected with cross-validation on the training data. It does not use the test scores.

Number of the 12 models with an interval above 0:

| Experiment | Against the weaker dataset | Against the better dataset |
|---|---|---|
| 1 | 11 of 12 (GBSG2) | 2 of 12 (METABRIC): support vector machine, survival forest |
| 2 | 4 of 12 (METABRIC) | 0 of 12 (Rotterdam) |
| 3 | 8 of 12 (GBSG2) | 2 of 12 (Rotterdam): CatBoost, TabICL |

No model was clearly worse with combined data. These counts have no correction for the number of tests, so a count of 2 is weak evidence.

## 5. All combinations of models

12 models give 4,095 different sets. The order in a set has no effect, because the blend is a mean. Thus permutations give no new results.

| Experiment | Median C-index: first single dataset | Second single dataset | Combined | Sets where combined is better than both |
|---|---|---|---|---|
| 1 | 0.710 (METABRIC) | 0.701 (GBSG2) | 0.709 | 5.9% |
| 2 | 0.693 (METABRIC) | 0.696 (Rotterdam) | 0.696 | 42.3% |
| 3 | 0.689 (Rotterdam) | 0.675 (GBSG2) | 0.689 | 56.0% |

![C-index of all 4,095 sets](bench_4095_sets.png)

**Caution:** the sets use the same patients and the same 12 models. They show that the answer does not depend on one model choice. They are not 4,095 independent tests, and they do not make the evidence 4,095 times stronger. The highest score of all sets is not a fair result, because the test data selects it.

## 6. Error of the predicted risk

The Brier score measures the error of the predicted risk. Lower is better. Values are the mean of the 12 models, combined minus single.

| Experiment | Against | Difference at 3 years (95% interval) |
|---|---|---|
| 1 | METABRIC | **-0.005 (-0.007 to -0.003)** |
| 1 | GBSG2 | **-0.004 (-0.005 to -0.003)** |
| 2 | METABRIC | **-0.011 (-0.017 to -0.006)** |
| 2 | Rotterdam | +0.002 (-0.001 to 0.005) |
| 3 | Rotterdam | 0.000 (0.000 to 0.001) |
| 3 | GBSG2 | **-0.006 (-0.007 to -0.004)** |

In experiment 1, combined data is better than both. The predicted mean risk was 26.7% (METABRIC), 30.7% (GBSG2) and 29.1% (combined), and the observed risk was 31.0%. The plan did not set a pass rule for this score.

## 7. Second time point: 5 years

| Experiment | Against | Mean of 12 models: C-index difference (95% interval) |
|---|---|---|
| 1 | METABRIC | -0.001 (-0.005 to 0.003) |
| 1 | GBSG2 | **+0.024 (0.017 to 0.030)** |
| 2 | METABRIC | +0.004 (-0.002 to 0.010) |
| 2 | Rotterdam | +0.003 (-0.004 to 0.010) |
| 3 | Rotterdam | **+0.005 (0.002 to 0.009)** |
| 3 | GBSG2 | **+0.026 (0.011 to 0.042)** |

Experiment 3 passes the rule at 5 years. But the blend of all 12 models does not (+0.003, -0.001 to 0.006, against Rotterdam). At 5 years, the label is unknown for 41% of the GBSG2 patients, which are part of the training data here. Thus this result is a hint, not a proof.

## 8. More patients or more variety?

Three models learned from 100 random combined sets. Each set had the same number of patients as the larger single dataset. C-index at 3 years:

| Experiment | Model | Larger single dataset | Combined, same number of patients | All combined patients |
|---|---|---|---|---|
| 1 | Cox | 0.709 | 0.708 | 0.709 |
| 1 | L1 logistic | 0.709 | 0.706 | 0.707 |
| 1 | XGBoost | 0.708 | 0.704 | 0.707 |
| 2 | Cox | 0.702 | 0.698 | 0.700 |
| 2 | L1 logistic | 0.699 | 0.695 | 0.697 |
| 2 | XGBoost | 0.690 | 0.692 | 0.693 |
| 3 | Cox | 0.691 | 0.690 | 0.691 |
| 3 | L1 logistic | 0.692 | 0.691 | 0.691 |
| 3 | XGBoost | 0.685 | 0.687 | 0.686 |

Neither more patients nor more variety gives a clear gain. A probable reason is that six simple factors hold a limited quantity of information, and approximately 1,800 patients are sufficient to learn it. This benchmark did not test that reason directly.

## 9. Limits

- Only three datasets. The result can be different with other datasets.
- Only six factors. Gene data can need more patients, so combined data can have a larger effect there.
- The intervals include the chance in the test patients. They do not include the chance in the training patients.
- The three experiments use the same three datasets again. They are not independent.
- The patients had old treatments. Do not use these models for patient care.
- The label is unknown for 19% of the GBSG2 patients at 3 years. The other patients got a larger weight to correct this.
- One correction was made before the test scores were read: TabICL does not accept patient weights, and the first method made it too sure.

## Files and data credit

The tables are in this folder. The code is in the folder above: see the [guide of the studies](../../README.md). For the sources and the credit, see [DATA.md](../../DATA.md).
