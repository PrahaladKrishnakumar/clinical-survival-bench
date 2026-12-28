# Method

## 1. Label and weights

The label is 1 if the patient has the event by the horizon, and 0 if the patient is followed after the horizon without the event. If the follow-up ended before the horizon without an event, the label is unknown. These patients get weight 0. The other patients get the weight 1 / (probability to be still in follow-up). This is inverse probability of censoring weighting. The probability is a Kaplan-Meier estimate in each cohort. The largest possible weight is 50.

The Cox model and the survival forest use the full follow-up up to the horizon. The other models use the label and the weights.

Each Cox fit is checked, because the library `lifelines` can stop before the solution. If the slope of the likelihood is not 0, a second method finds the solution. If there is no finite solution, for example if one group has no event, a ridge penalty of 0.1 is used, with a warning.

The package stops if a cohort has no follow-up after the horizon. It gives a warning if more than 30% of the labels in a cohort are unknown.

## 2. Features

- Linear models get splines and one 0/1 column for each group except the first. Tree models and networks get the plain values.
- Knots, fill values, groups and scales come from the training patients only, also inside cross-validation.

## 3. Settings

Each model tries a small grid. The lowest weighted log loss in 5 folds of the training data selects the setting. The folds are stratified by cohort and label. The test patients are not used. Then the model learns from all training patients.

## 4. Scores

| Score | Meaning | Better |
|---|---|---|
| C-index | Chance that two patients are in the correct order of risk (Harrell, up to the horizon) | Higher |
| AUC | The same for event against no event at the horizon, with weights | Higher |
| Brier score | Mean squared error of the predicted risk, with weights | Lower |

The C-index and the AUC do not show if the level of the risk is correct. For this, look at the Brier score and at the predicted and observed risk in the report.

## 5. Intervals

2,000 bootstrap samples of the test patients. In one test cohort, all training sets, models and splits use the same samples. Thus the difference has a paired interval. If a design has more than one split, the score is the mean over the splits.

These intervals do not include the chance in the training patients. In the `split` design the training sets overlap, so the intervals can be too narrow.

## 6. The rule

The main value is the mean of all models (not of the best model). "Better" needs an interval above 0 against **all** training sets in the rule. For `cross_cohort` this means better than each single cohort. "Not proved" does not mean "equal": look at the width of the interval.

"Worse" needs an interval below 0 against **one** or more training sets. It is thus easier to get by chance: with three or four comparisons and shuffled outcomes, 10% of the answers were "worse", and none was "better" ([validation](validation.md)).

Write the plan (`bench.plan()`) before the scores. The command line does this for you and does not replace an old plan.

## 7. Sets of models

A set is the equal-weight mean of the predicted risks. The order has no effect, so there are no permutations. 12 models give 4,095 sets. The sets use the same patients, so they are not independent tests. With `best_set=True`, cross-validation on the training data selects one set. Its test score is a fair result. The highest test score of all sets is not.

## 8. TabICL

TabICL accepts no weights. Patients are removed at random in proportion to their weight, four times, and the mean is used. Patients are not repeated, because this made the model too sure in the first study.

## 9. Checks

The tests compare the calculations with other code:

- Kaplan-Meier and C-index: equal to lifelines. AUC: equal to scikit-learn.
- Bootstrap: equal to a table in which patients are really repeated.
- A change of all outcomes in the test cohort does not change its predictions.
- A made-up gain is found, and a model that does not learn gives a difference of exactly 0.
- Eight other datasets, simulated studies and difficult input: [validation](validation.md).

## 10. Comparison with the first study

The package was run again on the three breast cancer datasets (label at 3 years).

| Design | Models | Largest difference in C-index from the first study |
|---|---|---|
| `cross_cohort` | 10 of the 12 models | 0.000000 |
| `cross_cohort` | ExtraTrees | 0.0013 |
| `cross_cohort` | SVM | 0.0026 |
| `split` | L1, Ridge, Cox, XGBoost | 0.000000 |
| `split` | NeuralNet | 0.00002 |

The main answer is the same: combined data is better than both single datasets in 0 of 3 experiments. All six main intervals agree within 0.0012, and none of them changes its side of 0.

ExtraTrees and SVM are different because the package calculates the weights with a new Kaplan-Meier function. The weights differ from the old ones by less than 0.00000000000001. These two models react to such a small change. With the old weights, the package gives the old values.

Not compared: the 5-year label, the other models in the `split` design, and `learning_curve` (new, no older result exists). The learning curve was run on the three datasets with all 12 models on 2026-12-28.

To repeat this: `python examples/breast_cancer.py combined_breast_3_datasets.csv results --best-set`. The calculation takes approximately 10 minutes on 4 processor cores.
