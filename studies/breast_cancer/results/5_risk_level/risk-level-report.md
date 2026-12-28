# Correct the risk level of an outside model with a few own patients

2026-12-28. Three public breast cancer cohorts, 12 models, relapse or death within 3 years. The plan was written before the scores. No Kaggle competition data is used.

## 1. Answer

**A few own patients are not sufficient. A correction with 100 or fewer patients does not make the predictions better. With 25 patients, it makes them worse.**

- Main test (100 own patients, mean of 12 models and three cohorts): the Brier score changes by +0.0007 (95% interval -0.0006 to +0.0020). A lower Brier score is better. **Not proved.**
- From approximately 200 to 400 own patients, the correction makes the error of the risk level smaller.
- The gain in the Brier score is small at every size.

## 2. Why a small group is not sufficient

The outside models are wrong by only 2 to 4 percentage points. But the risk that you observe in 100 patients is itself uncertain: its standard error is 4 to 5 percentage points. Thus, a correction with 100 patients adds approximately as much error as it removes.

![Error of the risk level and change of the Brier score](risk_level.png)

Top: mean error of the predicted mean risk. Bottom: change of the Brier score, with 95% intervals. All values are the mean of 12 models and 500 random groups of own patients. "Careful shift" is a correction that is pulled to 0 if there are few patients.

## 3. Error of the risk level

Mean difference between predicted and observed risk, in percentage points.

| Cohort | Predicted / observed risk | No correction | 25 patients | 50 | 100 | 200 | 400 | 1,400 |
|---|---|---|---|---|---|---|---|---|
| METABRIC | 23.7% / 20.3% | 3.4 | 6.2 | 4.6 | 3.3 | 2.3 | 1.6 | 1.6 |
| GBSG2 | 31.7% / 35.7% | 4.0 | 8.2 | 5.4 | 4.2 | 3.2 | 3.1 | - |
| Rotterdam | 29.1% / 31.0% | 1.9 | 6.7 | 4.9 | 3.5 | 2.5 | 1.8 | 1.2 |

With 100 own patients, the correction made the risk level worse in 53% of the repeats. With 400, it made it worse in 30%.

These errors also contain the uncertainty of the observed risk in the test patients. Thus they cannot become 0, and this has the largest effect in GBSG2, the smallest cohort.

## 4. The three corrections

Change of the Brier score x 1,000, mean of three cohorts (below 0 = better).

| Own patients | Shift | Careful shift | Shift and slope |
|---|---|---|---|
| 25 | +6.8 (+5.5 to +8.1) | +1.2 (+0.5 to +1.9) | +14.9 (+13.4 to +16.5) |
| 50 | +2.7 (+1.4 to +4.0) | +0.7 (-0.2 to +1.6) | +7.1 (+5.6 to +8.5) |
| 100 | +0.7 (-0.6 to +2.0) | +0.1 (-1.0 to +1.1) | +2.7 (+1.3 to +4.1) |
| 200 | -0.4 (-1.7 to +0.9) | -0.6 (-1.8 to +0.6) | +0.4 (-1.0 to +1.8) |
| 400 | -0.9 (-2.2 to +0.4) | -0.9 (-2.1 to +0.3) | -0.6 (-2.0 to +0.7) |

- The careful shift is the safest method. It never does much damage, and it is equal to the normal shift when there are many patients.
- The slope correction is the worst method for small groups. It is also not necessary: the mean slope of the models is 0.94 to 1.12, and 1 is perfect.
- Only one cohort and size has a proved gain: METABRIC with 1,400 patients (-1.4, interval -2.9 to -0.01, at the limit).

## 5. Comparison with the other ways to use own patients

The own patients and the test patients are the same as in the learning curve. The table gives the Brier score of the corrected outside model (shift) minus the other model, x 1,000, mean of 12 models, with 100 own patients.

| Cohort | Minus model from own patients only | Minus combined model |
|---|---|---|
| METABRIC | -11.9 (-15.5 to -8.2) | +0.5 (-0.8 to +1.8) |
| GBSG2 | -15.9 (-23.3 to -8.4) | +0.8 (-2.9 to +4.5) |
| Rotterdam | -13.9 (-16.5 to -11.3) | +0.8 (0.0 to +1.5) |

An outside model is much better than a model from 100 own patients. The combined model is as good as the corrected outside model, and it needs no separate correction. The shift does not change the C-index, because the order of the patients stays the same.

## 6. What to do in practice

1. Fewer than 100 own patients: use the combined or outside model without a correction.
2. 100 to 200: a careful shift is possible, but do not expect a clear gain.
3. More than 200 to 400: correct the risk level with a shift. Do not correct the slope.
4. If the outside model is wrong by much more than 4 points, a correction can help with fewer patients. This was not tested here, because no cohort had such an error.

These limits are a description of these three cohorts, not exact rules.

## 7. Limits

- The small groups are random parts of large cohorts, not real hospitals.
- The intervals are for the mean effect of 500 random groups. One hospital can have a better or worse result.
- I knew the size of the errors before I wrote the plan (from the learning curve). I did not know the result of the corrections.
- Only the main test was selected before. The other results have no correction for the number of tests.
- The prior of the careful shift (SD 0.5) was selected before the scores and was not tuned.
- In some repeats with 25 or 50 patients, the slope calculation did not fully converge, because the data was too small. This affects only "shift and slope" at these sizes.

## 8. Checks

- The correction code gives the same optimum as a standard optimizer (scipy) in random tests of all three methods.
- No model was trained again. The stored predictions give the same 546 scores as the learning curve.

The tables are in this folder. The code is `study5_risk_level.py`: see the [guide of the studies](../../README.md) and [DATA.md](../../DATA.md).
