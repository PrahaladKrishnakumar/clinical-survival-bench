# Gene study without GSE19615, and how stable the gene result is (2026-12-28)

| Run (clinical + genes minus clinical, 3 years, C-index) | Difference | 95% interval | 99% interval | Rule passed? |
|---|---|---|---|---|
| First run, eight cohorts (repeated: all 80 rows are the same) | +0.031 | 0.017 to 0.046 | 0.012 to 0.051 | yes |
| Planned run without GSE19615 | +0.013 | -0.005 to 0.032 | -0.011 to 0.038 | **no** |
| Eight cohorts, mean of 21 random divisions (exploratory) | +0.029 | 0.015 to 0.044 | 0.010 to 0.049 | yes |
| Without GSE19615, mean of 21 random divisions (exploratory) | +0.030 | 0.015 to 0.045 | 0.011 to 0.050 | yes |

**Reason.** The gene model selects its ridge penalty with five random inner folds. In the planned run without GSE19615, this step selected a small penalty (10) when METABRIC was the test cohort, and the difference in METABRIC went from +0.023 to -0.005. With 20 other random divisions, the step selected 30 or 100, and the weighted mean was +0.022 to +0.033. In total, 41 of 42 runs pass the 99% rule. The one that does not is the planned run. The data of GSE19615 is not the reason: at each fixed penalty from 10 to 10,000, the gain without this cohort is equal or slightly larger.

**Limit.** The checks with other random divisions were made after the planned result was seen.

Files: `checks.csv` has the penalties, the runs with other cohorts removed and the fixed penalties. `seed_intervals.csv` has the 42 runs. The other tables have the same form as in the folder above. Code: `python study6_more_factors.py genes GSE19615` and `python study6_more_factors.py stability`.
