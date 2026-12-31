# Changelog

## Repository, study 8 (2026-12-31)

New exploratory study 8, made after all other results were known: the published model PREDICT version 2, a points score, an update of the external model, tests of the framework, the breaking points of each method, and corrections by model fitting. More exact intervals for study 7: in SCAN-B with 400 or more own patients, equal mixing with older cohorts was worse than own data. The README now gives four limits. The package did not change.

## Repository, first public version (2026-12-28)

New study 7 (study 6 of the paper): analyses after a review of the paper, and calibration and decision curves. The README and the validation page now give two limits of the gain from other cohorts. The folder `kaggle` was removed. The package did not change.

## 0.2.1 (2026-12-28)

Tested on eight more datasets and 28 cases of difficult input (`docs/validation.md`). Corrections:

- **Cox model.** The library `lifelines` can stop before the solution, and then gives only a general warning. The package used this result. It occurs with few events and with strongly related columns. Now the package checks each fit and finds the correct solution. No Cox model of the breast cancer studies had this fault (0 of 561).
- TabICL does not stop the run if a small training sample has no event.
- Training sets that are too small give a message at the start, not after some minutes.
- A feature that has no value in one complete cohort now gives a clear message at the start. Before, the run stopped later, in a model.
- A design without comparisons (`split(combine=False)`) now has a table "Each model minus Cox" in the report.
- A `|` in the name of a cohort does not break the tables of the report.
- Small cohorts do not give repeated scikit-learn warnings about rare groups.

The other models, the scores and the intervals did not change. Stored Cox results of older versions are not used again.

## 0.2.0 (2026-12-28)

New name: Clinical-Survival-Bench, short form CliSuB (`clinical_survival_bench`), before `cohortbench`. The command is `clisub`. New module `clinical_survival_bench.datasets`: downloads METABRIC, GBSG2 and Rotterdam and makes one table. The repository now contains the code and the results of the breast cancer studies. The models, scores and intervals did not change.

## 0.1.1 (2026-12-28)

The learning curve can also show models that learn from the other cohorts only (`include_others=True`). The Cox model uses a small ridge penalty if the normal fit does not converge. The figure of the learning curve shows the gain with intervals. The mean of the cohorts is given only if all test cohorts have the comparison.

## 0.1.0 (2026-12-28)

First version. Three designs, 12 models, three scores, paired bootstrap intervals, model sets, plan and report files, command line.
