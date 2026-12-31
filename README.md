# Clinical-Survival-Bench (CliSuB)

CliSuB has two parts:

1. **A Python package** (`clinical_survival_bench`) to benchmark survival models on two or more patient cohorts.
2. **The code and the results** of eight studies on three public breast cancer cohorts (METABRIC, GBSG2, Rotterdam; 5,471 patients) and additional gene cohorts: [studies/breast_cancer](studies/breast_cancer).

The package answers questions of this type:

- Does a model that learns from **combined** cohorts predict better than a model that learns from one cohort?
- Does a model still work in a cohort that it has never seen?
- With how many own patients do other cohorts help?
- Which model is best, and is the difference larger than chance?

The breast cancer studies are the first use. The package works with any table that has a cohort, a time and an event column. It was tested on eight other public datasets (19,434 patients): [docs/validation.md](docs/validation.md).

**Do other cohorts help?** In the breast cancer studies they helped most with few own patients: +0.046 in the C-index with 100 own patients (95% interval 0.038 to 0.054 for the chance in the test patients, 0.030 to 0.061 with the chance in the training). Four limits (study 7, [results](studies/breast_cancer/results/7_after_review), and the exploratory study 8, [results](studies/breast_cancer/results/8_stronger_checks)):

- **In a cohort with modern treatment, other cohorts did not help.** SCAN-B, death within 5 years, 100 own patients: -0.016 in the C-index (95% interval -0.108 to 0.076). A possible reason, found after the result: age had a much larger effect on death in SCAN-B than in the older cohorts.
- **In seven real small cohorts, the gain was +0.058 (0.004 to 0.111).** This is not significant after the correction for four tests (p = 0.10) or for all 13 main tests (p = 0.20).
- **With more own patients, equal mixing can do damage.** In SCAN-B with 400 own patients, combined data was worse than own data: -0.036 (-0.065 to -0.007). An update of the external model did not have this problem.
- **A published model can be sufficient.** PREDICT version 2, without any training, had a C-index of 0.690 in the three older cohorts (own data 0.659, other cohorts 0.697) and 0.786 in SCAN-B (0.743 and 0.724). Test a published model first.

## Install

```bash
pip install "git+https://github.com/PrahaladKrishnakumar/clinical-survival-bench"                                       # 7 models
pip install "clinical-survival-bench[boosting] @ git+https://github.com/PrahaladKrishnakumar/clinical-survival-bench"   # 10 models
```

From a copy of this repository: `pip install ".[boosting]"` in its main folder.

| Option | Adds | Note |
|---|---|---|
| (none) | L1, ElasticNet, Ridge, ExtraTrees, SVM, NeuralNet, Cox | |
| `boosting` | XGBoost, LightGBM, CatBoost | |
| `forest` | Survival forest | scikit-survival has the GPL-3 license |
| `tabicl` | TabICL v2 | Installs PyTorch. Downloads the model weights at the first use. Slow without a GPU |
| `all` | All 12 models | |

Python 3.11 or later is necessary. The package is not on PyPI.

## Quick start

```bash
clisub demo      # a small example with made-up patients
clisub models    # which models can run on this computer
```

The three breast cancer cohorts, downloaded from their public sources (15 MB):

```python
import clinical_survival_bench as csb
from clinical_survival_bench.datasets import CREDIT, load_breast_cancer

if __name__ == "__main__":
    data = load_breast_cancer()
    print(CREDIT)  # the sources need credit
    bench = csb.Benchmark(data, csb.cross_cohort(data), horizon=3 * 365.25, models=["Cox", "Ridge"])
    print(bench.run().answer())
```

Your own table:

```python
from pathlib import Path
import pandas as pd
import clinical_survival_bench as csb

if __name__ == "__main__":
    data = csb.SurvivalData(
        pd.read_csv("patients.csv"),
        features=[
            csb.Feature("age", spline=True),
            csb.Feature("nodes", transform="log2p1"),
            csb.Feature("size", kind="ordinal", levels=["<=20", "20-50", ">50"]),
            csb.Feature("er_pos", kind="binary"),
        ],
        cohort="dataset",
        time="time",
        event="event",
    )
    bench = csb.Benchmark(data, csb.cross_cohort(data), horizon=3 * 365.25, cache="results/cache")

    Path("results").mkdir(exist_ok=True)
    Path("results/plan.md").write_text(bench.plan())  # before you see a score
    results = bench.run()
    print(results.answer())
    results.save("results")  # report.md, figures, tables
```

You can also write the study in a file and use no Python code: `clisub run study.toml`. See [examples/study.toml](examples/study.toml). For Google Colab, see [examples/quickstart_colab.ipynb](examples/quickstart_colab.ipynb).

## Designs

| Design | Training sets that are compared | Test patients |
|---|---|---|
| `cross_cohort(data)` | Each other cohort alone, and all other cohorts combined | A cohort that no model has seen. Each cohort is the test cohort one time |
| `cross_cohort(data, same_size_repeats=20)` | The same, plus random combined sets with the size of the largest single cohort. This separates "more patients" from "more variety" | The same |
| `split(data, horizon)` | 80% of the same cohort ("own"), and 80% of all cohorts ("combined") | The other 20%, ten different splits |
| `split(data, horizon, combine=False)` | Only "own". Use it to compare models | The same |
| `learning_curve(data, horizon, sizes)` | n own patients, and the same n patients plus all other cohorts. With `include_others=True` also the other cohorts alone | The same |
| `Design(name, question, tasks, comparisons)` | Your own | Your own |

The package stops if a patient is in the training and the test part of the same task.

## Results

| Call | Gives |
|---|---|
| `results.answer()` | The main answer for each test cohort: better, worse, or not proved |
| `results.differences()` | All differences between training sets, with 95% intervals |
| `results.compare_models("Cox")` | Each model minus a reference model, with 95% intervals |
| `results.scores()` | C-index, AUC, Brier score, predicted and observed risk |
| `results.sets()` | C-index of the mean of each set of models (12 models give 4,095 sets) |
| `results.settings` | The selected settings |
| `results.predictions()` | The predicted risk of each test patient |
| `results.save(folder)` | The report, the figures and all tables |

`predictions.csv.gz` has one row for each test patient. Do not share it if your data is private.

## Your own model

Any classifier that accepts `sample_weight`:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

mine = csb.ClassifierModel(
    "HistBoost",
    lambda **settings: HistGradientBoostingClassifier(random_state=0, **settings),
    grid=[{"max_iter": 50}, {"max_iter": 150}],
)
bench = csb.Benchmark(data, design, horizon=3, models=["Cox", mine])
```

A model that uses the full follow-up:

```python
class MyModel(csb.Model):
    name = "MyModel"
    grid = [{"strength": 0.1}, {"strength": 1.0}]

    def predict_risk(self, train, linear, plain, strength):
        # train.time, train.event, train.cohort, train.y, train.w, train.linear, train.plain
        ...  # give the risk of an event by train.horizon, one number for each row of `plain`
```

## Method and limits

[docs/method.md](docs/method.md) gives the calculations, the checks and the limits. The most important limits:

- The 95% intervals include the chance in the test patients, but not in the training patients.
- There is one main test (the rule). All other intervals have no correction for the number of tests.
- The package makes no columns equal. You must define the same features in all cohorts before you start.
- Only one type of event. Competing risks are not supported.
- For research only. Not for the care of patients.

## Related packages

Look at these first if they fit your question better: [SurvHive](https://arxiv.org/html/2502.02223v1) (one interface for many survival models), [SurvivalEVAL](https://pypi.org/project/survivaleval/) (many scores), [SurvBoard](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12486238/) (multi-omics cancer benchmark), [SurvBenchmark](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9338425/) (comparison of methods on clinical and omics data). CliSuB has a different focus: it compares **training sets**, with paired intervals and a rule that is fixed before the scores.

## Development

```bash
pip install -e ".[all,dev]"
pytest
ruff check . && ruff format --check .
```

## Paper and citation

Krishnakumar P. When do data from other cohorts improve breast cancer prediction? A benchmark of local, external and combined training data. Zenodo, 2026. [doi:10.5281/zenodo.25740668](https://doi.org/10.5281/zenodo.25740668)

This paper is a preprint. It is not peer reviewed. Version 1 does not contain study 8. Its code and results are in [studies/breast_cancer](studies/breast_cancer). If you use the package or the results, please cite the paper.

## License and data

The code and the text have the [MIT license](LICENSE). This repository contains no patient-level data. The data sources have their own terms: see [DATA.md](studies/breast_cancer/DATA.md).
