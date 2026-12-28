"""Design of study 4. Study 5 uses the same models and the same stored predictions."""

from settings import *
import clinical_survival_bench as csb
from clinical_survival_bench.datasets import breast_cancer_features
from clinical_survival_bench.models import SurvivalForest

H = 3 * YR
SIZES = (100, 200, 400, 800, 1400)
ALL = [m.name for m in csb.get_models("all")]


def data():
    return csb.SurvivalData(table(), breast_cancer_features(), cohort="dataset")


def bench(models, **options):
    d = data()
    # The forest groups the times in steps of 30 days. This is faster and changes the scores very little.
    ms = [SurvivalForest(time_step=30) if m == "Forest" else m for m in models]
    design = csb.learning_curve(d, H, sizes=SIZES, include_others=True)
    return csb.Benchmark(d, design, H, models=ms, cache=folder("4_learning_curve")[1], jobs=JOBS, **options)
