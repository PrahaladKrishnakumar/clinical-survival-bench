"""clinical_survival_bench: does training on combined cohorts improve survival predictions?"""

from .benchmark import Benchmark, Results
from .data import SurvivalData
from .designs import Comparison, Design, Task, cross_cohort, learning_curve, split
from .features import Feature
from .models import ClassifierModel, Model, TrainingSet, available_models, get_models
from .simulate import simulate_cohorts

__version__ = "0.2.1"

__all__ = [
    "Benchmark",
    "ClassifierModel",
    "Comparison",
    "Design",
    "Feature",
    "Model",
    "Results",
    "SurvivalData",
    "Task",
    "TrainingSet",
    "available_models",
    "cross_cohort",
    "get_models",
    "learning_curve",
    "simulate_cohorts",
    "split",
]
