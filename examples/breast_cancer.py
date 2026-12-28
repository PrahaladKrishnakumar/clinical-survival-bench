"""Repeat the METABRIC / GBSG2 / Rotterdam benchmark with the package.

Usage: python breast_cancer.py results --years 3

The data is downloaded from its public sources. See `clinical_survival_bench.datasets.CREDIT`.
"""

import argparse
from pathlib import Path

import clinical_survival_bench as csb
from clinical_survival_bench.datasets import load_breast_cancer
from clinical_survival_bench.models import SurvivalForest

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--years", type=float, default=3)
parser.add_argument("--models", nargs="*", help="default: all 12")
parser.add_argument("--best-set", action="store_true")


def main():
    args = parser.parse_args()
    data = load_breast_cancer()
    models = [SurvivalForest(time_step=30) if m.name == "Forest" else m for m in csb.get_models("all")]
    if args.models:
        models = [m for m in models if m.name in args.models]
    bench = csb.Benchmark(
        data,
        csb.cross_cohort(data),
        horizon=args.years * 365.25,  # the times are in days
        models=models,
        best_set=args.best_set,
        cache=args.output / "cache",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "plan.md").write_text(bench.plan(), encoding="utf-8")
    print(bench.run().save(args.output))


if __name__ == "__main__":
    main()
