"""Command line: clisub demo | models | run study.toml"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import pandas as pd

from . import designs
from .benchmark import Benchmark
from .data import SurvivalData
from .features import Feature
from .models import available_models
from .simulate import simulate_cohorts


def _take(table: dict, allowed: set[str], where: str) -> dict:
    unknown = set(table) - allowed
    if unknown:
        raise SystemExit(f"Unknown names in {where}: {sorted(unknown)}. Allowed: {sorted(allowed)}")
    return dict(table)


def _design(options: dict, data: SurvivalData, horizon: float):
    options = dict(options)
    kind = options.pop("kind", "cross_cohort")
    if kind == "cross_cohort":
        return designs.cross_cohort(data, **_take(options, {"same_size_repeats", "seed"}, "[design]"))
    if kind == "split":
        allowed = {"folds", "seeds", "combine"}
        return designs.split(data, horizon, **_take(options, allowed, "[design]"))
    if kind == "learning_curve":
        allowed = {"sizes", "folds", "seeds", "include_others"}
        return designs.learning_curve(data, horizon, **_take(options, allowed, "[design]"))
    raise SystemExit(f"Unknown design kind: {kind!r}")


def run_config(path: Path, plan_only: bool = False) -> list[Path]:
    """Run the study in a TOML file. Relative paths start at the folder of this file."""
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    _take(config, {"data", "features", "design", "benchmark", "output"}, str(path))
    source = _take(config["data"], {"path", "cohort", "time", "event", "missing"}, "[data]")
    frame = pd.read_csv(path.parent / source.pop("path"))
    data = SurvivalData(frame, [Feature(**f) for f in config["features"]], **source)

    allowed = {"horizons", "models", "folds", "bootstrap", "all_sets", "max_set_size", "best_set"}
    options = _take(config["benchmark"], allowed | {"jobs", "seed"}, "[benchmark]")
    horizons = options.pop("horizons")
    output = path.parent / config.get("output", "results")
    benches = []
    for h in horizons:  # check everything before the first long calculation
        design = _design(config.get("design", {}), data, h)
        bench = Benchmark(data, design, h, cache=output / "cache", **options)
        folder = output / f"horizon-{h:g}"
        folder.mkdir(parents=True, exist_ok=True)
        plan = folder / "plan.md"
        if plan.exists():
            print(f"{plan} is kept. Delete it if you changed the study before the first run.")
        else:
            plan.write_text(bench.plan(), encoding="utf-8")
            print(f"Plan: {plan}")
        benches.append((bench, folder))
    return [folder / "plan.md" if plan_only else bench.run().save(folder) for bench, folder in benches]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="clisub", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the study in a TOML file")
    run.add_argument("config", type=Path)
    run.add_argument("--plan-only", action="store_true", help="write the plan, then stop")
    demo = commands.add_parser("demo", help="run a small example with made-up patients")
    demo.add_argument("--output", type=Path, default=Path("clisub-demo"))
    commands.add_parser("models", help="show the built-in models")
    args = parser.parse_args(argv)

    if args.command == "models":
        for name, installed in available_models().items():
            print(f"{name:12} {'installed' if installed else 'library not installed'}")
    elif args.command == "demo":
        data = simulate_cohorts()
        design = designs.cross_cohort(data)
        bench = Benchmark(data, design, horizon=3, models=["Ridge", "Cox", "ExtraTrees"])
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "plan.md").write_text(bench.plan(), encoding="utf-8")
        print(f"Report: {bench.run().save(args.output)}")
    else:
        for path in run_config(args.config, args.plan_only):
            print(f"Finished: {path}")
