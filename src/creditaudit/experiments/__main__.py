"""Explicit read-only benchmark invocation."""

import argparse
from pathlib import Path

from creditaudit.experiments.runner import ExperimentConfig, run_experiment


def main():
    parser = argparse.ArgumentParser(description="Frozen-model paired scientific evaluation")
    parser.add_argument("--data", type=Path, default=Path("data/raw/german.data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--max-cases", type=int, default=200)
    parser.add_argument("--trust-model", action="store_true")
    args = parser.parse_args()
    result = run_experiment(
        args.data,
        args.artifacts,
        args.out,
        trusted=args.trust_model,
        settings=ExperimentConfig(repetitions=args.repetitions, max_cases=args.max_cases),
    )
    print(result["measurements"])


if __name__ == "__main__":
    main()
