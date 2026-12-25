"""Evaluate every detector that has a score file for a run.

python scripts/evaluate_run.py <run_id>               validation set, use this while building
python scripts/evaluate_run.py <run_id> --split test  final numbers only, once
"""

import argparse
import sys
from pathlib import Path

import yaml

from vendraudit.evaluation.experiments import run_evaluation

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Evaluate a run's score files.")
    parser.add_argument("run_id")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    try:
        metrics = run_evaluation(args.run_id, config, ROOT, args.split)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print(metrics.drop(columns=["run_id", "split"]).round(4).to_string(index=False, na_rep=""))
    print(f"\nSaved to {config['paths']['results']}/ as metrics, pr_curves and run files for {args.run_id}_{args.split}.")


if __name__ == "__main__":
    main()
