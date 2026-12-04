"""Package source, reviewed experiment data, and optional unchanged originals."""

import argparse
import json
from pathlib import Path

from jev_compiler_eval.evaluation.submission import package_submission

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New ZIP destination"
    )
    parser.add_argument(
        "--include-experiment-data",
        action="store_true",
        help=("Require original prepared inputs and completed local ablation evidence"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=(
            "Project copy containing data/ and results/ (default: this project); "
            "requires --include-experiment-data"
        ),
    )
    parser.add_argument(
        "--max-size-mb", type=float, help="Refuse to publish a larger ZIP (MiB)"
    )
    args = parser.parse_args()
    result = package_submission(
        PROJECT_ROOT,
        args.output,
        include_experiment_data=args.include_experiment_data,
        data_dir=args.data_dir,
        max_size_mb=args.max_size_mb,
    )
    print(json.dumps(result, indent=2))
    print("No Git, API client, environment file, or network request was used.")


if __name__ == "__main__":
    main()
