"""Recompute frozen real TenSet result aggregates without inference or an API key."""

import argparse
import json
from pathlib import Path

from jev_compiler_eval.evaluation.tenset_replay import replay_tenset_results

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publication-dir",
        type=Path,
        default=PROJECT_ROOT / "docs/results/tenset/context-ablation",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/tenset/replay")
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = replay_tenset_results(
        args.publication_dir,
        args.output_dir,
        create_plots=not args.no_plots,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))
    print(f"Aggregate replay saved to {args.output_dir}")
    print(
        "No new Jev predictions, API calls, environment-file loading "
        "or raw timing reconstruction."
    )


if __name__ == "__main__":
    main()
