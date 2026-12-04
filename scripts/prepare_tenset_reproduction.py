"""Prepare local execution configs from a CPU ZIP or bundled verified TenSet data."""

import argparse
import json
from pathlib import Path

from jev_compiler_eval.datasets.tenset_reproduction import prepare_tenset_reproduction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--archive", type=Path, help="Official dataset_cpu_v3.3.zip")
    sources.add_argument(
        "--prepared-data-root",
        type=Path,
        help=(
            "Bundled root containing data/tenset/prepared-w120-c50-s42-metadata.json "
            "and data/tenset/paper-resnet50-platinum/"
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/tenset/reproduction")
    )
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("experiments/tenset/local/reproduction-study.yaml"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/tenset/reproduction-context-ablation"),
    )
    parser.add_argument("--paper-results-dir", type=Path)
    parser.add_argument(
        "--protocol",
        type=Path,
        help="Compact reference descriptor; defaults to the published protocol",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = prepare_tenset_reproduction(
        args.archive,
        args.output_dir,
        args.config_output,
        args.results_dir,
        prepared_data_root=args.prepared_data_root,
        protocol_path=args.protocol,
        paper_results_dir=args.paper_results_dir,
        resume=args.resume,
        progress=lambda message: print(message, flush=True),
    )
    print(json.dumps(report, indent=2))
    print("Offline preparation only; no Git, native TVM, model training or API calls.")


if __name__ == "__main__":
    main()
