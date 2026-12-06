"""Export unchanged original TenSet evidence into bounded ordinary Git files."""

import argparse
import json
from pathlib import Path

from jev_compiler_eval.tenset_repo_data import MAX_PART_BYTES, export_tenset_repo_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("submission-data/tenset")
    )
    parser.add_argument("--part-size-mib", type=float, default=40.0)
    args = parser.parse_args()
    count = args.part_size_mib * 1024 * 1024
    if not 0 < count <= MAX_PART_BYTES or not count.is_integer():
        parser.error(
            "--part-size-mib must specify positive whole bytes and be at most 40"
        )
    result = export_tenset_repo_data(
        args.data_dir, args.output_dir, part_size_bytes=int(count)
    )
    print(json.dumps(result, indent=2))
    print("Original data unchanged; no Git commands, LFS, API or environment loading.")


if __name__ == "__main__":
    main()
