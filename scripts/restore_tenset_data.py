"""Restore original TenSet data from ordinary repository parts, with stdlib only."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jev_compiler_eval.tenset_repo_data import restore_tenset_data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir", type=Path, default=Path("submission-data/tenset")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("local-data"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = restore_tenset_data(
        args.bundle_dir, args.output_dir, verify_only=args.verify_only
    )
    print(json.dumps(result, indent=2))
    print("No dependency installation, Git, API or environment file was needed.")


if __name__ == "__main__":
    main()
