"""Download the official TenSet CPU v3.3 archive or extract a local copy."""

import argparse
import re
from pathlib import Path
from zipfile import is_zipfile

from jev_compiler_eval.datasets.tenset_download import (
    download_cpu_archive,
    extract_cpu_archive,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Existing official CPU ZIP")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download or locate the CPU ZIP without extracting either platform",
    )
    parser.add_argument(
        "--download-to", type=Path, default=Path("data/tenset/dataset_cpu_v3.3.zip")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/tenset/raw"),
        help="Empty destination for selected records and the workload registry",
    )
    parser.add_argument("--platform", default="e5-2673")
    parser.add_argument(
        "--include-network-tasks",
        action="store_true",
        help="Also extract network task inventories for the tutorial preset",
    )
    parser.add_argument("--sha256", help="Expected SHA-256 from a trusted source")
    args = parser.parse_args()
    archive = args.archive
    if archive is None:
        archive = download_cpu_archive(args.download_to)
    if args.download_only:
        if not archive.is_file():
            parser.error(f"CPU archive does not exist: {archive}")
        if not is_zipfile(archive):
            parser.error("download is not a ZIP archive; check the official download")
        if args.sha256 is not None:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
                parser.error("--sha256 must contain 64 hexadecimal characters")
            if sha256_file(archive) != args.sha256.lower():
                parser.error("CPU archive SHA-256 does not match --sha256")
        print(f"CPU archive: {archive.resolve()}")
        print("Download-only mode; no records were extracted or sent to Jev.")
        return
    manifest = extract_cpu_archive(
        archive,
        args.output_dir,
        platform=args.platform,
        expected_sha256=args.sha256,
        include_network_tasks=args.include_network_tasks,
    )
    print(f"Extracted {len(manifest['files'])} files to {args.output_dir}")
    print(f"Archive SHA-256: {manifest['archive_sha256']}")
    print(f"Provenance: {args.output_dir / 'download-manifest.json'}")


if __name__ == "__main__":
    main()
