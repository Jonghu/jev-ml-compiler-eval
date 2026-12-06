"""Build a portable source/results submission without consulting Git.

Optional local experiment files are preserved as original evidence. Their
absolute-path execution identities are never rewritten to imply portable resume.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ARCHIVE_ROOT = "jev-ml-compiler-eval"
FORMAT = "jev-tenset-submission-v1"
ROOT_FILES = {
    "README.md",
    "SUBMISSION.md",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".env.example",
    ".gitignore",
    ".gitattributes",
    ".pre-commit-config.yaml",
    "AGENTS.md",
    "requirements-tenset-tvm.txt",
}
REQUIRED_SOURCE_FILES = {
    "README.md",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".env.example",
}
SOURCE_TREES = {
    ".github": {".yaml", ".yml"},
    "src": {".py"},
    "scripts": {".py"},
    "experiments": {".yaml", ".yml"},
    "tests": {".py", ".json", ".jsonl", ".yaml", ".pkl", ".md"},
    "examples": {".json", ".md"},
    "docs": {".md", ".json", ".csv", ".png", ".svg", ".pdf", ".pptx"},
    "report": {".tex", ".bib", ".md", ".pdf", ".png", ".svg"},
    "submission-data": {".md", ".json", ".bin"},
}
EXCLUDED_PARTS = {
    "local",
    "local-data",
    "private",
    "secrets",
    "credentials",
    "tmp",
    "temp",
    "scratch",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
}
SECRET_KEYS = {
    "apikey",
    "typesafeapikey",
    "authorization",
    "proxyauthorization",
    "accesstoken",
    "refreshtoken",
    "apitoken",
    "password",
    "clientsecret",
    "secretkey",
    "privatekey",
}
OPTIONAL_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".csv", ".md", ".png", ".svg"}
SMALL_DATA = Path("data/tenset/prepared-w120-c50-s42-metadata.json")
PAPER_DATA = Path("data/tenset/paper-resnet50-platinum")
ABLATION_DATA = Path("results/tenset/context-ablation")
HISTORICAL_RESULTS = Path("results/tenset/paper-resnet50/full")


def _ignored(parts: tuple[str, ...]) -> bool:
    return any(
        part.startswith(".")
        or part.casefold() in EXCLUDED_PARTS
        or Path(part).stem.casefold() in EXCLUDED_PARTS
        or part.casefold().startswith(
            ("private-", "private_", "secret-", "secret_", "scratch-", "scratch_")
        )
        or part.endswith(("~", ".bak", ".tmp", ".swp"))
        for part in parts
    )


def _walk(root: Path) -> Iterator[Path]:
    """Traverse allowed trees without following links, including directory links."""
    if root.is_symlink():
        raise ValueError(f"submission source must not be a symlink: {root}")
    for directory, names, files in os.walk(root, followlinks=False):
        current = Path(directory)
        retained = []
        for name in sorted(names):
            if _ignored((name,)):
                continue
            path = current / name
            if path.is_symlink():
                raise ValueError(f"submission source must not be a symlink: {path}")
            retained.append(name)
        names[:] = retained
        for name in sorted(files):
            if not _ignored((name,)):
                yield current / name


def _source_files(root: Path) -> dict[str, Path]:
    missing = [
        name for name in sorted(REQUIRED_SOURCE_FILES) if not (root / name).is_file()
    ]
    if missing:
        raise FileNotFoundError("submission project is missing: " + ", ".join(missing))
    selected = {
        name: root / name for name in sorted(ROOT_FILES) if (root / name).exists()
    }
    for directory, suffixes in SOURCE_TREES.items():
        tree = root / directory
        if not tree.exists():
            continue
        for path in _walk(tree):
            if path.suffix.casefold() in suffixes:
                selected[path.relative_to(root).as_posix()] = path
    for directory in ("data", "results"):
        path = root / directory / "README.md"
        if path.exists():
            selected[path.relative_to(root).as_posix()] = path
    return selected


def _safe_file(path: Path, root: Path) -> None:
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"submission source escapes its allowed tree: {path}")
    for parent in path.relative_to(root).parents:
        if (root / parent).is_symlink():
            raise ValueError(f"submission source must not traverse a symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"submission file is missing: {path}")


def _json_file(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid experiment JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected an experiment JSON object: {path}")
    return value


def _required(path: Path, root: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"complete experiment data is missing: {path}; run this command on "
            "the original experiment computer, or omit --include-experiment-data "
            "to package code and reviewed summaries only"
        )
    _safe_file(path, root)


def _prediction_inventory(
    run: Path, expected: set[str], ablation: Path, root: Path
) -> None:
    metadata = _json_file(run / "run.json")
    if metadata.get("workloads") != len(expected):
        raise ValueError(f"completed run workload count is incomplete: {run}")
    seen = set()
    with (run / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid original predictions: {run}") from error
            identifier = row.get("workload_id") if isinstance(row, dict) else None
            if identifier not in expected or identifier in seen:
                raise ValueError(f"original prediction inventory differs: {run}")
            seen.add(identifier)
            for report in row.get("request_reports", []):
                cached = report.get("cache_path")
                if cached is None:
                    continue
                parts = Path(cached).parts
                if "jev-cache" not in parts or ".." in parts:
                    raise ValueError(f"original request cache path is invalid: {run}")
                _required(ablation.joinpath(*parts[parts.index("jev-cache") :]), root)
    if seen != expected:
        raise ValueError(f"original prediction inventory is incomplete: {run}")


def _validate_experiment_inventory(root: Path) -> None:
    """Check complete file inventory; this is not a new scientific raw-data audit."""
    _required(root / SMALL_DATA, root)
    paper = root / PAPER_DATA
    for name in ("index.json", "preparation.json"):
        _required(paper / name, root)
    index = _json_file(paper / "index.json")
    shards = index.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("prepared ResNet index must list its task shards")
    for shard in shards:
        relative = shard.get("path") if isinstance(shard, dict) else None
        if not isinstance(relative, str):
            raise ValueError("prepared ResNet shard is missing its relative path")
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or "\\" in relative:
            raise ValueError(
                "prepared ResNet shard path must stay inside its collection"
            )
        _required(paper / relative, root)
    ablation = root / ABLATION_DATA
    for name in ("study.json", "config.json"):
        _required(ablation / name, root)
    study = _json_file(ablation / "study.json")
    if study.get("repeats") != 3 or set(study.get("phases", {})) != {"small", "full"}:
        raise ValueError(
            "complete experiment data requires both phases and three repeats"
        )
    for phase, settings in study["phases"].items():
        cases, variants = settings.get("cases"), settings.get("variants")
        if not cases or not variants:
            raise ValueError(
                "frozen study must list its workload and variant inventories"
            )
        expected_variants = (
            ["a0", "a1", "a2", "a3", "a4-asc", "a4-desc", "a5"]
            if phase == "small"
            else ["a5"]
        )
        if variants != expected_variants:
            raise ValueError("complete experiment data requires every planned variant")
        expected_ids = {case["workload_id"] for case in cases}
        if len(expected_ids) != len(cases):
            raise ValueError("original study repeats workload identifiers")
        for variant in variants:
            if variant not in {"a0", "a1", "a2", "a3", "a4-asc", "a4-desc", "a5"}:
                raise ValueError("unsupported ablation variant in original study")
            for repeat in range(1, 4):
                run = ablation / "runs" / phase / variant / f"rep{repeat}"
                for name in ("run.json", "predictions.jsonl"):
                    _required(run / name, root)
                _prediction_inventory(run, expected_ids, ablation, root)
                for case in cases:
                    identifier = case.get("workload_id")
                    if (
                        not isinstance(identifier, str)
                        or Path(identifier).name != identifier
                    ):
                        raise ValueError("invalid workload ID in original study")
                    receipt_name = hashlib.sha256(
                        json.dumps(identifier, separators=(",", ":")).encode()
                    ).hexdigest()
                    receipt = (
                        ablation
                        / "receipts"
                        / phase
                        / variant
                        / f"rep{repeat}"
                        / f"{receipt_name}.json"
                    )
                    _required(receipt, root)
        for repeat in range(1, 4):
            cache = ablation / "jev-cache" / phase / f"rep{repeat}"
            if not cache.is_dir() or not any(cache.rglob("*.json")):
                raise FileNotFoundError(
                    f"original request/response cache is missing: {cache}"
                )


def _experiment_files(root: Path) -> dict[str, Path]:
    _validate_experiment_inventory(root)
    selected = {SMALL_DATA.as_posix(): root / SMALL_DATA}
    for relative in (PAPER_DATA, ABLATION_DATA, HISTORICAL_RESULTS):
        tree = root / relative
        if not tree.exists():
            continue
        for path in _walk(tree):
            if path.suffix.casefold() in OPTIONAL_SUFFIXES:
                selected[path.relative_to(root).as_posix()] = path
    return selected


def _check_secret_keys(value: object, path: Path) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if (
                isinstance(key, str)
                and re.sub(r"[^a-z0-9]", "", key.casefold()) in SECRET_KEYS
            ):
                raise ValueError(f"refusing credential-bearing experiment data: {path}")
            _check_secret_keys(child, path)
    elif isinstance(value, list):
        for child in value:
            _check_secret_keys(child, path)


def _scan_credentials(path: Path) -> None:
    if path.suffix.casefold() == ".json":
        _check_secret_keys(_json_file(path), path)
    elif path.suffix.casefold() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"invalid experiment JSONL: {path}:{number}"
                        ) from error
                    _check_secret_keys(value, path)
    elif path.suffix.casefold() in {".yaml", ".yml"}:
        import yaml

        _check_secret_keys(yaml.safe_load(path.read_text(encoding="utf-8")), path)


def _check_environment_example(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = re.sub(r"[^a-z0-9]", "", key.casefold())
        if key in SECRET_KEYS and value.strip().strip("\"'"):
            raise ValueError(".env.example must have empty credential values")


def _write_file(archive: ZipFile, name: str, path: Path) -> dict:
    digest, count = hashlib.sha256(), 0
    info = ZipInfo(f"{ARCHIVE_ROOT}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as output:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            output.write(block)
            digest.update(block)
            count += len(block)
    return {"path": name, "bytes": count, "sha256": digest.hexdigest()}


def _write_text(archive: ZipFile, name: str, text: str) -> dict:
    encoded = text.encode("utf-8")
    info = ZipInfo(f"{ARCHIVE_ROOT}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, encoded)
    return {
        "path": name,
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


ORIGINALS_NOTE = """# Original local experiment evidence

These are unchanged originals, including private runtime labels, prepared
schedule inputs, predictions, completion receipts, and model request/response
caches. Their original project-relative paths are preserved below local-data/.
SUBMISSION-MANIFEST.json records each original file's byte count and SHA-256.
This inventory check does not independently validate labels or model requests.

Original JSON may contain the experiment computer's absolute file paths. Those
paths and frozen hashes are deliberately preserved. These files do not promise
portable paid resume. Do not edit original identities or make replacement
directories at the old absolute paths. Inspect this evidence in place; for new
execution on another computer, follow SUBMISSION.md to prepare a fresh dataset,
freeze a new study, and use new output/cache directories.

An offline raw-result summary can use the relocated original ablation folder:

    uv run python scripts/summarize_tenset_ablation.py \\
      --root local-data/results/tenset/context-ablation \\
      --output-dir results/submission-original-ablation-review

The source CPU archive is not included. Its download and preparation instructions
are in SUBMISSION.md. Keep the original evidence separate from new experiments.
"""


def package_submission(
    project_root: str | Path,
    destination: str | Path,
    *,
    include_experiment_data: bool = False,
    data_dir: str | Path | None = None,
    max_size_mb: float | None = None,
) -> dict:
    """Atomically publish a no-overwrite source/results ZIP and its file manifest."""
    project_root = Path(project_root).resolve()
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"submission destination already exists: {destination}")
    if data_dir is not None and not include_experiment_data:
        raise ValueError("--data-dir requires --include-experiment-data")
    if max_size_mb is not None and (
        type(max_size_mb) not in {int, float}
        or not math.isfinite(max_size_mb)
        or max_size_mb <= 0
    ):
        raise ValueError("max_size_mb must be a finite positive number")
    sources = _source_files(project_root)
    repository_data = any(
        name.startswith("submission-data/") and name.endswith(".bin")
        for name in sources
    )
    originals_root = Path(data_dir).resolve() if data_dir is not None else project_root
    originals = _experiment_files(originals_root) if include_experiment_data else {}
    for path in sources.values():
        _safe_file(path, project_root)
    _check_environment_example(project_root / ".env.example")
    for path in originals.values():
        _safe_file(path, originals_root)
        _scan_credentials(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".submission-", suffix=".zip", dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        files = []
        with ZipFile(
            temporary_path, "w", compression=ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for name, path in sorted(sources.items()):
                row = _write_file(archive, name, path)
                row["kind"] = "source_or_reviewed_result"
                files.append(row)
            for name, path in sorted(originals.items()):
                row = _write_file(archive, f"local-data/{name}", path)
                row.update(kind="unchanged_local_original", original_relative_path=name)
                files.append(row)
            if originals:
                row = _write_text(archive, "local-data/README.md", ORIGINALS_NOTE)
                row["kind"] = "generated_originals_instructions"
                files.append(row)
            reviewed = any(name.startswith("docs/results/tenset/") for name in sources)
            manifest = {
                "format": FORMAT,
                "project_version": "0.1.0",
                "git_required": False,
                "code_included": any(name.startswith("src/") for name in sources),
                "reviewed_tenset_experimental_data_included": reviewed,
                "original_experiment_data_included": bool(originals),
                "repository_data_bundle_files_included": repository_data,
                "original_inventory_presence_checked": bool(originals),
                "raw_scientific_audit_performed_by_packager": False,
                "portable_frozen_resume_claimed": False,
                "source_cpu_archive_included": False,
                "files": files,
                "manifest_note": (
                    "Hashes cover all listed payload files; the manifest itself "
                    "is excluded to avoid a self-hash. The original experiment "
                    "data flag refers to direct local-data files; repository "
                    "bundle files are reported separately and require restore."
                ),
                "limits": [
                    "Fresh paid Jev responses may differ from historical results.",
                    (
                        "Repository data bundle files are copied unchanged; "
                        "run scripts/restore_tenset_data.py to verify and unpack them."
                        if repository_data
                        else "Default data are reviewed derived exports, "
                        "not original runtime labels or API requests."
                    ),
                    "Optional originals retain their absolute-path provenance "
                    "and are not a portable frozen resume state.",
                ],
            }
            _write_text(
                archive,
                "SUBMISSION-MANIFEST.json",
                json.dumps(manifest, indent=2) + "\n",
            )
        size = temporary_path.stat().st_size
        if max_size_mb is not None and size > max_size_mb * 1024 * 1024:
            raise ValueError(
                f"submission ZIP exceeds --max-size-mb {max_size_mb:g}; "
                "no archive was published"
            )
        # Atomic publication refuses a destination created during packaging.
        os.link(temporary_path, destination)
        return {
            "archive": str(destination),
            "bytes": size,
            "files": len(files),
            "reviewed_tenset_experimental_data_included": reviewed,
            "original_experiment_data_included": bool(originals),
            "repository_data_bundle_files_included": repository_data,
            "manifest": f"{ARCHIVE_ROOT}/SUBMISSION-MANIFEST.json",
        }
    finally:
        temporary_path.unlink(missing_ok=True)
