"""Prepare verified execution configs from bundled TenSet data or the CPU ZIP.

The published experiment's scientific input fingerprints are the comparison
contract. Fresh local provenance and file checksums intentionally differ from
historical files containing another machine's paths. Original archived study
identities/configurations are never rewritten. No Git, TVM, training or API
client is required; the restricted registry reader supplies program semantics.
"""

from __future__ import annotations

import copy
import os
import tempfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import yaml

from jev_compiler_eval.datasets.tenset import _digest, prepare_records
from jev_compiler_eval.datasets.tenset_collection import (
    _program_metadata,
    _publish,
    _read_json,
    _source_descriptor,
)
from jev_compiler_eval.datasets.tenset_download import (
    extract_cpu_archive,
    sha256_file,
)
from jev_compiler_eval.datasets.tenset_paper import (
    load_paper_index,
    prepare_paper_collection,
)
from jev_compiler_eval.datasets.tenset_registry import load_tenset_registry
from jev_compiler_eval.evaluation.tenset_ablation_features import FEATURE_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROTOCOL = PROJECT_ROOT / "docs/results/tenset/context-ablation/protocol.json"
DEFAULT_TEMPLATE = PROJECT_ROOT / "experiments/tenset/ablation/study.yaml"
VARIANTS = ["a0", "a1", "a2", "a3", "a4-asc", "a4-desc", "a5"]


def _publish_text(path: Path, text: str) -> None:
    encoded = text.encode()
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise FileExistsError(f"existing generated configuration differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".reproduction-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _protocol(path: Path) -> dict:
    value = _read_json(path)
    if (
        value.get("format") != "tenset-context-ablation-compact-protocol-v1"
        or value.get("protocol") != "tenset_context_ablation_v1"
        or value.get("seed") != 42
        or value.get("repeats") != 3
        or value.get("feature_version") != FEATURE_VERSION
        or set(value.get("phases", {})) != {"small", "full"}
    ):
        raise ValueError(
            "unsupported reproduction protocol; both published phases are required"
        )
    for phase, settings in value["phases"].items():
        rows = settings.get("cases")
        if (
            not isinstance(rows, list)
            or not rows
            or len(rows) != settings.get("workloads")
            or len({row["workload_id"] for row in rows}) != len(rows)
            or settings.get("variants") != (VARIANTS if phase == "small" else ["a5"])
            or settings.get("candidate_limit") != (50 if phase == "small" else None)
            or settings.get("keep") != (10 if phase == "small" else 50)
        ):
            raise ValueError(f"invalid frozen {phase} inventory")
        for row in rows:
            for key in ("input_sha256", "labels_sha256"):
                digest = row.get(key)
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)
                ):
                    raise ValueError(f"protocol case is missing its scientific {key}")
    return value


def _verified_extraction(archive: Path, root: Path, archive_sha: str) -> dict:
    if root.is_symlink():
        raise ValueError("E5 extraction directory must not be a symlink")
    if root.exists() and any(root.iterdir()):
        manifest = _read_json(root / "download-manifest.json")
        if (
            manifest.get("archive_sha256") != archive_sha
            or manifest.get("platform") != "e5-2673"
        ):
            raise ValueError(
                "existing E5 extraction differs from the requested archive"
            )
        return manifest
    return extract_cpu_archive(
        archive, root, platform="e5-2673", expected_sha256=archive_sha
    )


def _prepare_small(
    archive: Path, root: Path, protocol: dict, progress: Callable | None
) -> Path:
    raw = root / "raw-e5"
    manifest = _verified_extraction(archive, raw, sha256_file(archive))
    manifest_hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
    registry = raw / "network_info/all_tasks.pkl"
    if not registry.is_file() or sha256_file(registry) != manifest_hashes.get(
        "network_info/all_tasks.pkl"
    ):
        raise ValueError("E5 portable metadata registry is missing or changed")
    settings = protocol["phases"]["small"]
    expected = {row["workload_id"]: row for row in settings["cases"]}
    groups = defaultdict(list)
    targets = set()
    for path in sorted((raw / "measure_records/e5-2673").glob("*")):
        if path.suffix not in {".json", ".jsonl"} or not path.is_file():
            continue
        descriptor = _source_descriptor(path, raw)
        if descriptor["sha256"] != manifest_hashes.get(descriptor["path"]):
            raise ValueError("extracted E5 measurements changed from the archive")
        if not descriptor["records"]:
            continue
        identifier = (
            "tenset-" + _digest([descriptor["workload_key"], descriptor["target"]])[:24]
        )
        if identifier in expected:
            groups[identifier].append(descriptor)
            targets.add(descriptor["target"])
    if set(groups) != set(expected):
        missing = sorted(set(expected) - set(groups))
        raise ValueError(
            f"CPU archive is missing {len(missing)} frozen E5 workloads: {missing[:3]}"
        )
    if len(targets) != 1:
        raise ValueError("frozen E5 cohort must have exactly one measurement target")
    target = targets.pop()
    if progress:
        progress(
            "Loading portable program metadata; no native TVM installation is used"
        )
    graphs = {
        entry["workload_key"]: entry["tensor_graph"]
        for entry in load_tenset_registry(registry)
    }
    if sha256_file(registry) != manifest_hashes["network_info/all_tasks.pkl"]:
        raise ValueError("portable metadata registry changed while loading")
    rows = []
    sources = []
    for number, identifier in enumerate(expected, 1):
        descriptors = groups[identifier]
        document = prepare_records(
            [raw / entry["path"] for entry in descriptors],
            target=target,
            seed=42,
            min_candidates=50,
        )
        measured_hashes = {
            Path(item["path"]).relative_to(raw).as_posix(): item["sha256"]
            for item in document["provenance"]["sources"]
        }
        if measured_hashes != {item["path"]: item["sha256"] for item in descriptors}:
            raise ValueError("E5 measurement source changed during preparation")
        if len(document["workloads"]) != 1:
            raise ValueError("one frozen E5 group must prepare exactly one workload")
        workload = document["workloads"][0]
        if workload["workload_id"] != identifier or workload["split"] != "test":
            raise ValueError(
                "E5 workload identity or project split differs from the frozen cohort"
            )
        workload["context"].update(
            _program_metadata(descriptors[0]["workload_key"], None, graphs)
        )
        selected = sorted(
            workload["candidates"],
            key=lambda item: _digest([42, identifier, item["candidate_id"]]),
        )[:50]
        # This new artifact contains precisely the measured candidate pool used
        # by the study. Legacy private baseline inputs and absolute source paths
        # are not needed to rerun Jev/Random and are not copied into it.
        workload["candidates"] = [
            {key: item[key] for key in ("candidate_id", "configuration", "runtime_ms")}
            for item in selected
        ]
        rows.append(workload)
        sources.extend(descriptors)
        if progress:
            progress(f"Prepared frozen E5 workload {number}/{len(expected)}")
    output = root / "prepared-e5-w120-c50-metadata.json"
    _publish(
        output,
        {
            "schema_version": 1,
            "dataset": "tenset",
            "provenance": {
                "purpose": (
                    "portable scientific-input reproduction of the published E5 cohort"
                ),
                "target": target,
                "platform": "e5-2673",
                "seed": 42,
                "dataset_license": "CC BY 4.0",
                "archive_sha256": manifest["archive_sha256"],
                "registry_sha256": manifest_hashes["network_info/all_tasks.pkl"],
                "candidate_selection": (
                    "first 50 by sha256([42,workload_id,candidate_id])"
                ),
                "source_files": sources,
                "historical_prepared_byte_identity_claimed": False,
            },
            "workloads": rows,
        },
    )
    return output


def _verify_scientific_inputs(path: Path, protocol: dict, phase: str) -> dict:
    # Reuse the evaluator's exact float32 recovery and candidate ordering.
    from jev_compiler_eval.evaluation.tenset_ablation import _descriptor, _phase_cases

    settings = protocol["phases"][phase]
    local = {**settings, "path": str(path), "expected_sha256": sha256_file(path)}
    actual = {
        case.workload.workload_id: _descriptor(case, extra)
        for case, extra in _phase_cases({"seed": 42, "phases": {phase: local}}, phase)
    }
    expected = {row["workload_id"]: row for row in settings["cases"]}
    if set(actual) != set(expected):
        raise ValueError(
            f"{phase} workload inventory differs from the published scientific inputs"
        )
    for identifier, expected_case in expected.items():
        row = actual[identifier]
        for key in (
            "input_sha256",
            "labels_sha256",
            "task_weight",
            "runtime_basis",
            "paper_normalizer_ms",
        ):
            if row.get(key) != expected_case.get(key):
                raise ValueError(
                    f"{phase}/{identifier}: scientific input mismatch in {key}"
                )
        if len(row["candidate_ids"]) != expected_case["candidate_count"]:
            raise ValueError(f"{phase}/{identifier}: frozen candidate count differs")
    return {
        "workloads": len(actual),
        "scientific_input_hashes_matched": len(actual),
        "label_hashes_matched": len(actual),
    }


def prepare_tenset_reproduction(
    archive: str | Path | None,
    output_dir: str | Path,
    config_output: str | Path,
    results_dir: str | Path,
    *,
    prepared_data_root: str | Path | None = None,
    protocol_path: str | Path | None = None,
    template_path: str | Path | None = None,
    paper_results_dir: str | Path | None = None,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Verify bundled data or build datasets, then write new local configs.

    ``resume`` reuses only outputs with identical source/protocol/code inputs.
    Every selected measurement and registry is checked against extraction
    provenance; scientific model inputs and hidden labels are compared against
    the published compact descriptor. Bundled prepared data additionally require
    byte-exact original file checksums and are never copied or modified. Their
    validation does not access the original machine's measurement/archive paths.
    Changed artifacts are never overwritten.
    """
    if (archive is None) == (prepared_data_root is None):
        raise ValueError("provide exactly one of archive or prepared_data_root")
    if type(resume) is not bool:
        raise ValueError("resume must be a boolean")
    archive = Path(archive).resolve() if archive is not None else None
    prepared_data_root = (
        Path(prepared_data_root).resolve() if prepared_data_root is not None else None
    )
    root_input = Path(output_dir).absolute()
    if root_input.is_symlink():
        raise ValueError("reproduction output must not be a symlink")
    root = root_input.resolve()
    config_output, results_dir = (
        Path(config_output).resolve(),
        Path(results_dir).resolve(),
    )
    paper_results = (
        Path(paper_results_dir).resolve()
        if paper_results_dir
        else results_dir.parent / "reproduction-paper"
    )
    if results_dir.is_relative_to(root) or paper_results.is_relative_to(root):
        raise ValueError(
            "result directories must be outside the prepared data directory"
        )
    if archive is not None and not archive.is_file():
        raise FileNotFoundError(
            f"CPU archive is missing: {archive}; supply dataset_cpu_v3.3.zip"
        )
    protocol_path = Path(protocol_path or DEFAULT_PROTOCOL).resolve()
    template_path = Path(template_path or DEFAULT_TEMPLATE).resolve()
    protocol = _protocol(protocol_path)
    template = yaml.safe_load(template_path.read_text())
    if (
        template["model"] != protocol["model"]
        or template["study"]["seed"] != protocol["seed"]
        or template["study"]["repeats"] != protocol["repeats"]
    ):
        raise ValueError(
            "study template differs from the published model/seed/repeat protocol"
        )
    paper_templates = {
        name: PROJECT_ROOT / f"experiments/tenset/paper-resnet50/{name}.yaml"
        for name in ("pilot", "full")
    }
    bundled_paths = {}
    if prepared_data_root is not None:
        if any(
            path.is_relative_to(prepared_data_root)
            for path in (root, config_output, results_dir, paper_results)
        ):
            raise ValueError("new reproduction outputs must be outside bundled data")
        dataset_root = prepared_data_root / "data/tenset"
        bundled_paths = {
            "small": dataset_root / "prepared-w120-c50-s42-metadata.json",
            "full": dataset_root / "paper-resnet50-platinum/index.json",
        }
        for phase, path in bundled_paths.items():
            if not path.is_file():
                raise FileNotFoundError(
                    f"bundled prepared {phase} data is missing: {path}"
                )
            if sha256_file(path) != protocol["phases"][phase].get("expected_sha256"):
                raise ValueError(
                    f"bundled {phase} file SHA-256 differs from the published original"
                )
    manifest_path = root / "reproduction-preparation.json"
    state = {
        "format": "tenset-zip-reproduction-v1",
        "source_mode": "cpu_archive" if archive is not None else "prepared_data",
        "archive_sha256": sha256_file(archive) if archive is not None else None,
        "prepared_data_root": str(prepared_data_root)
        if prepared_data_root is not None
        else None,
        "prepared_source_sha256": {
            phase: sha256_file(path) for phase, path in bundled_paths.items()
        },
        "protocol_sha256": sha256_file(protocol_path),
        "template_sha256": sha256_file(template_path),
        "bootstrap_sha256": sha256_file(Path(__file__)),
        "paper_template_sha256": {
            name: sha256_file(path) for name, path in paper_templates.items()
        },
        "config_output": str(config_output),
        "results_dir": str(results_dir),
        "paper_results_dir": str(paper_results),
    }
    if root.exists() and any(root.iterdir()):
        if not resume:
            raise FileExistsError(
                "reproduction output is nonempty; use --resume with identical inputs"
            )
        if not manifest_path.is_file() or _read_json(manifest_path) != state:
            raise ValueError(
                "archive, protocol, code or output settings changed on resume"
            )
    elif resume:
        raise FileNotFoundError(
            "resume requires an existing reproduction preparation manifest"
        )
    _publish(manifest_path, state)
    small_path = (
        _prepare_small(archive, root, protocol, progress)
        if archive is not None
        else bundled_paths["small"]
    )
    small_matches = _verify_scientific_inputs(small_path, protocol, "small")
    paper_root = root / "paper-resnet50-platinum"
    paper_index = (
        prepare_paper_collection(
            archive,
            paper_root,
            extract_dir=root / "raw-platinum",
            resume=resume and (paper_root / "preparation.json").is_file(),
            progress=progress,
        )
        if archive is not None
        else bundled_paths["full"]
    )
    full_matches = _verify_scientific_inputs(paper_index, protocol, "full")
    if archive is not None:
        if sha256_file(archive) != state["archive_sha256"]:
            raise ValueError("CPU archive changed during reproduction preparation")
    else:
        for phase, path in bundled_paths.items():
            if sha256_file(path) != state["prepared_source_sha256"][phase]:
                raise ValueError(f"bundled {phase} data changed during verification")
    settings = copy.deepcopy(template)
    settings["study"]["name"] = "tenset-reproduction-context-ablation"
    settings["study"]["output_dir"] = str(results_dir)
    for phase, path in (("small", small_path), ("full", paper_index)):
        source = protocol["phases"][phase]
        settings["phases"][phase] = {
            "path": str(path),
            "workloads": source["workloads"],
            "candidate_limit": source["candidate_limit"],
            "keep": source["keep"],
            "variants": source["variants"],
            **({"expected_sha256": sha256_file(path)} if phase == "small" else {}),
        }
    generated = {config_output: yaml.safe_dump(settings, sort_keys=False)}
    stem = config_output.stem.removesuffix("-study")
    paper_configs = {}
    for name, source in paper_templates.items():
        paper = yaml.safe_load(source.read_text())
        paper["dataset"]["config"]["path"] = str(paper_index)
        if name == "pilot":
            paper["dataset"]["config"]["max_workloads"] = min(
                paper["dataset"]["config"]["max_workloads"],
                protocol["phases"]["full"]["workloads"],
            )
        paper["experiment"]["output_dir"] = str(paper_results / name)
        paper["models"][1]["config"]["cache_dir"] = str(paper_results / "jev-cache")
        path = config_output.with_name(f"{stem}-paper-{name}.yaml")
        generated[path] = yaml.safe_dump(paper, sort_keys=False)
        paper_configs[name] = path
    for path, text in generated.items():
        _publish_text(path, text)
    report = {
        "protocol": "tenset-zip-reproduction-v1",
        "source_mode": state["source_mode"],
        "api_requests_made": 0,
        "archive_sha256": state["archive_sha256"],
        "config_path": str(config_output),
        "prepared_path": str(small_path),
        "paper_index_path": str(paper_index),
        "paper_pilot_config_path": str(paper_configs["pilot"]),
        "paper_full_config_path": str(paper_configs["full"]),
        "prepared_file_sha256": sha256_file(small_path),
        "paper_index_sha256": sha256_file(paper_index),
        "scientific_input_verification": {"small": small_matches, "full": full_matches},
        "full_candidate_records": load_paper_index(paper_index)["provenance"][
            "candidate_count"
        ],
        "historical_prepared_byte_identity_claimed": prepared_data_root is not None,
        "new_local_configuration": True,
    }
    _publish(root / "reproduction-report.json", report)
    return report
