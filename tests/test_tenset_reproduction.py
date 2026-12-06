"""Fresh-archive preparation uses inert native program fixtures, never live APIs."""

import copy
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
import test_tenset_paper_preparation as paper_fixtures
import yaml

import jev_compiler_eval.models.jev_tournament as tournament_module
from jev_compiler_eval.datasets import tenset_paper as paper
from jev_compiler_eval.datasets.tenset import (
    TenSetDataset,
    prepare_records,
    workload_split,
)
from jev_compiler_eval.datasets.tenset_metadata import metadata_from_tensor_graph
from jev_compiler_eval.datasets.tenset_registry import load_tenset_registry
from jev_compiler_eval.datasets.tenset_reproduction import prepare_tenset_reproduction
from jev_compiler_eval.datasets.tenset_tutorial_protocol import _measurement_filename
from jev_compiler_eval.evaluation import tenset_ablation as ablation
from jev_compiler_eval.evaluation.tenset_paper import preflight_tenset_paper

ROOT = Path(__file__).resolve().parents[1]
E5_TARGET = "llvm -keys=cpu -link-params=0 -mcpu=core-avx2 -model=e5-2673"
registry_factory = paper_fixtures.registry_factory
paper_fixture = paper_fixtures.paper_fixture


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def forbid(*args, **kwargs):
    raise AssertionError("offline preparation initialized credentials or an API client")


def compact_descriptor(case, extra):
    row = ablation._descriptor(case, extra)
    return {
        key: value
        for key, value in row.items()
        if key
        in {
            "workload_id",
            "task_weight",
            "runtime_basis",
            "input_sha256",
            "labels_sha256",
            "paper_normalizer_ms",
        }
    } | {"candidate_count": len(case.candidates)}


@pytest.fixture
def reproduction_fixture(tmp_path, paper_fixture, registry_factory):
    """Combine both hardware collections in a tiny, upstream-shaped CPU ZIP."""
    raw, _, _, _ = paper_fixture(weights=(3, 7), counts=(8, 11))
    make_task, _, executed = registry_factory
    native = load_tenset_registry(
        ROOT / "tests/fixtures/tenset_registry/native_registry.pkl"
    )
    keys = [
        json.dumps([f"synthetic-reproduction-{number}", 16, 8]) for number in range(100)
    ]
    keys = [key for key in keys if workload_split(key, seed=42) == "test"][:2]
    metadata = {}
    tasks = []
    e5 = raw / "measure_records/e5-2673"
    e5.mkdir()
    sources = []
    for position, key in enumerate(keys):
        graph = native[position]["tensor_graph"]
        tasks.append(make_task(key, graph_value=graph))
        metadata[key] = metadata_from_tensor_graph(graph)
        rows = [
            {
                "i": [[key, E5_TARGET], [[], [["SP", 0, 0, 64, [number + 1, 1], 1]]]],
                "r": [[(number + 1) * 0.001], 0, 0.0, 0.0],
                "v": "v0.6",
            }
            for number in range(60)
        ]
        repeated = copy.deepcopy(rows[0])
        repeated["r"][0] = [0.003]
        rows.append(repeated)
        failed = copy.deepcopy(rows[-1])
        failed["r"] = [[1e10], 2, 0.0, 0.0]
        rows.append(failed)
        source = e5 / _measurement_filename(key)
        source.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        sources.append(source)
    (raw / "network_info/all_tasks.pkl").write_bytes(pickle.dumps(tasks, protocol=4))

    expected_small = prepare_records(
        sources, target=E5_TARGET, seed=42, min_candidates=50
    )
    for workload in expected_small["workloads"]:
        workload["context"].update(metadata[workload["context"]["workload_key"]])
    expected_small_path = tmp_path / "expected-small.json"
    expected_small_path.write_text(json.dumps(expected_small))
    small_cases = TenSetDataset(
        {
            "path": str(expected_small_path),
            "split": "test",
            "seed": 42,
            "candidate_limit": 50,
        }
    ).load()
    expected_full = paper.prepare_paper_collection(raw, tmp_path / "expected-full")
    full_cases = list(
        ablation._phase_cases(
            {
                "phases": {
                    "full": {
                        "path": str(expected_full),
                        "expected_sha256": digest(expected_full),
                        "workloads": 2,
                    }
                }
            },
            "full",
        )
    )
    template = yaml.safe_load(
        (ROOT / "experiments/tenset/ablation/study.yaml").read_text()
    )
    protocol = {
        "format": "tenset-context-ablation-compact-protocol-v1",
        "protocol": ablation.PROTOCOL,
        "name": "synthetic-reproduction-protocol",
        "seed": 42,
        "repeats": 3,
        "model": template["model"],
        "pricing": template["pricing"],
        "feature_version": ablation.FEATURE_VERSION,
        "phases": {
            "small": {
                "workloads": 2,
                "candidate_limit": 50,
                "keep": 10,
                "variants": list(ablation.VARIANTS),
                "expected_sha256": digest(expected_small_path),
                "cases": [
                    compact_descriptor(
                        case,
                        {"task_weight": 1, "runtime_basis": "measured_milliseconds"},
                    )
                    for case in small_cases
                ],
            },
            "full": {
                "workloads": 2,
                "candidate_limit": None,
                "keep": 50,
                "variants": ["a5"],
                "expected_sha256": digest(expected_full),
                "cases": [
                    compact_descriptor(case, extra) for case, extra in full_cases
                ],
            },
        },
    }
    protocol_path = tmp_path / "synthetic-protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    archive = tmp_path / "Downloads with spaces" / "synthetic-cpu.zip"
    archive.parent.mkdir()
    with ZipFile(archive, "w") as output:
        for path in raw.rglob("*"):
            if path.is_file():
                output.write(path, "dataset_cpu/" + path.relative_to(raw).as_posix())
    assert executed == []
    return {
        "archive": archive,
        "output_dir": tmp_path / "new prepared data",
        "config_output": tmp_path / "local configs/reproduction-study.yaml",
        "results_dir": tmp_path / "new results/context-ablation",
        "protocol_path": protocol_path,
        "protocol": protocol,
        "executed": executed,
    }


def arguments(fixture):
    return {
        key: fixture[key]
        for key in (
            "archive",
            "output_dir",
            "config_output",
            "results_dir",
            "protocol_path",
        )
    }


def test_cpu_zip_reconstructs_scientific_inputs_and_new_local_configs_offline(
    reproduction_fixture, monkeypatch
):
    fixture = reproduction_fixture
    monkeypatch.setattr(tournament_module, "JevApiClient", forbid)
    monkeypatch.setattr("dotenv.load_dotenv", forbid)
    report = prepare_tenset_reproduction(**arguments(fixture))
    config_path = Path(report["config_path"])
    prepared_path = Path(report["prepared_path"])
    index_path = Path(report["paper_index_path"])
    config = yaml.safe_load(config_path.read_text())
    assert config_path == fixture["config_output"]
    assert Path(config["phases"]["small"]["path"]) == prepared_path
    assert Path(config["phases"]["full"]["path"]) == index_path
    assert config["phases"]["small"]["expected_sha256"] == digest(prepared_path)
    assert (
        config["phases"]["small"]["expected_sha256"]
        != fixture["protocol"]["phases"]["small"]["expected_sha256"]
    )
    assert Path(config["study"]["output_dir"]) == fixture["results_dir"]
    assert config["study"]["seed"] == 42
    assert config["study"]["repeats"] == 3
    for phase in ("small", "full"):
        settings = config["phases"][phase]
        study = {
            "seed": 42,
            "phases": {
                phase: {**settings, "expected_sha256": digest(Path(settings["path"]))}
            },
        }
        actual = {
            case.workload.workload_id: compact_descriptor(case, extra)
            for case, extra in ablation._phase_cases(study, phase)
        }
        expected = {
            row["workload_id"]: row
            for row in fixture["protocol"]["phases"][phase]["cases"]
        }
        assert actual == expected
    frozen = ablation.prepare_ablation(config_path)
    preflight = ablation.preflight_ablation(frozen)
    assert preflight["api_requests_made"] == 0
    assert preflight["selected_decisions"] == 2 * 7 * 3 + 2 * 3
    paper_plan = preflight_tenset_paper(report["paper_pilot_config_path"])
    assert paper_plan["api_requests_made"] == 0
    assert paper_plan["full_network_tasks"] == 2
    assert fixture["executed"] == []


def test_resume_reuses_verified_inputs_without_changing_artifacts(reproduction_fixture):
    fixture = reproduction_fixture
    first = prepare_tenset_reproduction(**arguments(fixture))
    paths = [
        Path(first[key])
        for key in (
            "config_path",
            "prepared_path",
            "paper_index_path",
            "paper_pilot_config_path",
            "paper_full_config_path",
        )
    ]
    before = {path: path.read_bytes() for path in paths}
    again = prepare_tenset_reproduction(**arguments(fixture), resume=True)
    assert Path(again["config_path"]) == fixture["config_output"]
    assert {path: path.read_bytes() for path in paths} == before


@pytest.mark.parametrize(
    "change", ["archive", "protocol", "prepared", "full_shard", "registry"]
)
def test_resume_rejects_changed_source_or_prepared_scientific_artifacts(
    reproduction_fixture, change
):
    fixture = reproduction_fixture
    first = prepare_tenset_reproduction(**arguments(fixture))
    config_before = fixture["config_output"].read_bytes()
    if change == "archive":
        fixture["archive"].write_bytes(
            fixture["archive"].read_bytes() + b"changed archive\n"
        )
    elif change == "protocol":
        document = json.loads(fixture["protocol_path"].read_text())
        document["phases"]["small"]["cases"][0]["labels_sha256"] = "0" * 64
        fixture["protocol_path"].write_text(json.dumps(document))
    elif change == "prepared":
        path = Path(first["prepared_path"])
        document = json.loads(path.read_text())
        document["workloads"][0]["candidates"][0]["runtime_ms"] *= 2
        path.write_text(json.dumps(document))
    elif change == "registry":
        registry = fixture["output_dir"] / "raw-e5/network_info/all_tasks.pkl"
        registry.write_bytes(registry.read_bytes() + b"changed metadata registry\n")
    else:
        index = Path(first["paper_index_path"])
        document = json.loads(index.read_text())
        shard = index.parent / document["shards"][0]["path"]
        shard.write_text(shard.read_text() + "\n")
    with pytest.raises((ValueError, FileExistsError)):
        prepare_tenset_reproduction(**arguments(fixture), resume=True)
    assert fixture["config_output"].read_bytes() == config_before


@pytest.mark.parametrize("field", ["workload_id", "input_sha256", "labels_sha256"])
def test_unmatched_published_cohort_or_metadata_never_publishes_a_run_config(
    reproduction_fixture, field
):
    fixture = reproduction_fixture
    document = json.loads(fixture["protocol_path"].read_text())
    document["phases"]["small"]["cases"][0][field] = (
        "missing-workload" if field == "workload_id" else "0" * 64
    )
    fixture["protocol_path"].write_text(json.dumps(document))
    with pytest.raises(ValueError):
        prepare_tenset_reproduction(**arguments(fixture))
    assert not fixture["config_output"].exists()


@pytest.mark.parametrize("field", ["protocol", "feature_version"])
def test_unsupported_protocol_or_filter_version_fails_before_creating_output(
    reproduction_fixture, field
):
    fixture = reproduction_fixture
    document = json.loads(fixture["protocol_path"].read_text())
    document[field] = "unsupported-future-protocol"
    fixture["protocol_path"].write_text(json.dumps(document))
    with pytest.raises(ValueError):
        prepare_tenset_reproduction(**arguments(fixture))
    assert not fixture["output_dir"].exists()
    assert not fixture["config_output"].exists()
    assert not fixture["results_dir"].exists()


def test_cli_needs_no_git_native_tvm_api_key_or_project_working_directory(
    reproduction_fixture, tmp_path
):
    fixture = reproduction_fixture
    bootstrap = tmp_path / "offline-bootstrap"
    bootstrap.mkdir()
    (bootstrap / "sitecustomize.py").write_text(
        "import builtins\nimport dotenv\nimport typesafe_sdk\n"
        "def forbid(*args, **kwargs):\n"
        "    raise AssertionError('offline CLI loaded credentials or SDK')\n"
        "class ForbiddenClient:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        forbid()\n"
        "dotenv.load_dotenv = forbid\n"
        "typesafe_sdk.TypeSafeClient = ForbiddenClient\n"
        "original_import = builtins.__import__\n"
        "def safe_import(name, *args, **kwargs):\n"
        "    if name == 'tvm' or name.startswith('tvm.'):\n"
        "        raise AssertionError('native TVM import')\n"
        "    return original_import(name, *args, **kwargs)\n"
        "builtins.__import__ = safe_import\n"
    )
    executable = bootstrap / "git"
    executable.write_text("#!/bin/sh\nexit 99\n")
    executable.chmod(0o755)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"TYPESAFE_API_KEY", "JEV_API_KEY", "OPENAI_API_KEY"}
    }
    env["PYTHONPATH"] = str(bootstrap)
    env["PATH"] = str(bootstrap) + os.pathsep + env.get("PATH", "")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_tenset_reproduction.py"),
            "--archive",
            str(fixture["archive"]),
            "--output-dir",
            str(fixture["output_dir"]),
            "--config-output",
            str(fixture["config_output"]),
            "--results-dir",
            str(fixture["results_dir"]),
            "--protocol",
            str(fixture["protocol_path"]),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert fixture["config_output"].is_file()
    assert not list(fixture["results_dir"].rglob("predictions.jsonl"))


@pytest.fixture
def relocated_prepared_data(reproduction_fixture, tmp_path):
    fixture = reproduction_fixture
    original = prepare_tenset_reproduction(**arguments(fixture))
    bundled = tmp_path / "relocated bundle"
    data = bundled / "data/tenset"
    data.mkdir(parents=True)
    small = data / "prepared-w120-c50-s42-metadata.json"
    shutil.copyfile(original["prepared_path"], small)
    full = data / "paper-resnet50-platinum"
    shutil.copytree(Path(original["paper_index_path"]).parent, full)
    protocol = copy.deepcopy(fixture["protocol"])
    protocol["phases"]["small"]["expected_sha256"] = digest(small)
    protocol["phases"]["full"]["expected_sha256"] = digest(full / "index.json")
    reference = tmp_path / "relocated-protocol.json"
    reference.write_text(json.dumps(protocol))
    fixture["archive"].unlink()
    shutil.rmtree(fixture["output_dir"])
    shutil.rmtree(tmp_path / "raw")
    shutil.rmtree(tmp_path / "expected-full")
    (tmp_path / "expected-small.json").unlink()
    return {
        "archive": None,
        "prepared_data_root": bundled,
        "output_dir": tmp_path / "rebound preparation",
        "config_output": tmp_path / "rebound configs/study.yaml",
        "results_dir": tmp_path / "rebound results/ablation",
        "protocol_path": reference,
    }


def test_bundled_data_are_portable_read_only_and_need_no_original_sources(
    relocated_prepared_data, monkeypatch
):
    options = relocated_prepared_data
    bundled = options["prepared_data_root"]
    before = {path: digest(path) for path in bundled.rglob("*") if path.is_file()}
    monkeypatch.setattr(tournament_module, "JevApiClient", forbid)
    monkeypatch.setattr("dotenv.load_dotenv", forbid)
    monkeypatch.setattr(
        "jev_compiler_eval.datasets.tenset_reproduction._prepare_small", forbid
    )
    monkeypatch.setattr(
        "jev_compiler_eval.datasets.tenset_reproduction.prepare_paper_collection",
        forbid,
    )
    report = prepare_tenset_reproduction(**options)
    assert report["source_mode"] == "prepared_data"
    assert report["historical_prepared_byte_identity_claimed"] is True
    assert report["api_requests_made"] == 0
    assert {path: digest(path) for path in before} == before
    assert not (options["output_dir"] / "raw-e5").exists()
    assert not (options["output_dir"] / "raw-platinum").exists()
    frozen = ablation.prepare_ablation(report["config_path"])
    assert ablation.preflight_ablation(frozen)["api_requests_made"] == 0
    assert (
        preflight_tenset_paper(report["paper_pilot_config_path"])["api_requests_made"]
        == 0
    )
    assert (
        preflight_tenset_paper(report["paper_full_config_path"])["api_requests_made"]
        == 0
    )


def test_bundled_prepared_file_must_match_its_original_checksum(
    relocated_prepared_data,
):
    options = relocated_prepared_data
    small = (
        options["prepared_data_root"]
        / "data/tenset/prepared-w120-c50-s42-metadata.json"
    )
    small.write_text(small.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_tenset_reproduction(**options)
    assert not options["output_dir"].exists()
    assert not options["config_output"].exists()


def test_cli_accepts_relocated_prepared_data_without_the_cpu_archive(
    relocated_prepared_data, tmp_path
):
    options = relocated_prepared_data
    command = [sys.executable, str(ROOT / "scripts/prepare_tenset_reproduction.py")]
    for name in ("prepared_data_root", "output_dir", "config_output", "results_dir"):
        command.extend(["--" + name.replace("_", "-"), str(options[name])])
    command.extend(["--protocol", str(options["protocol_path"])])
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report, _ = json.JSONDecoder().raw_decode(result.stdout[result.stdout.index("{") :])
    assert report["source_mode"] == "prepared_data"
    assert report["api_requests_made"] == 0
    assert options["config_output"].is_file()
