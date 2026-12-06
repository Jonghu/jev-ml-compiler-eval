"""Submission archives preserve evidence while excluding workstation state."""

import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from jev_compiler_eval.evaluation.submission import (
    ABLATION_DATA,
    ARCHIVE_ROOT,
    PAPER_DATA,
    SMALL_DATA,
    package_submission,
)


def _write(root, name, content="{}"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _json(root, name, value):
    return _write(root, name, json.dumps(value) + "\n")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for name, content in {
        "README.md": "# Project\n",
        "SUBMISSION.md": "# Submission\n",
        "pyproject.toml": '[project]\nname="test"\nversion="0.1.0"\n',
        "uv.lock": "version = 1\n",
        ".python-version": "3.11\n",
        ".env.example": "TYPESAFE_API_KEY=\n",
        "scripts/run.py": "print('ready')\n",
        "src/project/__init__.py": "",
        "tests/test_example.py": "def test_ready(): assert True\n",
        "tests/fixtures/native_registry.pkl": "inert fixture placeholder",
        "docs/results/tenset/context-ablation/per_workload.csv": "score\n0.35\n",
        "report/main.tex": "Course report\n",
        "data/README.md": "Local data instructions\n",
        "results/README.md": "Generated results instructions\n",
    }.items():
        _write(root, name, content)
    return root


def _originals(root):
    _json(root, SMALL_DATA, {"dataset": "tenset", "workloads": []})
    _json(root, PAPER_DATA / "index.json", {"shards": [{"path": "shards/task.json"}]})
    _json(root, PAPER_DATA / "preparation.json", {"source": "/original/Mac/data"})
    _json(root, PAPER_DATA / "shards/task.json", {"runtime_ms": 1.25})
    variants = ["a0", "a1", "a2", "a3", "a4-asc", "a4-desc", "a5"]
    phases = {
        "small": {"cases": [{"workload_id": "kernel"}], "variants": variants},
        "full": {"cases": [{"workload_id": "task"}], "variants": ["a5"]},
    }
    _json(root, ABLATION_DATA / "study.json", {"repeats": 3, "phases": phases})
    _json(root, ABLATION_DATA / "config.json", {"seed": 42})
    for phase, settings in phases.items():
        identifier = settings["cases"][0]["workload_id"]
        fingerprint = hashlib.sha256(json.dumps(identifier).encode()).hexdigest()
        for repeat in (1, 2, 3):
            for variant in settings["variants"]:
                directory = ABLATION_DATA / "runs" / phase / variant / f"rep{repeat}"
                _json(root, directory / "run.json", {"workloads": 1})
                _write(
                    root,
                    directory / "predictions.jsonl",
                    json.dumps({"runtime_ms": 1.25, "workload_id": identifier}) + "\n",
                )
                receipt = (
                    ABLATION_DATA
                    / "receipts"
                    / phase
                    / variant
                    / f"rep{repeat}"
                    / f"{fingerprint}.json"
                )
                _json(root, receipt, {"runtime_ms": 1.25})
            cache = ABLATION_DATA / "jev-cache" / phase / f"rep{repeat}"
            _json(root, cache / ("a" * 64 + ".json"), {"request": {}, "response": {}})


def _manifest(archive):
    return json.loads(archive.read(f"{ARCHIVE_ROOT}/SUBMISSION-MANIFEST.json"))


def test_default_includes_reviewed_data_and_native_fixtures_without_git(
    project, tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("packaging must not call Git or another subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    result = package_submission(project, tmp_path / "submission.zip")
    with ZipFile(result["archive"]) as archive:
        names = archive.namelist()
        assert f"{ARCHIVE_ROOT}/tests/fixtures/native_registry.pkl" in names
        assert (
            f"{ARCHIVE_ROOT}/docs/results/tenset/context-ablation/per_workload.csv"
            in names
        )
        assert f"{ARCHIVE_ROOT}/SUBMISSION.md" in names
        manifest = _manifest(archive)
        assert manifest["reviewed_tenset_experimental_data_included"]
        assert not manifest["original_experiment_data_included"]
        assert not manifest["portable_frozen_resume_claimed"]
        assert not manifest["git_required"]
        assert len(names) == len(manifest["files"]) + 1
        for entry in manifest["files"]:
            value = archive.read(f"{ARCHIVE_ROOT}/{entry['path']}")
            assert entry["bytes"] == len(value)
            assert entry["sha256"] == hashlib.sha256(value).hexdigest()


def test_default_excludes_workstation_state_and_local_experiments(project, tmp_path):
    forbidden = [
        ".env",
        ".git/config",
        ".venv/token.json",
        ".cache/key.json",
        "data/tenset/raw/large.json",
        "results/tenset/private.json",
        "experiments/tenset/local/private.yaml",
        "docs/private/notes.md",
        "docs/.hidden/notes.json",
        "src/project/__pycache__/cached.pyc",
        "docs/note.md.bak",
        "scripts/test.py.tmp",
        "docs/key.pem",
        "docs/archive.zip",
        "docs/private-notes.md",
        "scripts/private_temp.py",
        "scripts/.env",
        "private-notes.md",
    ]
    for path in forbidden:
        _write(project, path, "DO NOT INCLUDE")
    result = package_submission(project, tmp_path / "submission.zip")
    with ZipFile(result["archive"]) as archive:
        names = set(archive.namelist())
        for path in forbidden:
            assert f"{ARCHIVE_ROOT}/{path}" not in names


def test_source_package_preserves_ordinary_repository_data_parts(project, tmp_path):
    """Even a repackaged source ZIP must retain separately restorable bundles."""
    part = project / "submission-data/tenset/part-00000.bin"
    part.parent.mkdir(parents=True)
    payload = b"labelled archive-part fixture\x00\xff"
    part.write_bytes(payload)
    _json(project, "submission-data/tenset/manifest.json", {"fixture": True})
    _write(project, "submission-data/README.md", "Restore instructions\n")
    _write(project, ".gitattributes", "submission-data/**/*.bin -filter -text\n")
    result = package_submission(project, tmp_path / "submission.zip")
    with ZipFile(result["archive"]) as archive:
        assert (
            archive.read(f"{ARCHIVE_ROOT}/submission-data/tenset/{part.name}")
            == payload
        )
        assert f"{ARCHIVE_ROOT}/.gitattributes" in archive.namelist()
        manifest = _manifest(archive)
        assert manifest["repository_data_bundle_files_included"]
        assert not manifest["original_experiment_data_included"]
    assert result["repository_data_bundle_files_included"]


@pytest.mark.parametrize("directory", [False, True])
def test_source_symlinks_are_rejected(project, tmp_path, directory):
    external = tmp_path / ("external" if directory else "external.md")
    if directory:
        external.mkdir()
        _write(external, "secret.md", "secret")
    else:
        external.write_text("secret")
    (project / "docs" / ("link" if directory else "link.md")).symlink_to(external)
    destination = tmp_path / "submission.zip"
    with pytest.raises(ValueError, match="symlink|escapes"):
        package_submission(project, destination)
    assert not destination.exists()


def test_example_and_data_readme_symlinks_are_rejected(project, tmp_path):
    original = project / ".env.example"
    original.unlink()
    original.symlink_to(_write(tmp_path, "secret", "credential"))
    with pytest.raises(ValueError, match="escapes"):
        package_submission(project, tmp_path / "submission.zip")


def test_environment_example_cannot_carry_a_real_key(project, tmp_path):
    (project / ".env.example").write_text("TYPESAFE_API_KEY=do-not-leak-this\n")
    with pytest.raises(ValueError, match="empty credential values") as error:
        package_submission(project, tmp_path / "submission.zip")
    assert "do-not-leak-this" not in str(error.value)


def test_original_study_cannot_omit_variants(project, tmp_path):
    _originals(project)
    path = project / ABLATION_DATA / "study.json"
    study = json.loads(path.read_text())
    study["phases"]["small"]["variants"] = ["a0"]
    path.write_text(json.dumps(study))
    with pytest.raises(ValueError, match="every planned variant"):
        package_submission(
            project, tmp_path / "submission.zip", include_experiment_data=True
        )


def test_optional_originals_are_unchanged_and_raw_cpu_archive_is_not_copied(
    project, tmp_path
):
    external = tmp_path / "Mac-copy"
    _originals(external)
    _write(external, "data/tenset/dataset_cpu_v3.3.zip", "large source excluded")
    _write(external, ABLATION_DATA / ".env", "TYPESAFE_API_KEY=secret")
    _write(external, ABLATION_DATA / "credentials.key", "secret")
    _json(external, "results/tenset/paper-resnet50/full/metrics.json", {"score": 0.1})
    result = package_submission(
        project,
        tmp_path / "submission.zip",
        include_experiment_data=True,
        data_dir=external,
    )
    with ZipFile(result["archive"]) as archive:
        manifest = _manifest(archive)
        assert manifest["original_experiment_data_included"]
        assert manifest["original_inventory_presence_checked"]
        assert not manifest["raw_scientific_audit_performed_by_packager"]
        assert not manifest["source_cpu_archive_included"]
        for row in manifest["files"]:
            if row["kind"] == "unchanged_local_original":
                original = external / row["original_relative_path"]
                assert (
                    archive.read(f"{ARCHIVE_ROOT}/{row['path']}")
                    == original.read_bytes()
                )
        names = archive.namelist()
        assert not any(
            name.endswith(("dataset_cpu_v3.3.zip", ".env", ".key")) for name in names
        )
        note = archive.read(f"{ARCHIVE_ROOT}/local-data/README.md").decode()
        assert "not promise" in note
        assert "--root local-data/results/tenset/context-ablation" in note


@pytest.mark.parametrize(
    "missing",
    [SMALL_DATA, PAPER_DATA / "shards/task.json", ABLATION_DATA / "config.json"],
)
def test_missing_original_files_fail_before_publication(project, tmp_path, missing):
    _originals(project)
    (project / missing).unlink()
    destination = tmp_path / "submission.zip"
    with pytest.raises(FileNotFoundError, match="complete experiment data is missing"):
        package_submission(project, destination, include_experiment_data=True)
    assert not destination.exists()


def test_missing_repeat_receipt_is_not_silently_packaged_as_complete(project, tmp_path):
    _originals(project)
    receipt = next((project / ABLATION_DATA / "receipts/small/a0/rep2").glob("*.json"))
    receipt.unlink()
    with pytest.raises(FileNotFoundError, match="complete experiment data is missing"):
        package_submission(
            project, tmp_path / "submission.zip", include_experiment_data=True
        )


@pytest.mark.parametrize(
    "key", ["API-Key", "Authorization", "TYPESAFE_API_KEY", "clientSecret"]
)
def test_original_json_credential_keys_are_rejected_without_echoing_value(
    project, tmp_path, key
):
    _originals(project)
    path = project / ABLATION_DATA / "jev-cache/small/rep1" / ("a" * 64 + ".json")
    path.write_text(json.dumps({"nested": {key: "must-not-be-printed"}}))
    destination = tmp_path / "submission.zip"
    with pytest.raises(ValueError, match="credential-bearing") as error:
        package_submission(project, destination, include_experiment_data=True)
    assert "must-not-be-printed" not in str(error.value)
    assert not destination.exists()


def test_original_jsonl_credentials_are_rejected(project, tmp_path):
    _originals(project)
    prediction = project / ABLATION_DATA / "runs/small/a0/rep1/predictions.jsonl"
    prediction.write_text(
        '{"workload_id":"kernel","nested":[{"access_token":"secret"}]}\n'
    )
    with pytest.raises(ValueError, match="credential-bearing"):
        package_submission(
            project, tmp_path / "submission.zip", include_experiment_data=True
        )


def test_missing_original_prediction_rows_are_rejected(project, tmp_path):
    _originals(project)
    prediction = project / ABLATION_DATA / "runs/small/a0/rep1/predictions.jsonl"
    prediction.write_text("")
    with pytest.raises(ValueError, match="prediction inventory is incomplete"):
        package_submission(
            project, tmp_path / "submission.zip", include_experiment_data=True
        )


def test_missing_reported_raw_cache_is_rejected(project, tmp_path):
    _originals(project)
    prediction = project / ABLATION_DATA / "runs/small/a0/rep1/predictions.jsonl"
    prediction.write_text(
        json.dumps(
            {
                "workload_id": "kernel",
                "request_reports": [
                    {
                        "cache_path": (
                            "/old/Mac/results/context-ablation/"
                            "jev-cache/small/rep1/missing.json"
                        )
                    }
                ],
            }
        )
        + "\n"
    )
    with pytest.raises(FileNotFoundError, match="complete experiment data is missing"):
        package_submission(
            project, tmp_path / "submission.zip", include_experiment_data=True
        )


def test_escaping_prepared_shard_is_rejected(project, tmp_path):
    _originals(project)
    _json(
        project, PAPER_DATA / "index.json", {"shards": [{"path": "../../secret.json"}]}
    )
    with pytest.raises(ValueError, match="stay inside"):
        package_submission(
            project, tmp_path / "submission.zip", include_experiment_data=True
        )


def test_size_cap_is_atomic_and_existing_output_is_preserved(project, tmp_path):
    destination = tmp_path / "submission.zip"
    with pytest.raises(ValueError, match="max-size-mb"):
        package_submission(project, destination, max_size_mb=0.00001)
    assert not destination.exists()
    assert not list(tmp_path.glob(".submission-*.zip"))
    destination.write_bytes(b"previous submission")
    with pytest.raises(FileExistsError, match="already exists"):
        package_submission(project, destination)
    assert destination.read_bytes() == b"previous submission"


def test_data_dir_requires_opt_in(project, tmp_path):
    with pytest.raises(ValueError, match="requires --include-experiment-data"):
        package_submission(project, tmp_path / "submission.zip", data_dir=tmp_path)


def test_actual_project_archive_extracts_with_real_experimental_exports(
    tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PATH", "")
    result = package_submission(root, tmp_path / "submission.zip")
    with ZipFile(result["archive"]) as archive:
        archive.extractall(tmp_path / "extracted")
    extracted = tmp_path / "extracted" / ARCHIVE_ROOT
    assert not (extracted / ".git").exists()
    assert (extracted / "uv.lock").is_file()
    assert (extracted / "tests/fixtures/tenset_registry/native_registry.pkl").is_file()
    for name in (
        "context-ablation",
        "paper-resnet50",
        "size-sweep",
        "tutorial-500-platinum-test",
    ):
        assert list((extracted / "docs/results/tenset" / name).glob("*.csv"))
    manifest = json.loads((extracted / "SUBMISSION-MANIFEST.json").read_text())
    assert manifest["reviewed_tenset_experimental_data_included"]
    assert not manifest["original_experiment_data_included"]
