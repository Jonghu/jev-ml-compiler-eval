"""Repository-sized data chunks restore unchanged evidence without Git or SDKs."""

import copy
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import warnings
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest
import test_submission as submission_fixtures

from jev_compiler_eval.evaluation.submission import (
    ABLATION_DATA,
    PAPER_DATA,
    SMALL_DATA,
)
from jev_compiler_eval.tenset_repo_data import (
    export_tenset_repo_data,
    restore_tenset_data,
)

ROOT = Path(__file__).resolve().parents[1]
MAX_PART_BYTES = 40 * 1024 * 1024
project = submission_fixtures.project


def digest(value):
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def originals(project, tmp_path):
    submission_fixtures._originals(project)
    study_path = project / ABLATION_DATA / "study.json"
    study = json.loads(study_path.read_text())
    study["identity"] = "b" * 64
    study_path.write_text(json.dumps(study))
    reference = {
        "format": "tenset-context-ablation-compact-protocol-v1",
        "original_study_sha256": digest(study_path.read_bytes()),
        "original_frozen_study_identity": study["identity"],
        "phases": {
            "small": {"expected_sha256": digest((project / SMALL_DATA).read_bytes())},
            "full": {
                "expected_sha256": digest(
                    (project / PAPER_DATA / "index.json").read_bytes()
                )
            },
        },
    }
    reference_path = tmp_path / "synthetic-reference.json"
    reference_path.write_text(json.dumps(reference))
    return project, reference_path


def export(originals, directory, *, part_size_bytes=4096):
    source, reference = originals
    result = export_tenset_repo_data(
        source, directory, part_size_bytes=part_size_bytes, reference_protocol=reference
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    return result, manifest


def rewrite_payload(bundle, update):
    """Refresh transport hashes so tests reach inner ZIP/inventory validation."""
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assembled = b"".join(
        (bundle / row["path"]).read_bytes() for row in manifest["parts"]
    )
    with ZipFile(io.BytesIO(assembled)) as archive:
        members = [(copy.copy(info), archive.read(info)) for info in archive.infolist()]
    update(members, manifest)
    output = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(output, "w") as archive:
            for info, content in members:
                archive.writestr(info, content)
    data = output.getvalue()
    for row in manifest["parts"]:
        (bundle / row["path"]).unlink()
    size = manifest["part_size_bytes"]
    parts = []
    for number, offset in enumerate(range(0, len(data), size)):
        content = data[offset : offset + size]
        name = f"part-{number:05d}.bin"
        (bundle / name).write_bytes(content)
        parts.append({"path": name, "bytes": len(content), "sha256": digest(content)})
    manifest["archive"].update(bytes=len(data), sha256=digest(data))
    manifest["parts"] = parts
    manifest_path.write_text(json.dumps(manifest))


def test_roundtrip_relocates_parts_and_preserves_every_original_byte(
    originals, tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("data packaging must not call Git or another subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    source, _ = originals
    bundle = tmp_path / "data parts"
    result, manifest = export(originals, bundle)
    assert Path(result["bundle_dir"]) == bundle
    assert manifest["format"] == "jev-tenset-repo-data-v1"
    assert manifest["part_size_bytes"] == 4096
    assert len(manifest["parts"]) > 1
    assert all(0 < row["bytes"] <= 4096 for row in manifest["parts"])
    original = {
        row["path"]: (source / row["original_relative_path"]).read_bytes()
        for row in manifest["files"]
        if isinstance(row.get("original_relative_path"), str)
    }
    assert len(original) == manifest["original_files"] == result["original_files"]
    assert all(row["path"].startswith("local-data/") for row in manifest["files"])
    moved = tmp_path / "another computer" / "repository-data"
    moved.parent.mkdir()
    shutil.copytree(bundle, moved)
    shutil.rmtree(bundle)
    shutil.rmtree(source)
    restored = tmp_path / "restored local-data"
    report = restore_tenset_data(moved, restored)
    assert report["verified"] is True
    assert report["restored"] is True
    for relative, expected in original.items():
        destination = restored.joinpath(*Path(relative).parts[1:])
        assert destination.read_bytes() == expected
    assert (
        "/original/Mac/data" in (restored / PAPER_DATA / "preparation.json").read_text()
    )
    assert (restored / "README.md").is_file()


def test_verify_only_checks_bundle_without_publishing_output(originals, tmp_path):
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    destination = tmp_path / "not materialized"
    report = restore_tenset_data(bundle, destination, verify_only=True)
    assert report["verified"] is True
    assert report["restored"] is False
    assert not destination.exists()


def test_finder_metadata_at_bundle_root_does_not_block_verification_or_restore(
    originals, tmp_path
):
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    (bundle / ".DS_Store").write_bytes(b"Finder metadata, not an experiment payload")
    output = tmp_path / "restored"
    assert restore_tenset_data(bundle, output, verify_only=True)["verified"] is True
    assert not output.exists()
    assert restore_tenset_data(bundle, output)["restored"] is True
    assert (output / SMALL_DATA).is_file()
    assert not (output / ".DS_Store").exists()


@pytest.mark.parametrize("extra", ["finder-symlink", "unknown-file"])
def test_bundle_root_still_rejects_symlinked_finder_metadata_and_unknown_files(
    originals, tmp_path, extra
):
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    if extra == "finder-symlink":
        outside = tmp_path / "outside-metadata"
        outside.write_bytes(b"external data")
        (bundle / ".DS_Store").symlink_to(outside)
    else:
        (bundle / "unexpected.bin").write_bytes(b"unknown transport file")
    output = tmp_path / "restored"
    with pytest.raises(ValueError):
        restore_tenset_data(bundle, output, verify_only=True)
    assert not output.exists()


def test_existing_bundle_and_restore_destination_are_never_overwritten(
    originals, tmp_path
):
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    before = (bundle / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        export(originals, bundle)
    assert (bundle / "manifest.json").read_bytes() == before
    output = tmp_path / "existing-data"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_bytes(b"original destination")
    with pytest.raises(FileExistsError):
        restore_tenset_data(bundle, output)
    assert marker.read_bytes() == b"original destination"


@pytest.mark.parametrize("value", [0, -1, True, 1.5, MAX_PART_BYTES + 1])
def test_part_size_requires_a_positive_integer_within_github_safe_cap(
    originals, tmp_path, value
):
    bundle = tmp_path / "invalid-size"
    with pytest.raises(ValueError):
        export(originals, bundle, part_size_bytes=value)
    assert not bundle.exists()


@pytest.mark.parametrize("change", ["missing", "corrupt", "manifest-size", "part-path"])
def test_transport_tampering_fails_before_persistent_extraction(
    originals, tmp_path, change
):
    bundle = tmp_path / "bundle"
    _, manifest = export(originals, bundle)
    part = bundle / manifest["parts"][0]["path"]
    if change == "missing":
        part.unlink()
    elif change == "corrupt":
        payload = part.read_bytes()
        part.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    elif change == "manifest-size":
        manifest["parts"][0]["bytes"] += 1
        (bundle / "manifest.json").write_text(json.dumps(manifest))
    else:
        manifest["parts"][0]["path"] = "../outside.bin"
        (bundle / "manifest.json").write_text(json.dumps(manifest))
    destination = tmp_path / "restored"
    with pytest.raises((ValueError, FileNotFoundError)):
        restore_tenset_data(bundle, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "mode",
    ["payload-hash", "traversal", "symlink", "duplicate", "unknown", "finder-payload"],
)
def test_inner_zip_validation_is_enforced_after_outer_hashes_are_refreshed(
    originals, tmp_path, mode
):
    bundle = tmp_path / "bundle"
    export(originals, bundle)

    def mutate(members, manifest):
        info, payload = members[0]
        entry = next(row for row in manifest["files"] if row["path"] == info.filename)
        if mode == "payload-hash":
            members[0] = info, bytes([payload[0] ^ 1]) + payload[1:]
        elif mode == "traversal":
            info.filename = "local-data/../../escaped.txt"
            entry["path"] = info.filename
        elif mode == "symlink":
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            payload = b"/tmp/outside"
            entry.update(bytes=len(payload), sha256=digest(payload))
            members[0] = info, payload
        elif mode == "duplicate":
            members.append((copy.copy(info), payload))
        elif mode == "finder-payload":
            name = "local-data/.DS_Store"
            content = b"Finder data must never be an experiment payload"
            members.append((ZipInfo(name), content))
            manifest["files"].append(
                {
                    "path": name,
                    "bytes": len(content),
                    "sha256": digest(content),
                    "kind": "unchanged_local_original",
                    "original_relative_path": ".DS_Store",
                }
            )
            manifest["original_files"] += 1
        else:
            members.append((ZipInfo("local-data/unexpected.json"), b"{}"))

    rewrite_payload(bundle, mutate)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError):
        restore_tenset_data(bundle, destination)
    assert not destination.exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_export_scans_raw_caches_for_credentials_without_echoing_secret(
    originals, tmp_path
):
    source, _ = originals
    cache = next((source / ABLATION_DATA / "jev-cache").rglob("*.json"))
    cache.write_text(
        json.dumps({"nested": {"Authorization": "never-print-this-value"}})
    )
    bundle = tmp_path / "bundle"
    with pytest.raises(ValueError, match="credential") as error:
        export(originals, bundle)
    assert "never-print-this-value" not in str(error.value)
    assert not bundle.exists()


def test_export_requires_the_exact_reference_anchors(originals, tmp_path):
    _, reference_path = originals
    reference = json.loads(reference_path.read_text())
    reference["phases"]["small"]["expected_sha256"] = "0" * 64
    reference_path.write_text(json.dumps(reference))
    bundle = tmp_path / "bundle"
    with pytest.raises(ValueError):
        export(originals, bundle)
    assert not bundle.exists()


@pytest.mark.parametrize("member_name", ["shards/task.json", "preparation.json"])
def test_prepared_index_checksums_survive_refreshed_transport_manifest(
    originals, tmp_path, member_name
):
    source, reference_path = originals
    index_path = source / PAPER_DATA / "index.json"
    index = json.loads(index_path.read_text())
    index["shards"][0]["sha256"] = digest(
        (source / PAPER_DATA / "shards/task.json").read_bytes()
    )
    index["provenance"] = {
        "preparation_sha256": digest(
            (source / PAPER_DATA / "preparation.json").read_bytes()
        )
    }
    index_path.write_text(json.dumps(index))
    reference = json.loads(reference_path.read_text())
    reference["phases"]["full"]["expected_sha256"] = digest(index_path.read_bytes())
    reference_path.write_text(json.dumps(reference))
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    relative = "local-data/" + (PAPER_DATA / member_name).as_posix()

    def mutate(members, manifest):
        for position, (info, content) in enumerate(members):
            if info.filename == relative:
                changed = content + b"\n"
                members[position] = info, changed
                entry = next(
                    row for row in manifest["files"] if row["path"] == relative
                )
                entry.update(bytes=len(changed), sha256=digest(changed))

    rewrite_payload(bundle, mutate)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="prepared paper.*checksum"):
        restore_tenset_data(bundle, destination)
    assert not destination.exists()


def test_restore_does_not_call_an_empty_prediction_file_a_complete_run(
    originals, tmp_path
):
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    relative = (
        "local-data/"
        + (ABLATION_DATA / "runs/small/a0/rep1/predictions.jsonl").as_posix()
    )

    def mutate(members, manifest):
        for position, (info, _) in enumerate(members):
            if info.filename == relative:
                members[position] = info, b""
                entry = next(
                    row for row in manifest["files"] if row["path"] == relative
                )
                entry.update(bytes=0, sha256=digest(b""))

    rewrite_payload(bundle, mutate)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="prediction workload inventory is incomplete"):
        restore_tenset_data(bundle, destination)
    assert not destination.exists()


def test_lfs_pointer_is_not_accepted_as_an_ordinary_binary_part(originals, tmp_path):
    bundle = tmp_path / "bundle"
    _, manifest = export(originals, bundle)
    first = manifest["parts"][0]
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64
    content = pointer.ljust(first["bytes"], b"\n")
    (bundle / first["path"]).write_bytes(content)
    first["sha256"] = digest(content)
    assembled = b"".join(
        (bundle / row["path"]).read_bytes() for row in manifest["parts"]
    )
    manifest["archive"]["sha256"] = digest(assembled)
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="Git LFS pointer"):
        restore_tenset_data(bundle, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "missing",
    [SMALL_DATA, PAPER_DATA / "shards/task.json", ABLATION_DATA / "config.json"],
)
def test_incomplete_originals_cannot_be_exported_as_a_complete_data_bundle(
    originals, tmp_path, missing
):
    source, _ = originals
    (source / missing).unlink()
    bundle = tmp_path / "bundle"
    with pytest.raises(FileNotFoundError):
        export(originals, bundle)
    assert not bundle.exists()


def test_restore_cli_works_in_isolated_stdlib_python_without_git_or_dependencies(
    originals, tmp_path
):
    bundle = tmp_path / "bundle"
    export(originals, bundle)
    output = tmp_path / "stdlib-restored"
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {"TYPESAFE_API_KEY", "JEV_API_KEY", "OPENAI_API_KEY", "PYTHONPATH"}
    }
    environment["PATH"] = ""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(ROOT / "scripts/restore_tenset_data.py"),
            "--bundle-dir",
            str(bundle),
            "--output-dir",
            str(output),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (output / SMALL_DATA).is_file()
    assert (output / ABLATION_DATA / "study.json").is_file()
