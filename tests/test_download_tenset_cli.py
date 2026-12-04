"""Download-only preparation uses no large network transfer in tests."""

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest


def cli():
    path = Path(__file__).resolve().parents[1] / "scripts/download_tenset.py"
    spec = importlib.util.spec_from_file_location("download_tenset_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_only_does_not_extract_or_require_a_platform(
    tmp_path, monkeypatch, capsys
):
    module = cli()
    archive = tmp_path / "cpu.zip"
    calls = []

    def download(destination):
        calls.append(destination)
        with ZipFile(archive, "w") as output:
            output.writestr("synthetic.txt", "synthetic CLI flow, not TenSet data")
        return archive

    def forbid(*args, **kwargs):
        raise AssertionError("download-only mode must not extract records")

    monkeypatch.setattr(module, "download_cpu_archive", download)
    monkeypatch.setattr(module, "extract_cpu_archive", forbid)
    monkeypatch.setattr("sys.argv", ["download_tenset.py", "--download-only"])
    module.main()
    assert len(calls) == 1
    assert str(archive.resolve()) in capsys.readouterr().out


def test_existing_archive_download_only_never_calls_network(tmp_path, monkeypatch):
    module = cli()
    archive = tmp_path / "cpu.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("synthetic.txt", "synthetic local archive")

    def forbid(*args, **kwargs):
        raise AssertionError("local archive must not be downloaded or extracted")

    monkeypatch.setattr(module, "download_cpu_archive", forbid)
    monkeypatch.setattr(module, "extract_cpu_archive", forbid)
    monkeypatch.setattr(
        "sys.argv", ["download_tenset.py", "--archive", str(archive), "--download-only"]
    )
    module.main()


def test_missing_local_archive_download_only_has_clear_error(tmp_path, monkeypatch):
    module = cli()
    monkeypatch.setattr(
        "sys.argv",
        [
            "download_tenset.py",
            "--archive",
            str(tmp_path / "missing.zip"),
            "--download-only",
        ],
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "contents", [b"<html>Download quota exceeded</html>", b"partial"]
)
def test_download_only_rejects_error_page_or_truncated_file(
    tmp_path, monkeypatch, contents
):
    module = cli()
    archive = tmp_path / "cpu.zip"
    archive.write_bytes(contents)
    monkeypatch.setattr(
        "sys.argv", ["download_tenset.py", "--archive", str(archive), "--download-only"]
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2


def test_download_only_honors_expected_checksum(tmp_path, monkeypatch):
    module = cli()
    archive = tmp_path / "cpu.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("synthetic.txt", "synthetic archive")
    monkeypatch.setattr(
        "sys.argv",
        [
            "download_tenset.py",
            "--archive",
            str(archive),
            "--download-only",
            "--sha256",
            "0" * 64,
        ],
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
