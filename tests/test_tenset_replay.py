"""Submission replay checks on committed experimental exports, not mock results."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from jev_compiler_eval.evaluation.tenset_replay import (
    TRUSTED_PROVENANCE_SHA256,
    replay_tenset_results,
)

PROJECT = Path(__file__).resolve().parents[1]
PUBLICATION = PROJECT / "docs/results/tenset/context-ablation"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copy_publication(tmp_path):
    destination = tmp_path / "publication"
    shutil.copytree(PUBLICATION, destination)
    return destination


def trust_explicit_fixture(publication):
    """Re-sign a deliberately changed test profile to reach semantic checks.

    Production CLI has no equivalent trust override. Unmodified real publication
    tests use the independently pinned provenance hash.
    """
    path = publication / "provenance.json"
    provenance = json.loads(path.read_text())
    for name in provenance["published_files_sha256"]:
        provenance["published_files_sha256"][name] = hashlib.sha256(
            (publication / name).read_bytes()
        ).hexdigest()
    path.write_text(json.dumps(provenance))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_committed_experiment_replays_all_aggregates(tmp_path):
    output = tmp_path / "replay"
    result = replay_tenset_results(PUBLICATION, output, create_plots=False)
    assert result["status"] == "verified_aggregate_replay"
    assert (result["decisions"], result["runs"], result["variants"]) == (2601, 24, 8)
    assert result["api_requests_made"] == 0
    assert result["source_publication_provenance_sha256"] == TRUSTED_PROVENANCE_SHA256
    assert result["reported_input_cost_estimate"][
        "known_successful_input_cost_usd"
    ] == pytest.approx(5.03668935)
    assert result["filter_diagnostics"]["small"]["retained_optimum_workloads"] == 22
    assert result["filter_diagnostics"]["full"]["retained_optimum_workloads"] == 1
    assert result["filter_diagnostics"]["full"][
        "weighted_network_filter_oracle_ceiling"
    ] == pytest.approx(0.713743530770859)
    variants = {
        (row["phase"], row["variant"]): row for row in read_csv(output / "variants.csv")
    }
    full = variants["full", "a5"]
    assert float(full["paper_network_top_1_score_mean"]) == pytest.approx(
        0.113422442245583
    )
    assert float(full["paper_network_top_1_score_std"]) == pytest.approx(
        0.007754916282630466
    )
    assert float(full["paper_network_top_5_score_mean"]) == pytest.approx(
        0.34315451166946404
    )
    assert float(full["paper_network_top_5_score_std"]) == pytest.approx(
        0.02479742890695072
    )
    assert float(full["top_1_score_mean"]) != float(
        full["paper_network_top_1_score_mean"]
    )
    assert float(variants["small", "a0"]["top_5_score_mean"]) == pytest.approx(
        0.5185791227198036
    )
    assert float(variants["small", "a0"]["endpoint_top_5_score_mean"]) == pytest.approx(
        0.6292787040873411
    )
    assert len(read_csv(output / "paired.csv")) == 88
    assert "aggregate replay" in (output / "README.md").read_text()
    assert "reported_live_input_tokens" in read_csv(output / "runs.csv")[0]
    assert "provenance.json" in result["verified_source_files_sha256"]


@pytest.mark.parametrize(
    "target", ("per_workload.csv", "protocol.json", "provenance.json")
)
def test_changed_frozen_data_is_rejected_before_writing_outputs(tmp_path, target):
    publication = copy_publication(tmp_path)
    path = publication / target
    path.write_bytes(path.read_bytes() + b"\n")
    output = tmp_path / "replay"
    with pytest.raises(ValueError, match="SHA-256"):
        replay_tenset_results(publication, output, create_plots=False)
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation",
    (
        "missing",
        "duplicate",
        "weight",
        "candidate_count",
        "prefix_endpoint",
        "filtered_pairwise",
    ),
)
def test_explicit_test_profiles_still_require_valid_real_decision_inventory(
    tmp_path, mutation
):
    publication = copy_publication(tmp_path)
    path = publication / "per_workload.csv"
    rows = read_csv(path)
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "weight":
        rows[0]["task_weight"] = "999"
    elif mutation == "candidate_count":
        rows[0]["candidate_count"] = "1"
    elif mutation == "prefix_endpoint":
        rows[0]["top_5_score"] = "1"
    else:
        rows[0]["pairwise_accuracy"] = "1"
    write_csv(path, rows)
    trusted = trust_explicit_fixture(publication)
    output = tmp_path / "replay"
    with pytest.raises(ValueError):
        replay_tenset_results(
            publication, output, create_plots=False, trusted_provenance_sha256=trusted
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("table", "field"),
    (
        ("runs.csv", "paper_network_top_1_score"),
        ("variants.csv", "top_1_score_std"),
        ("paired.csv", "mean_right_minus_left"),
    ),
)
def test_recomputed_results_must_match_the_published_aggregate_values(
    tmp_path, table, field
):
    publication = copy_publication(tmp_path)
    rows = read_csv(publication / table)
    rows[0][field] = "0.123456"
    write_csv(publication / table, rows)
    trusted = trust_explicit_fixture(publication)
    with pytest.raises(ValueError, match="differs from publication"):
        replay_tenset_results(
            publication,
            tmp_path / "replay",
            create_plots=False,
            trusted_provenance_sha256=trusted,
        )
    assert not (tmp_path / "replay").exists()


def test_live_usage_metadata_is_not_silently_treated_as_recomputed_data(tmp_path):
    publication = copy_publication(tmp_path)
    rows = read_csv(publication / "runs.csv")
    rows[0]["live_input_tokens"] = str(int(rows[0]["live_input_tokens"]) + 1)
    write_csv(publication / "runs.csv", rows)
    trusted = trust_explicit_fixture(publication)
    with pytest.raises(ValueError, match="usage does not reconcile"):
        replay_tenset_results(
            publication,
            tmp_path / "replay",
            create_plots=False,
            trusted_provenance_sha256=trusted,
        )


def test_replay_refuses_source_overlap_and_accidental_output_overwrite(tmp_path):
    publication = copy_publication(tmp_path)
    for output in (publication, publication / "replay", tmp_path):
        with pytest.raises(ValueError, match="separate"):
            replay_tenset_results(
                publication, output, create_plots=False, overwrite=True
            )
    output = tmp_path / "replay"
    replay_tenset_results(publication, output, create_plots=False)
    before = (output / "variants.csv").read_bytes()
    with pytest.raises(FileExistsError):
        replay_tenset_results(publication, output, create_plots=False)
    replay_tenset_results(publication, output, create_plots=False, overwrite=True)
    assert (output / "variants.csv").read_bytes() == before


def test_cli_runs_from_an_extracted_snapshot_without_git_env_or_dataset(tmp_path):
    snapshot = tmp_path / "submitted-project"
    (snapshot / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT / "scripts/replay_tenset_results.py", snapshot / "scripts")
    shutil.copytree(PROJECT / "src", snapshot / "src")
    shutil.copytree(PUBLICATION, snapshot / "docs/results/tenset/context-ablation")
    # A broken local dotenv file must not be loaded by aggregate replay.
    (snapshot / ".env").write_text("TYPESAFE_API_KEY=must-never-be-used\n")
    env = {
        key: value for key, value in os.environ.items() if "API_KEY" not in key.upper()
    }
    env["PYTHONPATH"] = str(snapshot / "src")
    completed = subprocess.run(
        [sys.executable, "scripts/replay_tenset_results.py", "--no-plots"],
        cwd=snapshot,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(
        (snapshot / "results/tenset/replay/replay-summary.json").read_text()
    )
    assert result["api_requests_made"] == 0
    assert result["decisions"] == 2601
    assert not (snapshot / ".git").exists()
    assert not (snapshot / "data").exists()
    assert "No new Jev predictions" in completed.stdout
    assert "must-never-be-used" not in completed.stdout + completed.stderr


def test_replayed_real_results_render_both_comparison_figures(tmp_path):
    pytest.importorskip("matplotlib")
    output = tmp_path / "replay"
    result = replay_tenset_results(PUBLICATION, output, create_plots=True)
    for phase in ("small", "full"):
        assert (output / f"{phase}-comparison.png").stat().st_size > 1000
        svg = (output / f"{phase}-comparison.svg").read_text()
        assert "Random (one seeded draw)" in svg
    assert "full-comparison.svg" in result["output_files"]
