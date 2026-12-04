import csv
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from jev_compiler_eval.evaluation import run_experiment
from jev_compiler_eval.models import BaseDecisionModel, register_model
from jev_compiler_eval.types import Candidate, DecisionResult, Workload

PROJECT_ROOT = Path(__file__).parent.parent
MOCK_DATASET_PATH = PROJECT_ROOT / "examples" / "mock_dataset.json"


class ClosingTestModel(BaseDecisionModel):
    closed = False

    @property
    def model_type(self) -> str:
        return "closing-test-model"

    def validate_config(self) -> None:
        pass

    def rank(
        self,
        workload: Workload,
        candidates: Sequence[Candidate],
    ) -> DecisionResult:
        return DecisionResult(
            ranked_candidate_ids=tuple(
                candidate.candidate_id for candidate in candidates
            ),
            decision_latency_ms=0.0,
        )

    def close(self) -> None:
        self.__class__.closed = True


class FailingClosingTestModel(ClosingTestModel):
    @property
    def model_type(self) -> str:
        return "failing-closing-test-model"

    def rank(
        self,
        workload: Workload,
        candidates: Sequence[Candidate],
    ) -> DecisionResult:
        raise RuntimeError("test model failure")


register_model("closing-test-model", ClosingTestModel)
register_model("failing-closing-test-model", FailingClosingTestModel)


def experiment_yaml(
    output_dir: Path,
    *,
    dataset_type: str = "mock",
    model_type: str = "random",
    metric: str = "runtime_regret",
    strategy: str = "all",
    fail_fast: bool = True,
) -> str:
    return f"""
schema_version: 1
experiment:
  name: test-experiment
  seed: 42
  output_dir: {output_dir}
dataset:
  type: {dataset_type}
  config:
    path: {MOCK_DATASET_PATH}
candidate_selection:
  strategy: {strategy}
models:
  - id: random-42
    type: {model_type}
    config:
      seed: 42
  - id: random-7
    type: {model_type}
    config:
      seed: 7
metrics:
  - {metric}
  - top_1_accuracy
execution:
  fail_fast: {str(fail_fast).lower()}
"""


def write_experiment(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_runs_multiple_models_and_writes_result_bundle(tmp_path: Path) -> None:
    output_dir = tmp_path / "results"
    config_path = write_experiment(tmp_path, experiment_yaml(output_dir))

    result = run_experiment(config_path)

    assert result.output_dir == output_dir
    assert tuple(summary.model_id for summary in result.summaries) == (
        "random-42",
        "random-7",
    )
    assert {path.name for path in output_dir.iterdir()} == {
        "experiment.yaml",
        "manifest.json",
        "predictions.jsonl",
        "metrics.json",
        "summary.csv",
    }

    predictions = [
        json.loads(line)
        for line in (output_dir / "predictions.jsonl").read_text().splitlines()
    ]
    assert len(predictions) == 4
    first_model_candidates = [
        prediction["candidate_ids"]
        for prediction in predictions
        if prediction["model_id"] == "random-42"
    ]
    second_model_candidates = [
        prediction["candidate_ids"]
        for prediction in predictions
        if prediction["model_id"] == "random-7"
    ]
    assert first_model_candidates == second_model_candidates

    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["experiment_name"] == "test-experiment"
    assert manifest["model_ids"] == ["random-42", "random-7"]
    commit = manifest["git_commit"]
    assert commit is None or (
        len(commit) == 40 and all(value in "0123456789abcdef" for value in commit)
    )

    with (output_dir / "summary.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert rows[0]["workloads"] == "2"


def test_refuses_to_overwrite_existing_results(tmp_path: Path) -> None:
    output_dir = tmp_path / "results"
    output_dir.mkdir()
    marker = output_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    config_path = write_experiment(tmp_path, experiment_yaml(output_dir))

    with pytest.raises(FileExistsError, match="output directory .* is not empty"):
        run_experiment(config_path)

    assert marker.read_text(encoding="utf-8") == "keep"


def test_random_evaluation_works_without_git_executable(tmp_path, monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("Git is not installed on the grading machine")

    monkeypatch.setattr(
        "jev_compiler_eval.evaluation.runner.subprocess.run", missing_git
    )
    output = tmp_path / "results"
    config = write_experiment(tmp_path, experiment_yaml(output))
    result = run_experiment(config)
    assert len(result.summaries) == 2
    assert json.loads((output / "manifest.json").read_text())["git_commit"] is None


def test_runner_closes_model_after_evaluation(tmp_path: Path) -> None:
    ClosingTestModel.closed = False
    output_dir = tmp_path / "results"
    config_path = write_experiment(
        tmp_path,
        experiment_yaml(output_dir, model_type="closing-test-model"),
    )

    run_experiment(config_path)

    assert ClosingTestModel.closed is True


def test_runner_closes_model_after_evaluation_failure(tmp_path: Path) -> None:
    FailingClosingTestModel.closed = False
    output_dir = tmp_path / "results"
    config_path = write_experiment(
        tmp_path,
        experiment_yaml(output_dir, model_type="failing-closing-test-model"),
    )

    with pytest.raises(RuntimeError, match="test model failure"):
        run_experiment(config_path)

    assert FailingClosingTestModel.closed is True
    assert not output_dir.exists()


def test_shared_model_pool_is_reused_and_closed_by_its_owner(tmp_path: Path) -> None:
    ClosingTestModel.closed = False
    pool = {
        "random-42": ClosingTestModel({"seed": 42}),
        "random-7": ClosingTestModel({"seed": 7}),
    }
    for name in ("first", "second"):
        config_path = write_experiment(
            tmp_path,
            experiment_yaml(tmp_path / name, model_type="closing-test-model"),
        )
        result = run_experiment(config_path, model_pool=pool)
        assert len(result.summaries) == 2
        assert ClosingTestModel.closed is False
    for model in pool.values():
        model.close()
    assert ClosingTestModel.closed is True


def test_shared_model_pool_rejects_mismatched_identity_or_config(
    tmp_path: Path,
) -> None:
    config_path = write_experiment(
        tmp_path,
        experiment_yaml(tmp_path / "results", model_type="closing-test-model"),
    )
    with pytest.raises(ValueError, match="model pool.*model IDs"):
        run_experiment(config_path, model_pool={})
    pool = {
        "random-42": ClosingTestModel({"seed": 999}),
        "random-7": ClosingTestModel({"seed": 7}),
    }
    with pytest.raises(ValueError, match="model instance.*settings"):
        run_experiment(config_path, model_pool=pool)
    assert not (tmp_path / "results").exists()


def test_rejects_fail_fast_false(tmp_path: Path) -> None:
    output_dir = tmp_path / "results"
    config_path = write_experiment(
        tmp_path,
        experiment_yaml(output_dir, fail_fast=False),
    )

    with pytest.raises(ValueError, match="fail_fast=false is not supported"):
        run_experiment(config_path)


@pytest.mark.parametrize(
    ("override", "value", "message"),
    [
        ("dataset_type", "missing", 'unknown dataset type "missing"'),
        ("model_type", "missing", 'unknown model type "missing"'),
        ("metric", "missing", 'unknown metric "missing"'),
        (
            "strategy",
            "random_sample",
            "only candidate_selection.strategy=all is currently supported",
        ),
    ],
)
def test_rejects_unsupported_implementations_and_settings(
    tmp_path: Path,
    override: str,
    value: str,
    message: str,
) -> None:
    output_dir = tmp_path / "results"
    config_path = write_experiment(
        tmp_path,
        experiment_yaml(output_dir, **{override: value}),  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match=message):
        run_experiment(config_path)
