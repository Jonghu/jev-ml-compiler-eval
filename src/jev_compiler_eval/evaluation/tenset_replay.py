"""Replay aggregates of the committed real TenSet experiment without inference.

Inputs are published per-workload metric exports, not raw timings, rankings or
API responses. Recomputed aggregates are checked against the frozen publication;
reported usage and Random references remain explicitly identified as inputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from statistics import mean, median, stdev

from jev_compiler_eval.evaluation.tenset_ablation_analysis import (
    METRICS,
    _baseline_aggregates,
    _paired,
    _plot,
)

DEFAULT_PUBLICATION = Path("docs/results/tenset/context-ablation")
DEFAULT_OUTPUT = Path("results/tenset/replay")
TRUSTED_PROVENANCE_SHA256 = (
    "4959e5301f32652476c0b8f41879fa39fcd076d58fc3a1b7b9dd68658eb66d84"
)
ABS_TOL = 1e-12
REL_TOL = 1e-12
ROW_METRICS = tuple(
    metric
    for metric in METRICS
    if not metric.startswith(("paper_network_", "pilot_network_"))
)
USAGE_FIELDS = (
    "live_requests",
    "cached_requests",
    "live_input_tokens",
    "cached_input_tokens",
    "live_output_tokens",
    "cached_output_tokens",
    "unknown_input_usage_requests",
)
API_LATENCIES = (
    "mean_live_api_latency_ms",
    "median_live_api_latency_ms",
    "max_live_api_latency_ms",
)
REQUIRED_FILES = (
    "protocol.json",
    "per_workload.csv",
    "runs.csv",
    "variants.csv",
    "paired.csv",
    "baselines.csv",
    "baseline-aggregates.csv",
    "random-reference.csv",
    "summary.json",
)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path.name}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _publication_files(root: Path, trusted_hash: str) -> tuple[dict, dict[str, str]]:
    provenance_path = root / "provenance.json"
    if not re.fullmatch(r"[0-9a-f]{64}", trusted_hash):
        raise ValueError("a trusted provenance SHA-256 must be supplied explicitly")
    if provenance_path.is_symlink() or _sha(provenance_path) != trusted_hash:
        raise ValueError(
            "publication provenance SHA-256 does not match the trusted release"
        )
    provenance = _read_json(provenance_path)
    hashes = provenance.get("published_files_sha256")
    if not isinstance(hashes, dict) or set(REQUIRED_FILES) - set(hashes):
        raise ValueError("publication manifest omits required real experimental data")
    for name, digest in hashes.items():
        relative = PurePosixPath(name)
        if (
            not isinstance(name, str)
            or not name
            or relative.is_absolute()
            or ".." in relative.parts
            or "\\" in name
            or ":" in name
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("unsafe publication hash entry")
        path = root.joinpath(*relative.parts)
        if (
            not path.is_file()
            or not path.resolve().is_relative_to(root)
            or any(
                root.joinpath(*relative.parts[:index]).is_symlink()
                for index in range(1, len(relative.parts) + 1)
            )
            or _sha(path) != digest
        ):
            raise ValueError(f"publication file SHA-256 mismatch: {name}")
    return provenance, {"provenance.json": trusted_hash, **hashes}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"CSV headers must be nonempty and unique: {path.name}")
        rows = list(reader)
    if not rows or any(
        None in row or any(value is None for value in row.values()) for row in rows
    ):
        raise ValueError(f"CSV rows must match their complete header: {path.name}")
    return rows


def _number(
    value: object, name: str, *, positive: bool = False, signed: bool = False
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result) or (
        result <= 0 if positive else not signed and result < 0
    ):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )
    return result


def _integer(value: object, name: str, *, positive: bool = False) -> int:
    result = _number(value, name, positive=positive)
    if not result.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(result)


def _close(actual: float, expected: float, name: str) -> None:
    if not math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL):
        raise ValueError(f"replayed value differs from publication: {name}")


def _inventory(protocol: Mapping) -> tuple[dict, int]:
    if protocol.get("format") != "tenset-context-ablation-compact-protocol-v1":
        raise ValueError("unsupported compact TenSet replay protocol")
    repeats = _integer(protocol.get("repeats"), "repeat count", positive=True)
    result = {}
    for phase, settings in protocol.get("phases", {}).items():
        cases = settings.get("cases", [])
        identifiers = [case.get("workload_id") for case in cases]
        variants = settings.get("variants", [])
        if (
            not isinstance(phase, str)
            or not phase
            or not cases
            or any(not isinstance(value, str) or not value for value in identifiers)
            or len(identifiers) != len(set(identifiers))
            or not variants
            or len(variants) != len(set(variants))
            or _integer(settings.get("workloads"), "workload count", positive=True)
            != len(cases)
        ):
            raise ValueError("compact protocol has an invalid workload inventory")
        for case in cases:
            _integer(case.get("candidate_count"), "candidate count", positive=True)
            _integer(case.get("task_weight"), "task weight", positive=True)
            if "paper_normalizer_ms" in case:
                _number(case["paper_normalizer_ms"], "paper normalizer", positive=True)
        result[phase] = {"variants": variants, "cases": dict(zip(identifiers, cases))}
    if not result:
        raise ValueError("compact protocol has no completed experiment phases")
    return result, repeats


def _workloads(
    raw_rows: Sequence[Mapping], inventory: Mapping, repeats: int
) -> list[dict]:
    rows, observed = [], set()
    for raw in raw_rows:
        phase, variant, workload = (
            raw.get(key) for key in ("phase", "variant", "workload_id")
        )
        if (
            phase not in inventory
            or variant not in inventory[phase]["variants"]
            or workload not in inventory[phase]["cases"]
        ):
            raise ValueError("exported decision is absent from the frozen inventory")
        repeat = _integer(raw.get("repeat"), "repeat", positive=True)
        key = phase, variant, repeat, workload
        if key in observed:
            raise ValueError("duplicate exported decision")
        observed.add(key)
        case = inventory[phase]["cases"][workload]
        count = _integer(raw.get("candidate_count"), "candidate_count", positive=True)
        shown = _integer(raw.get("shown_count"), "shown_count", positive=True)
        expected_shown = (
            case.get("a5_shown_count") if variant == "a5" else case["candidate_count"]
        )
        weight = _integer(raw.get("task_weight"), "task_weight", positive=True)
        if (
            count != case["candidate_count"]
            or shown != expected_shown
            or weight != case["task_weight"]
        ):
            raise ValueError(
                "exported counts or task weight disagree with the frozen inventory"
            )
        if (
            not isinstance(raw.get("selected_candidate_id"), str)
            or not raw["selected_candidate_id"]
        ):
            raise ValueError("a saved first-choice ID is required for repeat agreement")
        metrics = {
            metric: _number(raw[metric], metric)
            for metric in ROW_METRICS
            if raw.get(metric, "") != ""
        }
        required = set(ROW_METRICS) - {
            "pairwise_accuracy",
            "pairwise_accuracy_tie_aware",
        }
        if required - set(metrics):
            raise ValueError("exported decision omits a required metric")
        for name, value in metrics.items():
            if ("score" in name or "accuracy" in name) and value > 1 + ABS_TOL:
                raise ValueError("performance scores and accuracy must be in [0,1]")
        if min(metrics["top_1_score"], metrics["endpoint_top_5_score"]) <= 0:
            raise ValueError("replayed performance scores must be positive")
        _close(
            metrics["top_1_score"], metrics["endpoint_top_1_score"], "Top-1 identity"
        )
        _close(metrics["top_1_error"], metrics["runtime_regret"], "regret identity")
        _close(
            metrics["runtime_regret"],
            1 / metrics["top_1_score"] - 1,
            "Top-1 reciprocal",
        )
        _close(
            metrics["top_5_error"],
            1 / metrics["endpoint_top_5_score"] - 1,
            "Top-5 endpoint error",
        )
        if not (
            metrics["top_1_score"] - ABS_TOL
            <= metrics["top_5_score"]
            <= metrics["endpoint_top_5_score"] + ABS_TOL
        ):
            raise ValueError(
                "prefix Top-5 and endpoint Top-5 definitions are inconsistent"
            )
        if count > shown and any(key.startswith("pairwise") for key in metrics):
            raise ValueError(
                "filtered tails cannot claim full-ranking pairwise quality"
            )
        rows.append(
            {
                "phase": phase,
                "variant": variant,
                "repeat": repeat,
                "workload_id": workload,
                "task_weight": weight,
                "candidate_count": count,
                "shown_count": shown,
                "selected_candidate_id": raw["selected_candidate_id"],
                "decision_latency_ms": _number(
                    raw.get("decision_latency_ms"), "decision latency"
                ),
                "metrics": metrics,
            }
        )
    expected = {
        (phase, variant, repeat, workload)
        for phase, settings in inventory.items()
        for variant in settings["variants"]
        for repeat in range(1, repeats + 1)
        for workload in settings["cases"]
    }
    if observed != expected:
        raise ValueError(
            "exported decisions do not cover the complete frozen inventory"
        )
    return rows


def _run_aggregates(rows: Sequence[dict], inventory: Mapping) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"], row["variant"], row["repeat"]].append(row)
    result = []
    for (phase, variant, repeat), members in sorted(groups.items()):
        run = {
            "phase": phase,
            "variant": variant,
            "repeat": repeat,
            "workloads": len(members),
            "mean_decision_latency_ms": mean(
                row["decision_latency_ms"] for row in members
            ),
            "median_decision_latency_ms": median(
                row["decision_latency_ms"] for row in members
            ),
        }
        for metric in ROW_METRICS:
            if all(metric in row["metrics"] for row in members):
                run[metric] = mean(row["metrics"][metric] for row in members)
        cases = inventory[phase]["cases"]
        if all("paper_normalizer_ms" in cases[row["workload_id"]] for row in members):
            numerator = sum(
                case["task_weight"] * case["paper_normalizer_ms"]
                for case in cases.values()
            )
            for k in (1, 5):
                denominator = sum(
                    cases[row["workload_id"]]["task_weight"]
                    * cases[row["workload_id"]]["paper_normalizer_ms"]
                    / row["metrics"][f"endpoint_top_{k}_score"]
                    for row in members
                )
                run[f"paper_network_top_{k}_score"] = numerator / denominator
            run.update(
                runtime_basis="paper_f32_recovered_throughput_floor",
                complete_network_coverage=True,
                network_task_weight=sum(case["task_weight"] for case in cases.values()),
            )
        result.append(run)
    return result


def _compare_table(
    actual: Sequence[Mapping],
    published: Sequence[Mapping],
    keys: Sequence[str],
    name: str,
) -> int:
    def key(row):
        return tuple(str(row[field]) for field in keys)

    expected = {key(row): row for row in published}
    if len(expected) != len(published) or {key(row) for row in actual} != set(expected):
        raise ValueError(f"replayed {name} inventory differs from publication")
    checks = 0
    for row in actual:
        reference = expected[key(row)]
        for field, value in row.items():
            if field in keys:
                continue
            if field not in reference or reference[field] == "":
                raise ValueError(f"published {name} omits {field}")
            if isinstance(value, bool):
                if str(value) != reference[field]:
                    raise ValueError(f"published {name} disagrees on {field}")
            elif isinstance(value, (int, float)):
                _close(
                    value,
                    _number(reference[field], field, signed=True),
                    f"{name}.{field}",
                )
            elif str(value) != reference[field]:
                raise ValueError(f"published {name} disagrees on {field}")
            checks += 1
    return checks


def _variant_aggregates(rows: Sequence[dict], runs: Sequence[dict]) -> list[dict]:
    groups = defaultdict(list)
    for run in runs:
        groups[run["phase"], run["variant"]].append(run)
    output = []
    for (phase, variant), members in sorted(groups.items()):
        choices = defaultdict(set)
        for row in rows:
            if (row["phase"], row["variant"]) == (phase, variant):
                choices[row["workload_id"]].add(row["selected_candidate_id"])
        result = {
            "phase": phase,
            "variant": variant,
            "repeats": len(members),
            "workloads": len(choices),
            "same_pick_share": mean(len(values) == 1 for values in choices.values()),
        }
        for metric in (*METRICS, "median_decision_latency_ms", *API_LATENCIES[:2]):
            if all(metric in run for run in members):
                values = [run[metric] for run in members]
                result[f"{metric}_mean"] = mean(values)
                result[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0
        output.append(result)
    return output


def _reported_run_metadata(runs: list[dict], raw: Sequence[Mapping]) -> dict:
    reported = {(row["phase"], row["variant"], int(row["repeat"])): row for row in raw}
    usage = dict.fromkeys(USAGE_FIELDS, 0)
    for run in runs:
        source = reported[run["phase"], run["variant"], run["repeat"]]
        requests = 0
        for field in USAGE_FIELDS:
            value = _integer(source.get(field), field)
            usage[field] += value
            run[f"reported_{field}"] = value
            if field in {"live_requests", "cached_requests"}:
                requests += value
        if requests != run["workloads"]:
            raise ValueError(
                "reported request count differs from one-question decision count"
            )
        for field in API_LATENCIES:
            if source.get(field, "") != "":
                run[field] = _number(source[field], field)
    return usage


def _baselines(raw: Sequence[Mapping], inventory: Mapping) -> list[dict]:
    rows, observed = [], set()
    expected = {
        (phase, variant, workload, baseline)
        for phase, settings in inventory.items()
        for variant in settings["variants"]
        for workload in settings["cases"]
        for baseline in ("uniform_random", "filter_plus_uniform_random")
    }
    identifiers = {"phase", "variant", "workload_id", "baseline"}
    for row in raw:
        key = tuple(
            row[field] for field in ("phase", "variant", "workload_id", "baseline")
        )
        if key in observed or key not in expected:
            raise ValueError(
                "baseline inventory is duplicated or differs from protocol"
            )
        observed.add(key)
        parsed = {
            key: value if key in identifiers else _number(value, key)
            for key, value in row.items()
        }
        case = inventory[row["phase"]]["cases"][row["workload_id"]]
        shown = case["candidate_count"]
        if row["variant"] == "a5" and row["baseline"] == "filter_plus_uniform_random":
            shown = case["a5_shown_count"]
        if (
            parsed["original_candidates"] != case["candidate_count"]
            or parsed["shown_candidates"] != shown
        ):
            raise ValueError("baseline candidate counts disagree with protocol")
        rows.append(parsed)
    if observed != expected:
        raise ValueError("baseline inventory is incomplete")
    return rows


def _filter_diagnostics(baselines: Sequence[Mapping], inventory: Mapping) -> dict:
    result = {}
    for phase, settings in inventory.items():
        rows = [
            row
            for row in baselines
            if row["phase"] == phase
            and row["variant"] == "a5"
            and row["baseline"] == "filter_plus_uniform_random"
        ]
        if not rows:
            continue
        values = {
            "workloads": len(rows),
            "retained_optimum_workloads": sum(
                _integer(row["retained_optimum"], "retained optimum") for row in rows
            ),
            "macro_filter_oracle_top_1_score": mean(
                row["oracle_top_1_score"] for row in rows
            ),
        }
        cases = settings["cases"]
        if all("paper_normalizer_ms" in case for case in cases.values()):
            numerator = sum(
                case["task_weight"] * case["paper_normalizer_ms"]
                for case in cases.values()
            )
            denominator = sum(
                cases[row["workload_id"]]["task_weight"]
                * cases[row["workload_id"]]["paper_normalizer_ms"]
                / row["oracle_top_1_score"]
                for row in rows
            )
            values["weighted_network_filter_oracle_ceiling"] = numerator / denominator
        result[phase] = values
    return result


def _random_reference(
    raw: Sequence[Mapping], inventory: Mapping, seed: int
) -> list[dict]:
    output = []
    if {row["phase"] for row in raw} != set(inventory) or len(raw) != len(inventory):
        raise ValueError("reported Random reference does not cover both phases once")
    for row in raw:
        if row["variant"] != f"random-{seed}" or _integer(
            row["workloads"], "Random workloads"
        ) != len(inventory[row["phase"]]["cases"]):
            raise ValueError("reported Random reference disagrees with protocol")
        output.append(
            {
                key: value
                if key
                in {"phase", "variant", "runtime_basis", "complete_network_coverage"}
                else _number(value, key)
                for key, value in row.items()
                if value != ""
            }
        )
    return output


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def replay_tenset_results(
    publication_dir: Path | str = DEFAULT_PUBLICATION,
    output_dir: Path | str = DEFAULT_OUTPUT,
    *,
    create_plots: bool = True,
    overwrite: bool = False,
    trusted_provenance_sha256: str = TRUSTED_PROVENANCE_SHA256,
) -> dict:
    """Recompute published aggregates, never new Jev predictions or raw timings.

    The trusted-hash override supports explicitly pinned research fixtures; the
    command line deliberately offers no switch to silently trust changed data.
    """
    publication, output = Path(publication_dir).resolve(), Path(output_dir).resolve()
    if output.is_relative_to(publication) or publication.is_relative_to(output):
        raise ValueError("replay output must be separate from the publication tree")
    if output.exists() and (
        not output.is_dir() or (any(output.iterdir()) and not overwrite)
    ):
        raise FileExistsError("replay output is nonempty; use overwrite explicitly")
    provenance, hashes = _publication_files(publication, trusted_provenance_sha256)
    protocol = _read_json(publication / "protocol.json")
    inventory, repeats = _inventory(protocol)
    rows = _workloads(_csv(publication / "per_workload.csv"), inventory, repeats)
    runs = _run_aggregates(rows, inventory)
    run_keys = ("phase", "variant", "repeat")
    checks = {
        "run_aggregate_values": _compare_table(
            runs, _csv(publication / "runs.csv"), run_keys, "runs"
        )
    }
    usage = _reported_run_metadata(runs, _csv(publication / "runs.csv"))
    variants = _variant_aggregates(rows, runs)
    checks["variant_aggregate_values"] = _compare_table(
        variants, _csv(publication / "variants.csv"), ("phase", "variant"), "variants"
    )
    paired = _paired(rows)
    checks["paired_comparison_values"] = _compare_table(
        paired,
        _csv(publication / "paired.csv"),
        ("phase", "left", "right", "metric"),
        "paired comparisons",
    )
    baseline_rows = _baselines(_csv(publication / "baselines.csv"), inventory)
    baseline_aggregates = _baseline_aggregates(baseline_rows)
    checks["baseline_aggregate_values"] = _compare_table(
        baseline_aggregates,
        _csv(publication / "baseline-aggregates.csv"),
        ("phase", "variant", "baseline"),
        "baseline aggregates",
    )
    random_reference = _random_reference(
        _csv(publication / "random-reference.csv"),
        inventory,
        _integer(protocol.get("seed"), "seed"),
    )
    published_summary = _read_json(publication / "summary.json")
    if usage != published_summary.get("usage"):
        raise ValueError(
            "reported run usage does not reconcile with the publication summary"
        )
    for field, value in (
        ("decisions", len(rows)),
        ("runs", len(runs)),
        ("variants", len(variants)),
    ):
        if published_summary.get(field) != value:
            raise ValueError(
                "publication summary counts disagree with replayed inventory"
            )
    price = _number(protocol["pricing"]["input_per_million_usd"], "input price")
    input_cost = usage["live_input_tokens"] * price / 1e6
    _close(
        input_cost,
        published_summary["input_cost_estimate"]["known_live_input_cost_usd"],
        "reported input-cost arithmetic",
    )
    checks.update(
        frozen_file_hashes=len(hashes),
        decision_inventory=len(rows),
        reported_usage_fields=len(usage),
        input_cost_arithmetic=1,
    )
    result = {
        "status": "verified_aggregate_replay",
        "scope": (
            "Recomputed aggregates of frozen real experimental exports; "
            "no new inference or raw timing reconstruction."
        ),
        "decisions": len(rows),
        "runs": len(runs),
        "variants": len(variants),
        "phase_coverage": {
            phase: {
                "workloads": len(settings["cases"]),
                "variants": settings["variants"],
                "repeats": repeats,
            }
            for phase, settings in inventory.items()
        },
        "validation_checks": checks,
        "comparison_tolerances": {"absolute": ABS_TOL, "relative": REL_TOL},
        "source_publication_provenance_sha256": trusted_provenance_sha256,
        "source_original_study_identity": provenance.get("original_study_identity"),
        "verified_source_files_sha256": hashes,
        "reported_usage": usage,
        "reported_input_cost_estimate": {
            "usd_per_million_input_tokens": price,
            "known_successful_input_cost_usd": input_cost,
            "note": (
                "Arithmetic replay of reported input usage; output fees and "
                "unrecorded retries are excluded."
            ),
        },
        "filter_diagnostics": _filter_diagnostics(baseline_rows, inventory),
        "api_requests_made": 0,
        "verification_limits": [
            "Per-workload metrics are frozen reported inputs, not recomputed "
            "from unavailable raw measurements or predictions.",
            "Random expectations and the seeded Random reference are reported "
            "inputs; raw labels and complete rankings are absent.",
            "Usage and API latency are reported metadata; this replay neither "
            "verifies wire requests nor reconciles an invoice.",
            "This replay covers the committed context ablation only; historical "
            "TenSet studies remain separate publications.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("runs.csv", runs),
        ("variants.csv", variants),
        ("paired.csv", paired),
        ("baseline-aggregates.csv", baseline_aggregates),
        ("random-reference.csv", random_reference),
    ):
        _write_csv(output / name, values)
    if create_plots:
        _plot(output, variants, random_reference)
    result["output_files"] = [
        "README.md",
        "runs.csv",
        "variants.csv",
        "paired.csv",
        "baseline-aggregates.csv",
        "random-reference.csv",
        "replay-summary.json",
        *(
            [
                f"{phase}-comparison.{suffix}"
                for phase in sorted(inventory)
                for suffix in ("png", "svg")
            ]
            if create_plots
            else []
        ),
    ]
    (output / "replay-summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# TenSet aggregate replay\n\n"
        f"Replayed {len(rows):,} real exported decision metrics across "
        f"{len(runs)} runs and {len(variants)} "
        "phase/variant groups. CSV aggregates, paired comparisons, sample SDs and "
        "network endpoints were recomputed and checked against the frozen "
        "publication.\n\n"
        "This is an **aggregate replay**, not fresh Jev inference. It needs no Git "
        "checkout, API key, environment file or TenSet CPU archive. Published "
        "per-workload scores remain inputs: raw timings, predictions and requests "
        "were not independently reconstructed.\n\n"
        "`top_5_score` averages prefix-best ratios; `endpoint_top_5_score` is the "
        "best-of-five endpoint. `paper_network_top_*` is a ratio of frequency-weighted "
        "latency sums, not a task-macro score. The plots retain the reported seeded "
        "Random reference and display all reference lines and error bars.\n\n"
        "`reported_*` usage columns and API latencies come from published run "
        "metadata. Baseline aggregates recompute means of reported per-workload "
        "expectations; they do not recreate those expectations from raw labels. "
        "See replay-summary.json for hashes, checks and verification limits.\n",
        encoding="utf-8",
    )
    return result
