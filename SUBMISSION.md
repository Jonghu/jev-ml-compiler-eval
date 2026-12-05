# CS 521 submission: TenSet execution and experimental data

The TenSet contributor's responsibility is to upload the implementation and
experimental data to GitHub. The team submission owner downloads the workstreams,
assembles the final team ZIP, and submits it and the report to Gradescope. See
[the GitHub handoff instructions](docs/share-tenset-on-github.md) for the original
Mac's data export and the teammate's download steps. A TenSet handoff is not the
complete team submission; it does not supply the TpuGraphs raw experiment data.

The extracted ZIP is an executable Python project. Use Python 3.11 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). It does not
require a `.git` directory, private-repository access, a notebook, native TVM,
or a GPU for the TenSet workflow.

## Submit the report and code/data separately

The handout calls for two separate Gradescope submissions:

- A report PDF with at most five pages of main text in the two-column
  `acmart` ASPLoS format; references and appendices do not count toward that
  page limit.
- A ZIP containing working code, experimental data, and commands to run it.
  Export TenSet's original data with `--include-experiment-data` as described
  below, then combine it with the other workstream's data for the team ZIP.

A report copy inside the ZIP does not replace the separate report upload.

## Quick verification with the included experimental data

Open a terminal in the extracted project directory:

```bash
uv python install 3.11
uv sync --locked --extra tenset
uv run python scripts/replay_tenset_results.py --output-dir results/tenset/replay
```

Dependency installation needs network access. After installation, the replay
uses the included real saved CSV data offline. It needs no API key, CPU dataset
download, or network connection. Add `--no-plots` to skip plot generation.

Expected console fields include `status: verified_aggregate_replay`,
`api_requests_made: 0`, and counts of **2,601 decisions, 24 runs, and eight
phase/variant groups**. Generated files in `results/tenset/replay/` include
reaggregated run/variant and paired-comparison CSVs, `replay-summary.json`, and
small/full comparison plots. Use a new output directory or the explicit
`--overwrite` option for another replay.

This verifies hashes and recomputes aggregates from saved per-workload metric
rows. It is not a new Jev inference run, a reconstruction of raw API responses,
or an independent remeasurement of CPU runtimes. Published Random-reference
values are carried as reported references rather than regenerated predictions.

## Included materials

| Material | Location |
|---|---|
| Implementation and executable command-line tools | `src/jev_compiler_eval/`, `scripts/` |
| Reproducible Python dependencies | `pyproject.toml`, `uv.lock`, `.python-version` |
| Automated tests and explicitly labelled test fixtures | `tests/` |
| Real reviewed TenSet experimental data, plots, and provenance | [`docs/results/tenset/`](docs/results/tenset/README.md) |
| Context-ablation data replayed by the quick command | [`docs/results/tenset/context-ablation/`](docs/results/tenset/context-ablation/README.md) |
| Final report and its LaTeX source | [`report/final-report.pdf`](report/final-report.pdf), `report/main.tex` |
| From-zero dataset preparation, fresh execution, and packaging instructions | [`docs/run-tenset-submission.md`](docs/run-tenset-submission.md) |

The replay covers the completed context study: seven conditions with three
repeats on 120 workloads × 50 schedules, plus three filtered A5 repeats on all
27 ResNet-50 task pools. Other reviewed TenSet studies are included as
historical experimental exports; the quick replay does not claim to rerun all
their analyses. Test fixtures are separate from the real experimental CSV data.

## Download and run from the original dataset

The [full instructions](docs/run-tenset-submission.md) provide two preparation
routes. A full-data ZIP can generate new local configurations directly from
its included prepared inputs, without downloading the CPU archive. Alternatively,
download the official TenSet CPU v3.3 archive and rebuild the E5 cohort and
complete ResNet-50 pools from zero. Both routes verify scientific identities
before the free request preflight. There is no separately obtained
`metadata.json`: source preparation builds program metadata from the registry.

Fresh Jev inference requires the user's own TypeSafe API key and explicit
`--execute` flags. It can incur charges, and fresh responses may differ from
the saved results. An API key is unnecessary for installation, the submitted
saved-result replay, source preprocessing, cost preflight, or the test suite.

## Original raw experiment artifacts

The recommended TenSet handoff is built with `--include-experiment-data`
from the original experiment Mac. It contains the prepared input shards,
per-decision predictions, immutable receipts, and raw request/response caches
under `local-data/`, with unchanged bytes and manifest hashes. The original
CPU archive remains an external download.

The smaller standard ZIP contains code and reviewed **derived experimental
data** for a lightweight replay preview. A ZIP built without the original Mac
artifacts cannot claim to include the original prepared inputs or API caches.

Historical manifests retain their original paths and implementation identities.
They are evidence for inspection, not a promise that the old frozen execution
can resume on another machine. The from-zero workflow creates a new local
preparation and configuration instead of rewriting historical provenance.

If the ZIP includes `local-data/results/tenset/context-ablation/`, recompute
per-decision metrics and summaries directly from the raw saved rankings and
runtime labels:

```bash
uv run python scripts/summarize_tenset_ablation.py \
  --root local-data/results/tenset/context-ablation \
  --output-dir results/tenset/raw-reanalysis
```

This raw-result reanalysis is offline and does not require the original Mac
paths, the CPU archive, or an API key. It is separate from live resume and from
the derived-CSV replay. Before the final upload, the team submission owner
combines this code and original TenSet data with the other workstream's artifacts.
See the [GitHub handoff](docs/share-tenset-on-github.md) and
[packaging instructions](docs/run-tenset-submission.md#package-the-submission).

## Tests without Git

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

Git hooks are for repository development only and are not required to use or
validate the submitted ZIP.
