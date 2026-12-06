# CS 521: Code and experimental data

The TenSet contributor uploads code and original experimental data to this
repository. The team submission owner downloads the repository using
**Code → Download ZIP**, combines the workstreams, and submits the final team
ZIP and report to Gradescope. Follow
[the handoff instructions](docs/share-tenset-on-github.md) for the original
Mac's export and targeted data commit.

Code and reviewed real CSV exports are already tracked. The original data are
included in a repository download only after the Mac export has been committed
under `submission-data/tenset/`. These instructions do not create or upload
that data by themselves. The TenSet component does not include TpuGraphs raw
experiment data.

## Run the downloaded repository ZIP

Extract the ZIP and open the folder containing `pyproject.toml`. Use Python
3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv python install 3.11
uv sync --locked --extra tenset

uv run python scripts/restore_tenset_data.py \
  --bundle-dir submission-data/tenset \
  --output-dir local-data

uv run python scripts/replay_tenset_results.py \
  --output-dir results/tenset/replay

uv run python scripts/summarize_tenset_ablation.py \
  --root local-data/results/tenset/context-ablation \
  --output-dir results/tenset/raw-reanalysis
```

Dependency installation needs network access. Restoration and both analyses
run offline without Git, an API key, native TVM, a GPU, or the full CPU dataset
archive. Restoration validates part, archive, and payload hashes and refuses
to overwrite an existing `local-data/` directory. Use a new output path for a
repeat extraction and adjust subsequent paths accordingly.

If `submission-data/tenset/manifest.json` or a numbered part is absent, the
original Mac export must be completed and pushed first. The CSV replay still
works independently, but does not establish that the raw artifacts are present.

## What the analyses verify

The replay verifies published hashes and reaggregates **2,601 saved decisions
in 24 runs and eight phase/variant groups**. Its output includes
`replay-summary.json`, aggregate and paired CSVs, and comparison plots. It
reports `status: verified_aggregate_replay` and `api_requests_made: 0`.
Add `--no-plots` to skip plotting, or choose a new output directory for another
replay.

Raw reanalysis recomputes metrics from saved rankings and runtime labels in
the restored experiment bundle. It does not require the original Mac paths.
Neither command produces new Jev responses or remeasures CPU runtimes. Random
reference values in the derived replay remain reported references rather than
regenerated predictions.

The replayed study contains seven conditions with three repeats on 120
workloads × 50 schedules, plus three filtered A5 repeats on all 27 ResNet-50
task pools. Other reviewed TenSet studies remain available as historical
exports; the quick replay does not claim to rerun every historical analysis.

## Included material

| Material | Location |
|---|---|
| Implementation and command-line tools | `src/jev_compiler_eval/`, `scripts/` |
| Locked Python dependencies | `pyproject.toml`, `uv.lock`, `.python-version` |
| Tests and explicitly labelled fixtures | `tests/` |
| Reviewed real experimental CSVs, plots, and provenance | [`docs/results/tenset/`](docs/results/tenset/README.md) |
| Original TenSet data parts, after the Mac export is committed | [`submission-data/`](submission-data/README.md) |
| Restored prepared inputs and saved raw experiments | `local-data/data/tenset/`, `local-data/results/tenset/` |
| Report and LaTeX source | [`report/final-report.pdf`](report/final-report.pdf), `report/main.tex` |
| Detailed preparation and fresh execution | [TenSet run guide](docs/run-tenset-submission.md) |

## Prepare a fresh local study

The [run guide](docs/run-tenset-submission.md) provides two routes. The normal
repository-ZIP route restores the included prepared inputs and creates new
local configurations using `--prepared-data-root local-data`. It needs no
additional dataset download. The alternative source-reconstruction route
downloads the official TenSet CPU archive and rebuilds the same scientific
inputs from zero.

Both routes validate workload/candidate inputs and private labels before free
preflight. Source preparation generates metadata from the dataset registry;
there is no separate `metadata.json` to obtain. Fresh Jev inference requires
the user's own TypeSafe key, explicit `--execute`, and credit. Service
responses may differ from the saved experiment.

Historical data retain unchanged bytes, paths, and execution identities.
Restoring them enables offline analysis; it does not make old frozen live
execution resumable on another machine. Fresh configurations and future
outputs use separate local paths.

## Team submission owner's final uploads

The team owner adds the TpuGraphs original artifacts and finalizes the combined
project. Preserve `submission-data/tenset/` and the restore instructions in the
team ZIP. Christian's GitHub handoff is complete after the original data parts
are committed and the teammate can download and restore them.

Stage these two files at the following paths in the combined ZIP, relative to
`pyproject.toml`:

| TpuGraphs artifact | Destination in the team ZIP |
|---|---|
| Official `tile:xla` validation archive | `data/tpugraphs/archives/npz_tile_xla_valid.tar` |
| Saved small and full ablation results archive | `submission-data/tpugraphs/tpugraphs-ablation-2026-11-25.zip` |

Copy the validation archive from the dataset downloader's default destination
and the saved archive from `results/tpugraphs/tpugraphs-ablation-2026-11-25.zip`
on the experiment machine. Add both explicitly to the final ZIP. GitHub's
repository download and the TenSet packaging workflow omit these local
TpuGraphs artifacts. Verify the staged ZIP using the [TpuGraphs offline replay
instructions](docs/tpugraphs.md#replay-the-saved-report-results).

The handout calls for two separate Gradescope submissions:

- The final report PDF: at most five pages of main text in two-column
  `acmart` ASPLoS format, excluding references and appendices.
- The combined code and experimental-data ZIP with working instructions.

A report copy inside the repository ZIP does not replace the separate report
upload. Keep credentials and virtual environments out of the final team ZIP.

## Validate without Git hooks

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

Git hooks apply only to repository development. Test fixtures are separate
from the real experimental evidence.
