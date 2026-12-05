# Run and reproduce TenSet from the submitted ZIP

Start in an extracted copy of the submitted project. This guide does not
require private GitHub access, `git clone`, a detached checkout, or Git hooks.
It separates saved-result verification, preparation, and fresh inference:

1. Replay the included real experimental exports offline.
2. Reanalyze raw saved predictions when the full experiment data are included.
3. Prepare a new local study from the included prepared inputs, or download the
   original CPU dataset and rebuild those inputs from zero.
4. Deliberately make fresh, paid Jev requests after reviewing their preflight.

The team submission owner uploads the report PDF separately from the combined
code/experimental-data ZIP on Gradescope. The handout's report limit is five
pages of main text in two-column `acmart` ASPLoS format, excluding references and
appendices. A PDF inside this ZIP does not replace that separate report submission.

The saved experiment used recorded Intel CPU measurements. Running these
Python tools on a Mac does not remeasure the kernels on Apple silicon. No GPU,
native TVM installation, XGBoost training, or notebook is needed for this path.

## Install the environment

Use macOS or Linux and Python 3.11. Install `uv` using the
[official instructions](https://docs.astral.sh/uv/getting-started/installation/).
The official shell installer is:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal after installation, then change to the extracted project
folder. Run:

```bash
uv python install 3.11
uv sync --locked --extra tenset
uv run python --version
```

Python should report 3.11. `uv run` uses the project environment; activating
`.venv` manually is unnecessary. Installing the locked dependencies needs
network access. Do not copy an old `.venv` into the submitted project.

## Replay the included results without an API key

```bash
uv run python scripts/replay_tenset_results.py \
  --output-dir results/tenset/replay
```

This command reads the real reviewed CSV exports under
`docs/results/tenset/context-ablation/`, validates their published hashes, and
reaggregates 2,601 per-workload decisions into 24 runs and eight phase/variant
groups. It recalculates metric means, repeat variation, paired comparisons, and
full-network weighted endpoint ratios, and generates comparison plots.

The console reports `status: verified_aggregate_replay` and
`api_requests_made: 0`. Outputs include `README.md`, `runs.csv`, `variants.csv`,
`paired.csv`, `baseline-aggregates.csv`, `random-reference.csv`,
`replay-summary.json`, and small/full comparison PNG/SVG files. Add
`--no-plots` for a tables-only replay. An existing nonempty output requires
`--overwrite` or a new output path.

After installation this replay needs no network, `.env`, API key, `.git`, or
downloaded dataset. It recomputes aggregates from saved experimental metrics;
it does not recreate predictions, verify raw API payloads, remeasure hardware,
or train a model. Random-reference values, request usage, and timing data are
reported from the published exports where present rather than reconstructed
from absent raw requests. Other historical studies remain available in
[`docs/results/tenset/`](results/tenset/README.md), separately from this replay.

## Reanalyze original saved predictions from the full-data ZIP

The recommended final ZIP includes the original experiment outputs under
`local-data/`. Recompute their metrics from saved rankings and runtime labels:

```bash
uv run python scripts/summarize_tenset_ablation.py \
  --root local-data/results/tenset/context-ablation \
  --output-dir results/tenset/raw-reanalysis
```

This stronger check runs offline without the original Mac paths, `.env`, an
API key, or the CPU archive. It does not make new Jev predictions. It requires
the original experiment artifacts supplied through `--include-experiment-data`;
they are absent from the lightweight replay-preview ZIP.

## Preparation route A: reuse the included prepared inputs

Use this route with the full-data ZIP to prepare a fresh local execution
without downloading or extracting the large CPU archive:

```bash
uv run python scripts/prepare_tenset_reproduction.py \
  --prepared-data-root local-data \
  --output-dir data/tenset/reproduction \
  --config-output experiments/tenset/local/reproduction-study.yaml \
  --results-dir results/tenset/reproduction-context-ablation
```

The included source inputs are:

```text
local-data/data/tenset/prepared-w120-c50-s42-metadata.json
local-data/data/tenset/paper-resnet50-platinum/index.json
local-data/data/tenset/paper-resnet50-platinum/preparation.json
local-data/data/tenset/paper-resnet50-platinum/workloads/*.json
```

Preparation verifies the bundled file hashes, case inputs, labels, complete
paper shard inventory, and private normalizers. It does not copy or modify the
included original inputs, consult old Mac source paths, or load Git. It writes
new configurations pointing to the included inputs at their current resolved
local paths, a new `reproduction-report.json`, and separate future result paths.
The report identifies this as `source_mode: prepared_data` and records zero API
requests.

Continue at [the free study preflight](#validate-the-new-study-and-estimate-cost-offline).
Choose route A or route B; do not run both preparation routes into the same
output directory.

## Preparation route B: download the original TenSet CPU archive

Skip the download if you already have `dataset_cpu_v3.3.zip`. To fetch it:

```bash
uv run python scripts/download_tenset.py \
  --download-only \
  --download-to data/tenset/dataset_cpu_v3.3.zip
```

`--download-only` saves the archive without extracting the default E5 subset.
The downloader checks that downloaded content is a ZIP, so a quota HTML page
is not reported as a successful archive download. It refuses to overwrite an
existing destination. Reuse an existing archive by passing its path to the
preparation command below.

The official Google Drive archive has ID
`1JQwGEe8jCpuhZPnUxO0Sb1CJJ06uevy6`:

- [Official CPU archive](https://drive.google.com/file/d/1JQwGEe8jCpuhZPnUxO0Sb1CJJ06uevy6/view)
- [Pinned upstream TenSet dataset instructions](https://github.com/tlc-pack/tenset/blob/35774ed373f9693cc6efcbe83f5703141e8ab0c8/docs/get_started_with_cost_model_experiments.md)
- Dataset attribution: TenSet, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Google Drive may impose quotas or require a browser download. In that case,
download the same official ZIP in your browser and use its local path. The
large CPU archive remains an external download, not part of the submission
ZIP. Keep additional disk space for the selected E5 and Platinum extractions
and prepared outputs. We do not provide a verified archive or total expanded
disk-size estimate or claim that every upstream download will be available at
grading time.

## Prepare both benchmark inputs from zero

```bash
uv run python scripts/prepare_tenset_reproduction.py \
  --archive data/tenset/dataset_cpu_v3.3.zip \
  --output-dir data/tenset/reproduction \
  --config-output experiments/tenset/local/reproduction-study.yaml \
  --results-dir results/tenset/reproduction-context-ablation
```

For an existing Mac download, replace the `--archive` argument with, for example,
`"$HOME/Downloads/dataset_cpu_v3.3.zip"`. Do not run both commands into the same
output directory. If preparation was interrupted, repeat the identical command
with `--resume`; keep the archive, output paths, and code unchanged.

Preparation performs no Jev calls and needs no credentials. It extracts the
two required CPU platforms and reads the task registry using the portable
metadata reader. It builds:

- The published E5 cohort of **120 workloads × 50 schedules**, with workload
  context, candidate schedules, and private runtime labels.
- All **27 ResNet-50 task pools**, with occurrence weight 56 and **100,126
  source candidate records**, plus their validated collection index and shards.
- A new local `reproduction-study.yaml` pointing to those artifacts.
- `experiments/tenset/local/reproduction-paper-pilot.yaml` and
  `reproduction-paper-full.yaml` for the separate unfiltered primary study.

Preparation prints `api_requests_made: 0`, the generated paths, and
`scientific_input_verification`. Its saved report is
`data/tenset/reproduction/reproduction-report.json` with the example paths.

The tool verifies scientific identities against the included protocol: workload
and candidate identities, model-visible inputs, and evaluation labels. A mismatch
fails instead of silently selecting a different cohort. Locally prepared file
bytes may differ from the historical Mac artifact because paths/provenance are
local. The generated configuration freezes the actual new SHA-256 rather than
requiring the old path-dependent prepared-file checksum.

There is no separate metadata file to find or download. Preparation generates
the needed graph, tensor, and scheduling descriptions from the same dataset.
The reference CPU targets describe the archive's measured Intel machines; do
not replace them with the host Mac or Linux CPU name.

## Validate the new study and estimate cost offline

Use the **generated local configuration**, rather than the older historical
study YAML:

```bash
uv run python scripts/prepare_tenset_ablation.py \
  --config experiments/tenset/local/reproduction-study.yaml

uv run python scripts/run_tenset_ablation.py \
  --study results/tenset/reproduction-context-ablation/study.json \
  --preflight-only
```

This validates both stages and estimates their actual serialized requests with
zero API calls. The study comprises seven small-cohort conditions with three
repeats each, followed by three repeats of filtered A5 on every ResNet-50 task
pool. Every case must fit one Choice question. Token budgets are checked before
live execution; they do not silently change the cohort or add tournament rounds.

Inspect `api_requests_made: 0`, `by_phase`, `by_variant`,
`estimated_total_input_cost_usd`, and `estimated_remaining_input_cost_usd`.
The configured historical input rate is $0.042 per million tokens. Verify the
current account tariff before funding live requests. Character-based estimates
exclude output charges and unobserved retries and are not invoices.

The completed historical ablation's reported input estimate was approximately
$5.04. This is an experimental record, not a guaranteed quote for a fresh run.
Do not purchase $30 in credits merely to install, replay, prepare, or preflight.

### The filtered follow-up and primary paper comparison are different

The ablation full phase is **A5 with at most 50 diverse schedules shown per
task**, scored against each complete original pool. The primary paper-aligned
experiment shows the complete pools through a multi-round tournament. They
have separate protocols and output paths.

To preflight the freshly prepared unfiltered primary study:

```bash
uv run python scripts/run_tenset_paper.py \
  --config experiments/tenset/local/reproduction-paper-full.yaml \
  --preflight-only
```

This is also free and defaults to offline behavior. It must not be described
as the same run as filtered A5. The paper's published MLP values remain external
references; its trained checkpoint is not bundled or reproduced here.

## Optional fresh Jev execution: requires credentials and can incur charges

The preceding workflow is complete without API access. This section is for
deliberately collecting new responses. Create `.env` only if it does not exist:

```bash
if [ ! -e .env ]; then cp .env.example .env; fi
```

Edit that file locally and set `TYPESAFE_API_KEY` to your own TypeSafe key.
Keep the file private. An already exported environment value takes precedence;
neither this guide nor the archive requires printing or sharing the key.

After reviewing the free preflight, this explicit paid pilot requests only the
first 10 workloads for repeat 1 of the seven small-stage conditions:

```bash
uv run python scripts/run_tenset_ablation.py \
  --study results/tenset/reproduction-context-ablation/study.json \
  --phase small \
  --repeats 1 \
  --max-workloads 10 \
  --execute \
  --budget-usd 1
```

Use its measured token usage to calibrate the remaining offline estimate:

```bash
uv run python scripts/run_tenset_ablation.py \
  --study results/tenset/reproduction-context-ablation/study.json \
  --preflight-only \
  --calibrate-from-pilot
```

To complete a new ablation after accepting its cost, continue with both stages.
The $10 allowance below is an example; use an allowance justified by your
preflight and available credits:

```bash
uv run python scripts/run_tenset_ablation.py \
  --study results/tenset/reproduction-context-ablation/study.json \
  --phase all \
  --execute \
  --resume \
  --budget-usd 10

uv run python scripts/summarize_tenset_ablation.py \
  --root results/tenset/reproduction-context-ablation
```

The input budget is a client-side planning/checking mechanism, not a provider
billing cap. `--resume` verifies existing completed cases; it does not overwrite
them or accept different source data as the same run. Three repeats use
separate caches and keep the same seeded presentation order. Fresh service
responses can vary, so new results need not equal the submitted results.

For a deliberate new primary unfiltered execution, use the generated paper
pilot and full configurations with `scripts/run_tenset_paper.py --execute`,
after reviewing their own preflight. That is a separate paid experiment and is
unnecessary for the submitted saved-result replay.

## Package the submission

The TenSet contributor exports original data from the experiment Mac and shares
it through GitHub. The team submission owner downloads that handoff, adds the
other workstream's artifacts, and submits the final team ZIP and report.
Follow [Share TenSet with the team](share-tenset-on-github.md) for the release
upload and download commands. The Mac owner does not need to submit to Gradescope.

The following packaging command creates a TenSet code/data bundle. It does not
add TpuGraphs raw experiment data, so its filename alone does not make it the
complete team submission:

```bash
uv run python scripts/package_submission.py \
  --output dist/TenSet-code-and-experiment-data.zip \
  --include-experiment-data
```

The packager works without Git. It includes allowlisted source, scripts,
dependency lockfiles, tests, report material, and reviewed real TenSet
experimental CSVs/plots/provenance. It excludes `.git`, `.env`, virtual
environments, and unrelated local files. The original CPU ZIP is not bundled.
The generated package manifest records file hashes and what data were included.
Existing output ZIPs are not overwritten.

If a local Downloads copy is useful, copy the bundle without replacing an
existing file:

```bash
cp -n dist/TenSet-code-and-experiment-data.zip "$HOME/Downloads/"
```

The `cp -n` command preserves any existing Downloads copy. The GitHub handoff
workflow uploads the newly generated file from `dist/` as a release asset.
The CPU archive, `.env`, and virtual environment are not submission attachments.

The full-data package requires these original artifacts:

```text
data/tenset/prepared-w120-c50-s42-metadata.json
data/tenset/paper-resnet50-platinum/        # index, preparation state, referenced shards
results/tenset/context-ablation/           # frozen study, config, runs, receipts, caches
```

Historical `results/tenset/paper-resnet50/full/` is included if present. The
full-data option fails if required original artifacts are missing, rather than
silently producing a partial archive. To read these files from another project
copy, add `--data-dir /path/to/original/project` along with
`--include-experiment-data`.

For a lightweight code-and-derived-data preview on a machine without the
original artifacts, build a separate archive:

```bash
uv run python scripts/package_submission.py \
  --output dist/CS521-TenSet-replay-preview.zip
```

That preview supports the free CSV replay but does not contain the original
prepared input data, predictions, or API caches. It is not the recommended
final archive. A preview built in the cloud must not be labelled as the full
original-data submission.

Original artifacts are placed under `local-data/` with unchanged bytes and
manifest hashes. Their absolute historical Mac paths are preserved as
provenance. Inspecting these artifacts does not require rewriting their paths;
resuming their old frozen execution on another machine is not supported by this
packaging operation. Use the from-zero commands to make a new portable local
preparation. Freshly reconstructed inputs do not substitute for missing
historical responses in the original-data package.

After extracting the final ZIP, follow the
[raw-result reanalysis command](#reanalyze-original-saved-predictions-from-the-full-data-zip)
to recompute metrics from the original saved rankings and runtime labels.
The source artifacts remain unchanged; the new summaries are written outside
`local-data/`. The lightweight preview instead supports the derived-CSV replay.

No size cap is assumed for this workflow. Review the generated manifest and
reported archive size before uploading; all required experiment files remain
included. Do not send the API key, `.env`, or a development virtual environment
with the report.

## Check the code without Git hooks

From an extracted ZIP, run the same formatter, linter, and test suite directly:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

The tests use labelled fixtures and mock clients; they do not make paid Jev
calls. A test fixture is not presented as benchmark evidence. Git-based
development may additionally install and run pre-commit, but it is unnecessary
for executing or validating a submission ZIP.

## Evidence and reproducibility limits

- Saved-result replay verifies the included derived exports and their aggregate
  arithmetic. It does not independently reconstruct missing original API
  responses, runtime measurements, or request timing.
- Original raw predictions/caches/prepared inputs are available in the ZIP only
  when the author supplies them through `--include-experiment-data`. The
  reviewed CSVs remain real experimental data in the standard package.
- Source preprocessing can be repeated from the official CPU archive without
  legacy TVM. Large upstream downloads, available storage, and external API
  access remain separate prerequisites for fresh inference.
- The full-network score is a task-frequency-weighted offline latency proxy
  using the pinned evaluator's float32 throughput convention and floor. It is
  not an end-to-end ResNet timing on the host computer.
- TenSet's structural diversity filter differs from TpuGraphs' large-tile
  heuristic, and the paper's learned-model values are unpaired references.
- Historical run identities remain intact. New code/preparation/API responses
  constitute a new execution and are not relabelled as the original run.
