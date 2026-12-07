# Is Jev Enough for ML Compiler Decisions?

We evaluate Jev on TVM schedule selection in TenSet and XLA tile selection in
TpuGraphs. [Project report](report/final-report.pdf)

## Install

Extract the submission ZIP and run the commands from the folder containing
`pyproject.toml`. Dependency installation requires internet access.
[Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv python install 3.11
uv sync --locked --extra tenset
```

## Path 1. Recompute the report results without a Jev API key

Sign in to Google Drive with your `@illinois.edu` Google Workspace account.
Download both ZIPs and place them next to `pyproject.toml`.
[Saved result archives](https://drive.google.com/drive/folders/16PRCqPQTJt1-iWBHsoSYzmCQ7ZKhSZOu?usp=sharing)

- TenSet — `tenset-context-ablation-raw.zip`
- TpuGraphs — `tpugraphs-ablation-2026-11-25.zip`

### TenSet

The archive contains the saved rankings and runtime labels needed to
recompute the metrics. Read `results/replay/tenset/summary/summary.md`.

```bash
uv run python -m zipfile -e tenset-context-ablation-raw.zip results/replay/tenset/saved
uv run python scripts/summarize_tenset_ablation.py \
  --root results/replay/tenset/saved --output-dir results/replay/tenset/summary --no-plots
```

### TpuGraphs

The evaluator also needs the official validation measurements. The downloader
verifies the validation archive and reuses a local copy when available.
Read `summary/summary.md` under each extracted cohort in `results/replay/tpugraphs/`.

```bash
uv run python scripts/download_tpugraphs.py --splits valid
uv run python -m zipfile -e tpugraphs-ablation-2026-11-25.zip results/replay/tpugraphs
uv run python scripts/summarize_tpugraphs_ablation.py \
  --root results/replay/tpugraphs/ablation-small --keep-largest 10 --max-candidates 50
uv run python scripts/summarize_tpugraphs_ablation.py \
  --root results/replay/tpugraphs/ablation-full-valid --keep-largest 50 --max-candidates 10000
```

Compare the full-cohort Top-1 and Top-5 results with Table 1 and the small-cohort
results with Table 3 in the report.

## Path 2. Run new Jev experiments from the benchmark datasets

### 1. Download and prepare the benchmarks

**TenSet.** Download the official CPU archive and generate the local study
configuration. If you download the archive in a browser, place it at
`data/tenset/dataset_cpu_v3.3.zip` and start with `prepare_tenset_reproduction.py`.
[Official TenSet CPU archive](https://drive.google.com/file/d/1JQwGEe8jCpuhZPnUxO0Sb1CJJ06uevy6/view)

```bash
uv run python scripts/download_tenset.py --download-only
uv run python scripts/prepare_tenset_reproduction.py \
  --archive data/tenset/dataset_cpu_v3.3.zip
```

**TpuGraphs.** Download the official validation split. The Random smoke test
checks the data loader on 120 kernels.

```bash
uv run python scripts/download_tpugraphs.py --splits valid
uv run python scripts/run_experiment.py \
  --config experiments/tpugraphs/tile-valid-random-smoke-test.yaml
```

### 2. Set your Jev API key

Create `.env` from `.env.example` if needed, then set `TYPESAFE_API_KEY` in `.env`
to your own key. The new Jev runs require internet access and TypeSafe API credit.

```bash
if [ ! -e .env ]; then cp .env.example .env; fi
```

### 3. Run and summarize the experiments

**TenSet.** Prepare the study and inspect the offline input-cost estimate.

```bash
uv run python scripts/prepare_tenset_ablation.py \
  --config experiments/tenset/local/reproduction-study.yaml
uv run python scripts/run_tenset_ablation.py \
  --study results/tenset/reproduction-context-ablation/study.json --preflight-only
```

Run the small cohort and full ResNet-50 follow-up. Adjust the example input
budget based on the preflight estimate and your available credits.

```bash
uv run python scripts/run_tenset_ablation.py \
  --study results/tenset/reproduction-context-ablation/study.json \
  --phase all --execute --resume --budget-usd 10
uv run python scripts/summarize_tenset_ablation.py \
  --root results/tenset/reproduction-context-ablation
```

**TpuGraphs.** Run the four small-cohort configurations and the full validation
configuration, then summarize both cohorts.

```bash
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a0-naive.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a1-config-fields.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a2-graph-fields.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a3-a5-both-fields.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a5-full-valid-keep-largest-50.yaml
uv run python scripts/summarize_tpugraphs_ablation.py \
  --root results/tpugraphs/ablation-small --keep-largest 10 --max-candidates 50
uv run python scripts/summarize_tpugraphs_ablation.py \
  --root results/tpugraphs/ablation-full-valid --keep-largest 50 --max-candidates 10000
```

Read `summary/summary.md` under each results path. Fresh Jev responses and
scores can vary. [TenSet run guide](docs/run-tenset-submission.md) ·
[TpuGraphs run guide](docs/tpugraphs.md) · [Submission contents](SUBMISSION.md)
