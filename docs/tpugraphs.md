# TpuGraphs tile:xla workstream

This document records how the TpuGraphs `tile:xla` collection is obtained,
which data is evaluated, and how kernels are presented to decision models.

## Source

- Dataset: [TpuGraphs](https://github.com/google-research-datasets/tpu_graphs),
  version `v0`, collection `tile:xla`.
- Paper: Phothilimthana et al., "TpuGraphs: A Performance Prediction Dataset
  on Large Tensor Computational Graphs", arXiv:2308.13490.
- Feature names and opcode IDs in
  `src/jev_compiler_eval/datasets/tpugraphs_features.py` were generated from
  the upstream README ("Node Features" and "Tile Config Features") and
  `tpu_graphs/process_data/xla/hlo_opcode.h`.

## Download

```bash
uv run python scripts/download_tpugraphs.py
```

The script downloads each archive to `data/tpugraphs/archives/`, verifies the
SHA-256 checksums below, and extracts to
`data/tpugraphs/npz/tile/xla/{train,valid,test}/`. Use `--splits valid` to
fetch only the evaluation split. Rerunning reuses verified archives and fully
extracted splits, and an existing archive with a different checksum is
reported rather than overwritten. If the archive is missing from a source
checkout, this command downloads it directly from the official dataset host.

| Archive | Bytes | SHA-256 |
|---|---|---|
| `npz_tile_xla_train.tar` | 158,965,760 | `ef5c9b5a2e14ac5eb0c83e1f6421fe177e53fa72a65268ec58dcefa342fe25de` |
| `npz_tile_xla_valid.tar` | 15,923,200 | `2a56dc731f59f6ffa7d312e8d07aa15307c136dd6bc3bb7bc04dc5fa6d526803` |
| `npz_tile_xla_test.tar` | 15,912,960 | `a10487a99f33a1a64093507a02be1fe6006fc4480094d36549b00fbec87007d5` |

## Splits

| Split | Kernels | Programs | Configs per kernel (median / max) | Labels |
|---|---|---|---|---|
| `train` | 5,709 | 61 | 842 / 19,991 | Yes |
| `valid` | 676 | 7 | 604 / 9,997 | Yes |
| `test` | 844 | Hidden | 596 / 10,000 | No (all runtimes are zero) |

Experiments evaluate on the official `valid` split because the `test` split
has no runtime labels. The `train` split is reserved for training learned
baselines.

## Preprocessing

Preprocessing runs in `TpuGraphsTileDataset.load()` whenever the experiment
runner or ablation summary loads the extracted NPZ files. There is no separate
preprocessing command or generated input file. The `tpugraphs-tile` dataset
adapter applies these rules:

- **One workload per kernel.** The workload ID is the `.npz` file stem.
- **Normalized runtimes.** Normalizers vary within 523 of 676 validation
  kernels, by up to 5%. The official target is
  `config_runtime / config_runtime_normalizers`. The adapter stores
  `config_runtime / normalizer × normalizer[0]`, converted from nanoseconds to
  milliseconds. Rankings and runtime regret therefore match the official
  target.
- **Duplicate configurations.** 580 of 676 validation kernels contain identical
  configuration rows with slightly different measurements. Identical rows are
  merged into one candidate, named `config_<first row index>`, that keeps the
  fastest normalized runtime.
- **Candidate limit.** Kernels with more than `max_candidates` distinct
  configurations are skipped. The small study uses `max_candidates: 50`,
  which keeps 120 validation kernels from five programs. The full study uses
  `max_candidates: 10000` and keeps all 676 kernels. The full A5 ranker then
  shows at most 50 tiles per kernel while scoring against the original pool.

Configuration 0 is the compiler's default configuration in every validation
kernel. The best configuration improves on the default by a median of 0.7%
and by at most 34%.

## Model-visible serialization

`Workload.context` contains the collection, program name, node and edge
counts, and one object per node:

- `opcode`, `dtype`, `shape`, and `layout_minor_to_major`;
- `operands`, derived from `edge_index`;
- `is_root` and `parameter_number` when applicable;
- convolution dimension numbers for convolution nodes, where zero is a valid
  dimension index;
- every other nonzero feature group, with trailing zero padding removed.

`_sum` and `_product` features are omitted because they are derivable.
Zero padding is always trailing in the `train` and `valid` splits, so tensor
rank is inferred by stripping trailing zeros.

`Candidate.configuration` contains the nonzero `kernel_bounds`,
`output_bounds`, and `input_bounds` lists. Runtimes and normalizers are never
part of model-visible data.

The optional dataset setting `describe_config_fields: true` adds a
`configuration_fields` object to the context, before `nodes`. It restates the
official README definitions of the three bound groups and the tile size
selection task from the TpuGraphs paper. It does not state units, because the
official sources do not, and it does not say which tile sizes tend to be
faster. The default (`false`) leaves the context unchanged, so earlier
requests and their cache entries remain valid. The setting lives in the
dataset adapter rather than in the shared Jev model, so other benchmarks are
unaffected.

## Replay the saved report results

Run these commands from the directory containing `pyproject.toml`. Install
Python 3.11 and the locked dependencies using the [root README](../README.md#run-tpugraphs-from-the-submitted-zip).
With the two artifacts [included in the team ZIP](../SUBMISSION.md#team-submission-owners-final-uploads),
the following commands run offline after dependency installation. The downloader
verifies and unpacks the included validation archive. The second command
extracts saved predictions and Jev exchanges to a separate results directory.

```sh
uv run python scripts/download_tpugraphs.py --splits valid
uv run python -m zipfile -e submission-data/tpugraphs/tpugraphs-ablation-2026-11-25.zip results/tpugraphs/saved
uv run python scripts/summarize_tpugraphs_ablation.py --root results/tpugraphs/saved/ablation-small --keep-largest 10 --max-candidates 50
uv run python scripts/summarize_tpugraphs_ablation.py --root results/tpugraphs/saved/ablation-full-valid --keep-largest 50 --max-candidates 10000
```

Each summary command reads `runs/*/predictions.jsonl`, aggregates the recorded
errors across kernels and repeats, and computes offline baselines from the
validation NPZ files. It writes `summary/summary.md` and the per-run, per-kernel,
and aggregate CSVs under the selected root. Predictions and caches provide the
original evidence. This replay uses zero Jev API calls.

| Report table | Saved group | Expected Top-1 / Top-5 error (%) |
|---|---|---|
| Table 3, 120 kernels | A0, naive | 379.9 ± 21.1 / 26.1 |
| Table 3, 120 kernels | A1, candidate guide | 91.8 ± 10.5 / 4.9 |
| Table 3, 120 kernels | A2, graph guide | 409.6 ± 4.1 / 29.8 |
| Table 3, 120 kernels | A3, both guides | 155.3 ± 7.9 / 5.3 |
| Table 1, 676 kernels | A5, both guides and up to 50 largest tiles | 64.9 ± 0.4 / 10.7 |
| Table 1, 676 kernels | Random, seed 42 | 268.4 / 57.6 |

See [the ablation run log](tpugraphs-ablation-runlog.md) for the published
EarlySAGE reference, supplementary conditions, and interpretation.

## Run the report experiments with Jev

After installing dependencies and preparing the validation split, use the
Random-only smoke test in the [root README](../README.md#run-tpugraphs-from-the-submitted-zip)
to verify that the adapter loads 120 workloads. For live runs, create a local
`.env` from `.env.example` and set `TYPESAFE_API_KEY` to your own key. Use a
network connection and sufficient TypeSafe API credit. These commands can
make paid calls as soon as they start, and fresh scores can vary from the
saved results.

Run the exact report experiment configurations from the repository root:

```sh
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a0-naive.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a1-config-fields.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a2-graph-fields.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a3-a5-both-fields.yaml
uv run python scripts/run_experiment.py --config experiments/tpugraphs/ablation/a5-full-valid-keep-largest-50.yaml
```

The first four commands run the 120-kernel study. The fourth includes A3 and
the supplementary order and filtering conditions. The last runs full-cohort
A5 and Random. Each Jev condition has three repeats. The YAML files share a
cache within each repeat and use a distinct cache directory for each repeat.

In a clean extracted submission, the YAML files write to
`results/tpugraphs/ablation-small/` and `results/tpugraphs/ablation-full-valid/`.
If those roots already contain completed runs, use a clean project copy or
update both `experiment.output_dir` and all `cache_dir` entries in copies of
the YAML files to point to fresh roots. Preserve the `runs/<experiment>` and
`jev-cache/rep<n>` layout. The runner refuses to overwrite nonempty output
directories, and existing cache entries can serve old responses. Summarize
the new runs using the same commands as the saved replay with the fresh
roots substituted for `--root`.
