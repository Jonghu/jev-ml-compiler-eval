# Generated results

Experiment result bundles are written below this directory and excluded from
Git by default.

```text
results/<dataset>/<experiment>/
├── experiment.yaml
├── manifest.json
├── predictions.jsonl
├── metrics.json
└── summary.csv
```

The runner refuses to overwrite a nonempty output directory. Use a distinct
`experiment.output_dir` for a new run.

Only reviewed aggregate outputs needed by the final report should be committed,
and only after an explicit team decision.

The reviewed TenSet exports are tracked under `docs/results/tenset/`. Export
the original predictions, receipts, and caches into the tracked
`submission-data/tenset/` parts using the
[repository-ZIP handoff](../docs/share-tenset-on-github.md). Once those parts are
committed and pushed, the ordinary GitHub source ZIP includes the originals.
Restore them into ignored `local-data/` without changing historical provenance;
do not add API credentials or the full `results/` tree directly to Git.
