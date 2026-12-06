# Experimental data included in the repository ZIP

The original TenSet prepared inputs and raw experiment outputs are exported
here as ordinary tracked binary parts. After the export is committed, GitHub's
**Code → Download ZIP** includes those parts together with the implementation,
instructions, and reviewed CSV results. No Git LFS is needed.

## Export on the experiment Mac

```bash
uv run python scripts/export_tenset_repo_data.py \
  --output-dir submission-data/tenset
```

The exporter reads and validates the original local `data/` and `results/`
artifacts without modifying them. It creates `manifest.json`, a generated
`README.md`, and ordered `part-00000.bin`, `part-00001.bin`, … files, each at
most 40 MiB. The large CPU archive, credentials, and virtual environments are
excluded. No placeholder manifest or fabricated benchmark data is supplied.

Commit and push the entire generated `submission-data/tenset/` directory using
the [handoff instructions](../docs/share-tenset-on-github.md). Until that Mac
export and push are complete, the repository does not contain these originals
merely because this README exists.

## Restore after downloading the repository ZIP

From the extracted project folder, install dependencies, then run:

```bash
uv run python scripts/restore_tenset_data.py \
  --bundle-dir submission-data/tenset \
  --output-dir local-data
```

The restore tool validates every part, the reconstructed archive, and its file
inventory/hashes. It preserves the original file bytes under
`local-data/data/tenset/` and `local-data/results/tenset/`. The output directory
must not already exist. `--verify-only` checks everything using temporary disk
space without keeping a restored directory.

Restoration needs no Git, API key, model calls, or original CPU archive. Keep
all parts and the manifest together; individual `.bin` files are not directly
extractable ZIPs. See [SUBMISSION.md](../SUBMISSION.md) for offline analysis.
