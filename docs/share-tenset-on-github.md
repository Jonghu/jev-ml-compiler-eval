# Share TenSet through the repository ZIP

The TenSet contributor commits the implementation and a compressed export of
the original experimental data to this repository. The team submission owner
then uses **Code → Download ZIP**, restores the data, adds the TpuGraphs
artifacts, and submits the final team ZIP and report. Christian does not submit
to Gradescope.

Code, tests, instructions, reviewed CSV exports, and the report are already
tracked. Original prepared inputs and raw run records must still be exported
on the experiment Mac and pushed using the steps below. Updating documentation
alone does not upload those originals.

## TenSet contributor: export and push the original data

Run from the Mac project containing the completed experiments:

```bash
git switch main
git pull --ff-only origin main
uv sync --locked --extra tenset

uv run python scripts/export_tenset_repo_data.py \
  --output-dir submission-data/tenset

git add submission-data/tenset
uv run pre-commit run --all-files
git diff --cached --stat
git commit -m "data: add original TenSet experiment artifacts"
git push origin main
```

Review the staged paths before committing; only the intended export belongs in
this data commit. Keep any unrelated local changes and existing experiments.
Do not use `git add .`, force-push, or add `.env`.

The exporter requires these original Mac artifacts:

```text
data/tenset/prepared-w120-c50-s42-metadata.json
data/tenset/paper-resnet50-platinum/
results/tenset/context-ablation/
```

It validates the required inputs, completed run inventories, receipts, and
referenced caches. Historical `results/tenset/paper-resnet50/full/` is included
when present. The large CPU source archive, credentials, virtual environments,
and unrelated files are excluded.

The output contains `manifest.json`, a generated `README.md`, and ordered
`part-00000.bin`, `part-00001.bin`, … files. These are ordinary tracked binary
files, each at most **40 MiB**; Git LFS is unnecessary. The manifest records
part, archive, and original-file hashes. The parts are not standalone ZIPs:
the restore tool validates and combines them.

To export originals from another project copy, add
`--data-dir /path/to/original/project`. Existing output directories are never
overwritten. For an updated export, choose a new versioned directory and update
the documented `--bundle-dir` path; preserve the earlier export.

After the push, confirm on GitHub that `submission-data/tenset/manifest.json`
and every numbered part are present on `main`. Send the repository link to the
submission owner. No fresh Jev requests or extra hosting service is needed.

## Team submission owner: download the repository ZIP

1. Open [the repository](https://github.com/Jonghu/jev-ml-compiler-eval) on
   `main` and choose **Code → Download ZIP**.
2. Extract it and open the folder containing `pyproject.toml`.
3. Install dependencies and restore the original data:

```bash
uv python install 3.11
uv sync --locked --extra tenset

uv run python scripts/restore_tenset_data.py \
  --bundle-dir submission-data/tenset \
  --output-dir local-data
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first if
needed. Installation needs network access; restoration is offline and does
not read `.env` or call Jev. It validates all part, archive, and payload hashes
before publishing the restored files. The destination must not already exist;
use a new output path instead of overwriting previous evidence.

The restored inputs and results are:

```text
local-data/data/tenset/prepared-w120-c50-s42-metadata.json
local-data/data/tenset/paper-resnet50-platinum/
local-data/results/tenset/context-ablation/
```

For verification without retaining an extraction, use
`uv run python scripts/restore_tenset_data.py --verify-only`. This checks the
complete payload using temporary disk space. A missing manifest or part means
the original data export has not been fully committed/downloaded; the reviewed
CSV tables alone are not a substitute for that export.

## Verify the saved experiments without API access

```bash
uv run python scripts/replay_tenset_results.py \
  --output-dir results/tenset/replay

uv run python scripts/summarize_tenset_ablation.py \
  --root local-data/results/tenset/context-ablation \
  --output-dir results/tenset/raw-reanalysis
```

The first command reaggregates the reviewed CSV exports. The second recomputes
metrics from the original saved rankings and runtime labels. Both are offline
after installation; neither makes new predictions or needs the CPU archive.
Use a new output directory for a repeated analysis.

For fresh local configurations and free preflight from the restored prepared
inputs, follow [preparation route A](run-tenset-submission.md#preparation-route-a-reuse-the-included-prepared-inputs).
Historical files retain their original bytes and identities; live resume on a
different machine is not implied.

## Finish the team submission

The downloaded repository ZIP includes all exported TenSet artifacts once the
Mac export and commit are complete. No separate TenSet data download is needed.
The submission owner still adds the TpuGraphs raw experiment data and the
team's final report, checks the combined instructions, and submits the final
team code/data ZIP and report PDF separately to Gradescope.

Keep `submission-data/tenset/` in the final project so the restore command
continues to work. Do not add `.env` or `.venv`. This export supplies the TenSet
component, not the other workstream's original data.
