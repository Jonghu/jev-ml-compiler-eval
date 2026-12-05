# Share the TenSet component through GitHub

The TenSet contributor uploads the code and experimental data to GitHub. The
team submission owner downloads the components, assembles the team ZIP, and
uploads the final ZIP and report to Gradescope. These are separate roles.

The implementation, tests, dependency lockfile, instructions, reviewed TenSet
CSV tables/plots/provenance, and `report/final-report.pdf` are already tracked in
this repository. The original prepared inputs and raw run records are excluded
by `.gitignore`. Pushing source changes or clicking **Code → Download ZIP** does
not upload or download those originals.

Export the original data on the experiment Mac, then attach the bundle to a
GitHub Release. The release is a **TenSet component handoff**, not a complete
team submission. The submission owner must also obtain the TpuGraphs artifacts
and use the team's final report. No fresh paid Jev requests are needed.

## TenSet contributor: export on the experiment Mac

Run from the project containing the completed experiments:

```bash
git switch main
git pull --ff-only origin main
uv sync --locked --extra tenset

uv run python scripts/package_submission.py \
  --output dist/TenSet-code-and-experiment-data.zip \
  --include-experiment-data
```

The command requires these originals:

```text
data/tenset/prepared-w120-c50-s42-metadata.json
data/tenset/paper-resnet50-platinum/
results/tenset/context-ablation/
```

It validates the required prepared shards, completed run inventories, receipts,
and referenced cache files. It copies them unchanged under `local-data/` inside
the ZIP, together with code and reviewed exports. Historical unfiltered
`results/tenset/paper-resnet50/full/` is also included when present. The ZIP does
not contain the full CPU source archive, `.env`, or the virtual environment.
Missing required files cause an error; a lightweight preview is not a substitute.

The command refuses to overwrite an existing ZIP. To share a later revision,
choose a new filename and release tag. Preserve the earlier handoff.

After a successful export, create a checksum file:

```bash
(
  cd dist &&
  shasum -a 256 TenSet-code-and-experiment-data.zip \
    > TenSet-code-and-experiment-data.zip.sha256
)
```

## TenSet contributor: upload the handoff to a GitHub Release

Use either the GitHub website or GitHub CLI. No release or raw-data asset is
created merely by updating this documentation.

On the website:

1. Open the repository's [Releases page](https://github.com/Jonghu/jev-ml-compiler-eval/releases)
   and choose **Draft a new release**.
2. Create a new tag such as `tenset-handoff-2026-12-05` targeting the reviewed
   source revision. Use `git rev-parse HEAD` to identify the exact revision used
   to export the ZIP. Do not move an existing tag.
3. Attach `dist/TenSet-code-and-experiment-data.zip` and its `.sha256` file.
4. Label it **TenSet component handoff**, explain that the team owner adds
   TpuGraphs data and finalizes the report, and publish the release.
5. Share the release URL with the submission owner.

If GitHub CLI is installed and authenticated, the equivalent upload is:

```bash
gh release create tenset-handoff-2026-12-05 \
  dist/TenSet-code-and-experiment-data.zip \
  dist/TenSet-code-and-experiment-data.zip.sha256 \
  --repo Jonghu/jev-ml-compiler-eval \
  --target "$(git rev-parse HEAD)" \
  --title "TenSet component handoff — 2026-12-05" \
  --notes 'TenSet code, prepared inputs, and original saved experiment outputs for team integration. This is the TenSet component, not the complete team submission. See SUBMISSION.md for offline verification.'
```

Use a new tag if this one was already used. This command does not overwrite an
existing release. GitHub CLI is needed only for this upload alternative, not
for project installation, preprocessing, or offline result analysis. Installation
and authentication instructions are at [cli.github.com](https://cli.github.com/).

Upload the named ZIP as a release asset rather than adding the large ignored
data and result directories to Git history. If the asset exceeds GitHub's
[release asset size limit](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases),
retain all data and split the archive for transfer instead of omitting evidence.

## Team submission owner: download and verify

Open the shared release URL and download **TenSet-code-and-experiment-data.zip**
and its checksum file from **Assets**. GitHub's automatic **Source code (zip)**
does not contain the original experiment data.

The CLI equivalent is:

```bash
gh release download tenset-handoff-2026-12-05 \
  --repo Jonghu/jev-ml-compiler-eval \
  --pattern 'TenSet-code-and-experiment-data.zip*' \
  --dir tenset-handoff-2026-12-05
cd tenset-handoff-2026-12-05
```

From the download directory, verify the checksum:

```bash
shasum -a 256 -c TenSet-code-and-experiment-data.zip.sha256
```

Extract the ZIP and open its `jev-ml-compiler-eval/` folder. Install and verify
without API access:

```bash
uv python install 3.11
uv sync --locked --extra tenset
uv run python scripts/replay_tenset_results.py --output-dir results/tenset/replay
uv run python scripts/summarize_tenset_ablation.py \
  --root local-data/results/tenset/context-ablation \
  --output-dir results/tenset/raw-reanalysis
```

Both analyses are offline after dependency installation. Use a new output
directory for a repeated analysis. Keep the original `local-data/` contents
unchanged when combining this component with the other workstreams. If using a
newer team checkout, retain its source and copy the handoff's `local-data/`
directory into that project without replacing existing artifacts.

The submission owner adds the other workstream's experimental data, checks the
combined instructions, and uploads the final team code/data ZIP and final
report PDF separately. The TenSet contributor's handoff is complete when the
named release asset is uploaded and the submission owner can download it.
