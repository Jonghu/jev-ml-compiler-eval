# Local benchmark data

Store downloaded and generated benchmark data under this directory:

```text
data/
├── tenset/
└── tpugraphs/
```

Benchmark data is excluded from Git. Each workstream must document its download
source, version, checksums when available, preprocessing commands, selected
subsets, and train/test split construction in its own committed documentation or
scripts.

For the completed TenSet experiments, export the original prepared inputs and
raw outputs into ordinary tracked parts under `submission-data/tenset/`, using
the [repository-ZIP handoff](../docs/share-tenset-on-github.md). This original
`data/` directory stays ignored. After the parts are committed and pushed,
GitHub's **Code → Download ZIP** includes them; the restore tool writes their
original bytes into ignored `local-data/` for offline analysis and preparation.

Do not place API keys, access tokens, or other credentials in this directory.
