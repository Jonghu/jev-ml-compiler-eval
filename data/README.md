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

For the completed TenSet experiments, share the original prepared inputs through
the [GitHub Release handoff](../docs/share-tenset-on-github.md). A normal source
download does not include this ignored directory.

Do not place API keys, access tokens, or other credentials in this directory.
