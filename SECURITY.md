# Security

sqlite-graph-memory runs locally: it reads your markdown notes, writes a local index
(`.npy`, `.pkl`, JSON manifest) plus an optional SQLite telemetry file, and serves an MCP endpoint over stdio. It makes no network
calls of its own. Opening a pickle can run code, so do not use an index folder (`.pkl`) from someone
you do not trust. `sgm-vectors --to-sqlite --apply` copies the index into `_brain_vec.sqlite`, which
holds no pickle, and refuses a pickle that asks to load code (`docs/sqlite-vectors.md`). Without
`--apply` it only shows the plan and writes nothing. The old `.npy`, `.pkl` and manifest stay in the
folder: this package no longer opens them there while `_brain_vec.sqlite` is present, but leave the
`.pkl` out when you pass the folder on. The embedding and reranker models are downloaded
from Hugging Face on first use.

## Supported versions

Only the latest release on PyPI receives fixes.

## Reporting a vulnerability

Open a private report through GitHub Security Advisories on this repository
(Security tab, "Report a vulnerability"), or e-mail the maintainer listed in
`pyproject.toml`. Please include the version, the command you ran and what you
observed. You will get an acknowledgement within 7 days; fixes ship as a patch
release with a CHANGELOG entry that credits the reporter unless you ask otherwise.

Please do not open a public issue for anything that could expose other users'
notes or credentials.
