# Tsugimi

**Find your next story.** Tsugimi is a local anime and manga search prototype. Five fictional titles are searchable offline. No API keys or model files are needed.

## Run

Use Python 3.12+ with SQLite FTS5 and uv 0.13.15. From this repository run

```sh
uv sync --locked
uv run tsugimi demo
uv run tsugimi search 'Glass Harbor' --kind manga
uv run tsugimi serve
```

Open [local search](http://127.0.0.1:8000/). Try “lighthouse”, “Paper Moon” or “Glass Harbor” with different media filters. Use Ctrl+C to stop the local server. The first install needs package access. In the current workspace you can use the existing .venv/bin/tsugimi directly.

The CLI defaults to .tsugimi in the current working directory. Pass `--root PATH` before the command to use another demo directory. For a pre-rename demo, use `--root .lam`. Use a fresh run ID for each changed snapshot. The app rejects changed pages during replay.

## Verify

Run `scripts/check` for formatting, lint, type checks, tests and installation of the wheel into a temporary environment. Run `uv run python -m evals.retrieval.smoke` for the six synthetic requests. These validate the scoring code only.

See [status](docs/status.md), [engineering plan](PLAN.md) and [agent instructions](AGENTS.md).

## Compare retrieval methods

Run `uv run python -m evals.retrieval.demo_compare` from this checkout. It creates an isolated demo release and compares lexical retrieval, vector cosine and hybrid fusion on the same six fictional lookups. All three preserve exact aliases. The default vector encoder uses term counts to check mechanics. No benchmark of learned semantics is implied. Use `--model PATH` only with trusted local weights and the optional runtime installed.

## Rehearse a refresh

Create a local fixture in an empty temporary directory. Use the same data root throughout.

```sh
scratch=$(mktemp -d)
uv run tsugimi --root "$scratch" demo
uv run python -c 'from tsugimi.ingest import demo; import json; print(json.dumps(demo()))' > "$scratch/pages.json"
uv run tsugimi --root "$scratch" refresh-fixture "$scratch/pages.json" --run rehearsal
uv run tsugimi --root "$scratch" search lighthouse
```

An incomplete run exits with status 3. Supply the remaining pages with the same run ID. A full snapshot replaces prior membership, so omitted records disappear. Use synthetic data only. There is no network collection in this command.

See the [blind review rehearsal](docs/experiments.md#runnable-pilot-rehearsal), [refresh constraints](docs/catalog.md) and [retriever contracts](docs/retrieval.md) for details.

Try the [experimental Jev comparison](docs/experiments.md#experimental-typesafe-jev-decisions) with `uv run python -m evals.retrieval.jev_demo`. Default execution uses a local mock and requires no credential.

## Local semantic search

The optional CPU profile combines keyword and vector rankings. From the repository root, install the extra and provision verified model files once. The first two commands require download access on a fresh checkout.

```sh
uv sync --locked --extra semantic
uv run --extra semantic python scripts/fetch_minilm.py
uv run --extra semantic tsugimi demo
uv run --extra semantic tsugimi search 'plant scientist intercepts mysterious transmissions' --minilm .cache/minilm --k 1
uv run --extra semantic tsugimi serve --minilm .cache/minilm
```

The existing workspace already has these assets. After installation, use `.venv/bin/tsugimi serve --minilm .cache/minilm` without network access. Omit --minilm for lexical search. See [local model verification](docs/retrieval.md#local-minilm-trial) for the benchmark and test commands.

## Anime metadata pilot

Run `.venv/bin/tsugimi lookup 1` for a single live AniList anime lookup. No provider response is saved. For local search, the [separate metadata pilot](docs/anilist.md#offline-anime-pilot) contains 16 selected works from a pinned Manami release.

```sh
.venv/bin/tsugimi --root .tsugimi/pilot search 'Attack on Titan' --k 1
.venv/bin/tsugimi --root .tsugimi/pilot serve --minilm .cache/minilm
```

Omit --minilm for lexical search. The pilot uses tags in place of missing plot text for local embeddings. The original demo remains in its own directory.
