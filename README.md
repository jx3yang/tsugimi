# LAM-next

Local anime and manga search prototype. Five fictional titles are searchable offline. No API keys or model files are needed.

## Run

Use Python 3.12+ with SQLite FTS5 and uv 0.13.15. From this repository run

```sh
uv sync --locked
uv run lam demo
uv run lam search 'Glass Harbor' --kind manga
uv run lam serve
```

Open [local search](http://127.0.0.1:8000/). Try “lighthouse”, “Paper Moon” or “Glass Harbor” with different media filters. Use Ctrl+C to stop the local server. The first install needs package access. In the current workspace you can use the existing .venv/bin/lam directly.

The CLI defaults to .lam in the current working directory. Pass `--root PATH` before the command to use another demo directory. A directory represents one source snapshot. Use a fresh directory for a different input. The app rejects changed pages during replay.

## Verify

Run `scripts/check` for formatting, lint, type checks, tests and installation of the wheel into a temporary environment. Run `uv run python -m evals.retrieval.smoke` for the six synthetic requests. These validate the scoring code only.

See [status](docs/status.md), [engineering plan](PLAN.md) and [agent instructions](AGENTS.md).

## Compare retrieval methods

Run `uv run python -m evals.retrieval.demo_compare` from this checkout. It creates an isolated demo release and compares lexical retrieval, vector cosine and hybrid fusion on the same six fictional lookups. All three preserve exact aliases. The default vector encoder uses term counts to check mechanics. No benchmark of learned semantics is implied. Use `--model PATH` only with trusted local weights and the optional runtime installed.

## Rehearse a refresh

Create a local fixture in an empty temporary directory. Use the same data root throughout.

```sh
scratch=$(mktemp -d)
uv run lam --root "$scratch" demo
uv run python -c 'from lam.ingest import demo; import json; print(json.dumps(demo()))' > "$scratch/pages.json"
uv run lam --root "$scratch" refresh-fixture "$scratch/pages.json" --run rehearsal
uv run lam --root "$scratch" search lighthouse
```

An incomplete run exits with status 3. Supply the remaining pages with the same run ID. A full snapshot replaces prior membership, so omitted records disappear. Use synthetic data only. There is no network collection in this command.

See the [blind review rehearsal](docs/experiments.md#runnable-pilot-rehearsal), [refresh constraints](docs/catalog.md) and [retriever contracts](docs/retrieval.md) for details.

Try the [experimental Jev comparison](docs/experiments.md#experimental-typesafe-jev-decisions) with `uv run python -m evals.retrieval.jev_demo`. Default execution uses a local mock and requires no credential.
