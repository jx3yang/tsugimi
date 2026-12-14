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
