# Single-work AniList lookup

Use [lookup](../src/tsugimi/anilist.py) for an explicit user request by medium and AniList ID. It sends one HTTPS POST to AniList using the [existing GraphQL adapter](../src/tsugimi/ingest.py). It does not write a file, create a search snapshot, call a model, follow redirects, crawl pages or retry. Keep live results out of fixture ingestion. The display policy and storage rights of any downstream use must be checked separately.

An optional live check with a network connection follows. It prints only the ID, English title and year.

```python
from tsugimi.anilist import lookup

record = lookup("anime", 1)
if record:
    print(record.id, record.title.get("english"), record.seasonYear)
```

- Use anime or manga and a positive 32-bit signed integer ID. Invalid input raises ValueError before network access.
- The request uses a 10-second socket timeout and a 1 MiB response cap. A valid response must match both ID and medium. Only an explicit null Media without errors in a successful GraphQL envelope returns None.
- Network failures, timeouts, HTTP errors, GraphQL errors and malformed responses raise AniListError without exposing response content. Wait after a rate limit rather than retrying automatically.
- Offline checks run with `.venv/bin/python -m pytest -q tests/test_anilist.py tests/test_catalog.py`. The live anime check on 2026-12-14 returned Cowboy Bebop, 1998. The manga path is mock-tested only. Bulk acquisition remains outside this adapter's scope.
