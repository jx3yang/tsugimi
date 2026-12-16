# Catalog refresh and lookup

The fixture refresh path uses synthetic, full catalog snapshots. Single-work [AniList lookup](anilist.md) and the [offline research index](mal-bulk.md) use separate paths. It does not fetch a live catalog. Each run owns a staging database under `root/runs/<run_id>/stage.db`. Use an ASCII identifier of 1–64 letters, digits, hyphens or underscores. Use a fresh identifier for changed input.

## Replay and update

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.catalog import IncompleteRun, refresh
from tsugimi.ingest import demo
from tsugimi.search import search

with TemporaryDirectory() as directory:
    root = Path(directory)
    original = refresh(root, demo(), "first")
    changed = demo()
    changed[1]["data"]["Page"]["media"].pop(0)
    try:
        refresh(root, changed[:1], "second")
    except IncompleteRun:
        assert search(root, "Paper Moon")["release"] == original
    current = refresh(root, changed[1:], "second")
    assert current != original
    assert not search(root, "Paper Moon")["hits"]
```

- Commit a page and its items together. A failed page can be corrected. Replay the identical accepted prefix or continue with the next page. Changing an accepted page, repeating an item across pages or skipping a page fails. A terminal page with zero records is valid only if the full run contains displayable records.
- Pages may mix media. Fixture identifiers are stable across snapshots and distinguish matching numeric IDs in different media. The fixture crosswalk is fixed. Multi-provider identity and field permissions are still pending.
- Publishing requires a contiguous sequence from page 1 with a terminal page. A complete refresh rebuilds the index, including only works in that snapshot. Omitted works leave active search and detail views. **Do not supply delta feeds** or treat partial provider responses as complete snapshots.
- A root-level SQLite writer lock serializes promotions. A run captures the active digest on its first accepted page. A stale run cannot switch a newer digest back to its own older release. If the run becomes stale, start over from the latest source snapshot with a new run ID.
- The final step switches the current pointer atomically. Interrupted builds leave the old pointer intact. A retry can recognize identical content after a pointer switch. Previous snapshots and checkpoints remain on disk. This is suitable for fixtures. Production still needs a withdrawal purge policy, retention bounds and power-loss durability tests. Do not restore snapshots containing withdrawn records.

## Lookup capability

`tsugimi.ingest.AniList(transport).lookup("manga", 1)` constructs a single-work GraphQL payload. The injected callable receives the payload and returns a decoded JSON object, or raises for transport failure. The adapter verifies identity and propagates malformed or error responses as exceptions. Only an explicit null Media with no errors means absent. Lookup does not persist data. The transport is supplied by the caller and remains a mock in tests.

`fetch_page` raises PermissionError before any network call. No bulk transport or production credential is configured. Source-use review, timeout and quota policies and a separately authorized bulk source are outstanding.
