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

## Offline anime pilot

The local CLI exposes single-work AniList requests via `tsugimi lookup ID --kind anime` or `--kind manga`. This explicit command is separate from the following offline source. Do not loop lookup requests to construct a catalog.

The [Manami Project Anime Offline Database 2026-27](https://github.com/manami-project/anime-offline-database/releases/tag/2026-27) lists ODbL 1.0 and DbCL 1.0 in its [license](https://github.com/manami-project/anime-offline-database/blob/2026-27/LICENSE). The downloaded archive and derived indexes are ignored by Git. Reproduction on Python 3.14 with compression.zstd follows.

```sh
mkdir -p .cache
curl -fLsS https://github.com/manami-project/anime-offline-database/releases/download/2026-27/anime-offline-database-minified.json.zst -o .cache/manami.json.zst
.venv/bin/tsugimi import-pilot .cache/manami.json.zst
.venv/bin/tsugimi --root .tsugimi/pilot search 'bounty hunter' --k 1
```

The importer checks the archive SHA-256 and license URL before use. It scans 41,537 rows, 20,687 with one or more recognized AniList source links. That count measures linkage, not uniqueness or safety. It requires a unique exact ID and title match for each of 16 selected titles and rejects conflicting explicit tags. It projects title, alternate titles, season year and source tags. No plot text, images or AniList API results are copied. The search adapter uses tags for lexical and vector matching when plot text is absent.

This is a local-only exploratory exception to the proposed general catalog policy. The source has no authoritative adult flag. These pilot records retain unknown classification, with a fixed title allowlist. No safety or age suitability claim is made. Do not publish this pilot, extend it automatically to the rest of the archive, or use it as the golden dataset. Resolve classification, synopsis rights, stable cross-provider identity and distribution obligations first. The normal fixture filter and data root remain separate.
