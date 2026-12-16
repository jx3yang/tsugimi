# Local MyAnimeList metadata snapshots

C1–C2 · Download a pinned snapshot once for offline catalog research. The default is [Dark Barrier Hub, Anime Dataset 2026 v1](https://www.kaggle.com/datasets/darkbarrierhub/anime-dataset-2026/versions/1). For comparison, the older [Sajid, Anime Dataset 2023 v5](https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset/versions/5) option downloads just the anime CSV. User tables are excluded.

```sh
.venv/bin/python scripts/fetch_mal_bulk.py
.venv/bin/python scripts/fetch_mal_bulk.py --year 2023
```

Each invocation requests at most one archive from Kaggle and follows its download redirect. A verified cache hit makes zero requests. No per-title calls, polling or automatic retries. On rate limiting, stop and respect Retry-After. The script limits response size, requires a single expected ZIP member of known size, checks the extracted SHA-256 and atomically installs it under ignored `.cache/anime-dataset-2026.csv` or `.cache/anime-dataset-2023.csv`. If a checksum fails, investigate the upstream revision and preserve the existing file separately before fetching again. The pinned hashes detect changes after first acquisition.

## Observed coverage on 2026-12-14

| Snapshot | Distinct anime IDs | Nonplaceholder descriptions | Ratings present |
| --- | ---: | ---: | ---: |
| 2026 | 30,763 | 25,717 | 30,182 |
| 2023 | 24,905 | 20,368 | 24,236 |

Read with UTF-8-SIG and a CSV parser. Join `anime_id` only against an unambiguous MyAnimeList anime identity. These counts precede identity matching, age filtering and quality checks. Exclude blank values, UNKNOWN, the missing-description message and text starting with “No synopsis”. Some retained descriptions are brief credits. Ratings are source claims and the archive includes explicit material. Keep both snapshots separate from public serving and judgment data.

Kaggle's [2026 metadata](https://www.kaggle.com/api/v1/datasets/view/darkbarrierhub/anime-dataset-2026) and [2023 metadata](https://www.kaggle.com/api/v1/datasets/view/dbdmobile/myanimelist-dataset) list Open Database and Database Contents licenses. Preserve provenance, embedded credits and uploader attribution. Review underlying synopsis rights, source terms and redistribution obligations before external use. No raw content or user records belong in Git.

## Build the local research index

Use the [Manami archive](anilist.md#offline-anime-pilot) and Python 3.14. After the default download above, run these commands.

```sh
.venv/bin/tsugimi research-index .cache/manami.json.zst --mal .cache/anime-dataset-2026.csv
.venv/bin/tsugimi research-search 'Cowboy Bebop' --k 1
```

The command atomically replaces the private research database. To test a rebuild alongside the pinned ranking snapshot, supply a separate `--root PATH` before both subcommands. The [vector cache](vectors.md) and [ranking replay](ranking-heads.md) verify the original database digest. Omitting --mal rebuilds a metadata-only index. Both modes retain Manami provider links, episodes, production details, related titles, scores and image URLs. Images stay remote. Only the enriched mode joins genres, ratings, synopsis and source attribution. A record must have one AniList ID and one MAL ID, each claimed by only one Manami row. No title guessing. The 2026 input is SHA-256 pinned. A failed build leaves the previous database intact.

The 2026-12-14 run selected 18,749 candidates and matched 16,922. It excluded 436 matches under a conservative research filter for Rx, R+ and conflicting genre signals. Among 18,313 retained works, 16,157 have a source rating, 15,662 have nonplaceholder synopsis text and 13,659 have at least 60 characters. These figures do not establish age suitability or plot accuracy. Public serving remains separate.

Of 2,651 missing descriptions, 1,827 lack an unambiguous match and 824 have a matched record without usable text. The [companion archive](companion.md) supplied no additional nonplaceholder descriptions for those 824 IDs. Only four potential additions surfaced in the older snapshot. No fallback was merged. The [Wikidata links](crosswalk.md) cover 43 of the missing works by AniList ID before identity review. Use [paced acquisition](acquisition.md) for approved supplementary JSON endpoints. A request interval cannot grant bulk access.
