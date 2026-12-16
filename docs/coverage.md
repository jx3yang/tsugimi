# Anime research coverage

[select](../src/tsugimi/coverage.py) projects a checksum-verified [Manami archive](anilist.md#offline-anime-pilot) into local research candidates. It writes nothing, calls no providers and does not alter the demo or pilot. Candidate status permits only isolated local analysis. Keep raw records out of public serving, external inference and Git. The [enriched research index](mal-bulk.md) supplies features for local [fusion training](ranking-heads.md). Every candidate retains unknown adult classification and a local-research scope. The source has no authoritative classifier or plot synopsis.

## Measurement

With the pinned archive available in .cache, run from the checkout under Python 3.14.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from tsugimi.coverage import select
from tsugimi.manami import read_archive

records, counts = select(read_archive(Path(".cache/manami.json.zst")))
assert counts["selected"] + sum(counts["excluded"].values()) == counts["scanned"]
assert len(set(r["id"] for r in records)) == len(records)
print(counts)
PY
```

The 2026-27 release scan on 2026-12-14 found 41,537 rows and 20,687 with recognized AniList anime links. The following outcomes are mutually exclusive.

| Outcome | Rows |
|---|---:|
| No canonical AniList anime URL | 20,850 |
| More than one AniList ID on a row | 4 |
| Conflicting tag or adult flag | 1,934 |
| Malformed fields or repeated ID across rows | 0 |
| Local research candidates | 18,749 |

Among selected rows, 18,636 have tags and 18,360 have a year. Format counts are 5,446 TV, 4,598 specials, 3,986 films, 3,092 ONA, 1,596 OVA and 31 unknown. This measures source coverage only. No inference about plot quality, safe publication, tag reliability or recommendation quality follows from these totals.

## Rules

Accept exact AniList anime URLs with positive signed 32-bit IDs. Collapse repeated identical links within one record. Count ID claims before filtering metadata and quarantine all conflicting claims. Never reconcile editions by title alone. Local IDs are twice the AniList ID to match the isolated anime pilot. Preserve title spelling and source attribution. Normalize aliases and tags using the same normalization as search. Leave genres and descriptions empty. Never infer genres from tags.

The conservative exclusion list uses exact normalized values, including hentai, pornography, ecchi and adult audience only. A record can be excluded despite being a mainstream work. Absence of a flagged tag is insufficient evidence for a non-adult classification. Keep title-only records visible in coverage counts and measure tag coverage separately. The experimental CLI can use a [separate reference-only subset](ranking-heads.md#reference-lookup) without adding those records to the candidate pool. Validate runtime policy and source rights independently before any deployment.
