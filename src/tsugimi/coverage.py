"""Project one verified Manami archive for local research, without publishing."""

import re
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .ingest import normalize
from .manami import LICENSE, SOURCE

_ANILIST = re.compile(r"https://anilist.co/anime/([1-9][0-9]{0,9})")
# Conservative exclusions, not an age classifier. Deliberately avoid matching
# substrings like "adult cast" or "entering adulthood".
_EXCLUDED_TAGS = frozenset(
    {
        "18+",
        "r18",
        "r-18",
        "adult",
        "adult audience only",
        "hentai",
        "ecchi",
        "ecchi (nudity)",
        "erotica",
        "pornography",
        "borderline porn",
        "plot with porn",
        "nsfw",
        "explicit sex",
    }
)


class _Season(BaseModel):
    model_config = ConfigDict(strict=True)
    year: int | None = Field(default=None, gt=0, le=9999)


class _Row(BaseModel):
    model_config = ConfigDict(strict=True)
    title: str
    tags: list[str]
    synonyms: list[str]
    animeSeason: _Season
    type: str
    isAdult: bool | None = None


def _project(row: _Row, key: int, tags: list[str]) -> dict:
    aliases = {normalize(t) for t in [row.title, *row.synonyms]}
    return {
        "id": 2 * key,
        "anilist_id": key,
        "kind": "anime",
        "title": row.title.strip(),
        "aliases": sorted(aliases - {""}),
        "year": row.animeSeason.year,
        "format": row.type,
        "genres": [],
        "tags": tags,
        "description": "",
        "source": SOURCE,
        "source_url": f"https://anilist.co/anime/{key}",
        "license_url": LICENSE,
        "classification": "unknown",
        "scope": "local-research",
    }


def select(data: dict) -> tuple[list[dict], dict]:
    """Return unique candidates and per-row counts. Caller supplies read_archive output."""
    rows = data.get("data")
    if not isinstance(rows, list):
        raise TypeError("expected a Manami data array")

    # Count claims before applying filters. A conflicting row must never allow
    # another record to win the same ID by being earlier or more complete.
    claims: Counter[int] = Counter()
    candidates: list[tuple[int, dict]] = []
    excluded: Counter[str] = Counter()
    linked = 0
    for item in rows:
        sources = item.get("sources") if isinstance(item, dict) else None
        if not isinstance(sources, list):
            excluded["invalid"] += 1
            continue
        keys = {
            int(m[1])
            for url in sources
            if isinstance(url, str)
            and (m := _ANILIST.fullmatch(url))
            and int(m[1]) < 2**31
        }
        claims.update(keys)
        linked += bool(keys)
        if not all(isinstance(s, str) for s in sources):
            excluded["invalid"] += 1
            continue
        if not keys:
            excluded["unlinked"] += 1
            continue
        if len(keys) > 1:
            excluded["ambiguous_id"] += 1
            continue
        candidates.append((keys.pop(), item))

    records = []
    for key, item in candidates:
        if claims[key] != 1:
            excluded["duplicate_id"] += 1
            continue
        try:
            row = _Row.model_validate(item)
        except ValidationError:
            excluded["invalid"] += 1
            continue
        if not normalize(row.title) or not row.type.strip():
            excluded["invalid"] += 1
            continue
        tags = {normalize(t) for t in row.tags} - {""}
        if row.isAdult or tags & _EXCLUDED_TAGS:
            excluded["adult_signal"] += 1
            continue
        work = _project(row, key, sorted(tags))
        work["metadata"] = {
            field: item[field]
            for field in (
                "sources",
                "episodes",
                "status",
                "animeSeason",
                "picture",
                "thumbnail",
                "duration",
                "score",
                "studios",
                "producers",
                "relatedAnime",
            )
            if field in item
        }
        records.append(work)

    records.sort(key=lambda r: r["id"])
    return records, {
        "scanned": len(rows),
        "anilist_linked": linked,
        "selected": len(records),
        "excluded": dict(sorted(excluded.items())),
        "with_tags": sum(bool(r["tags"]) for r in records),
        "with_year": sum(r["year"] is not None for r in records),
        "by_format": dict(sorted(Counter(r["format"] for r in records).items())),
    }
