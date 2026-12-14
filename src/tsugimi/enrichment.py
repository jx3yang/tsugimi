"""Join the pinned MAL snapshot only through unambiguous Manami links."""

import csv
import io
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .coverage import _EXCLUDED_TAGS
from .ingest import normalize

DIGEST = "2c18370bf778b8e09cc5a3c6123a8b4440f3274b7e6a7ef32ea50200bc843854"
SOURCE = "https://www.kaggle.com/datasets/darkbarrierhub/anime-dataset-2026/versions/1"
_MAL = re.compile(r"https://myanimelist\.net/anime/([1-9][0-9]*)")
_AL = re.compile(r"https://anilist\.co/anime/([1-9][0-9]*)")


def _links(data: dict) -> dict[int, int]:
    counts: Counter[int] = Counter()
    pairs = {}
    for row in data["data"]:
        sources = row.get("sources") if isinstance(row, dict) else None
        if not isinstance(sources, list):
            continue
        urls = {s for s in sources if isinstance(s, str)}
        mal = [int(m[1]) for s in urls if (m := _MAL.fullmatch(s))]
        counts.update(mal)
        al = [int(m[1]) for s in urls if (m := _AL.fullmatch(s))]
        if len(mal) == len(al) == 1:
            pairs[al[0]] = mal[0]
    return {key: value for key, value in pairs.items() if counts[value] == 1}


def enrich(works: list[dict], data: dict, path: Path) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected MAL archive digest")
    records = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        key = int(row["anime_id"])
        if key in records:
            raise ValueError("Duplicate MAL record")
        records[key] = row

    links = _links(data)
    matched = excluded = ratings = 0
    retained = []
    for work in works:
        mid = links.get(work["anilist_id"])
        if mid is not None and mid in records:
            row = records[mid]
            matched += 1
            rating = row["Rating"].strip()
            genres = [
                x.strip()
                for x in row["Genres"].split(",")
                if x.strip() and x.strip() != "UNKNOWN"
            ]
            if (
                rating.startswith(("Rx", "R+"))
                or {normalize(g) for g in genres} & _EXCLUDED_TAGS
            ):
                excluded += 1
                continue
            text = row["Synopsis"].strip()
            if text.lower().startswith(
                ("no synopsis", "no description")
            ) or text.lower() in {"unknown", "none", "n/a"}:
                text = ""
            work.update(
                mal_id=mid,
                mal_source=SOURCE,
                mal_rating=rating or None,
                genres=genres,
                description=text,
            )
            ratings += bool(rating)
        retained.append(work)
    works[:] = retained
    return {
        "mal_matches": matched,
        "mal_excluded": excluded,
        "with_rating": ratings,
        "indexed": len(works),
        "with_synopsis": sum(bool(w["description"]) for w in works),
        "with_synopsis_60_chars": sum(len(w["description"]) >= 60 for w in works),
    }
