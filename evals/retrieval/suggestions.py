"""Compare aggregate MAL suggestions with the older vote-count snapshot."""

import argparse
import csv
import io
import json
import os
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from tsugimi.recommend import Ranker

from .feedback import edges

URL = "https://www.kaggle.com/api/v1/datasets/download/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025/datasets%2Frecommendations.csv?datasetVersionNumber=1"
DIGEST = "771991d60f3c4c72fb097d1da0d1a067c2a9bacc9c113b779d30a52c053357a1"
SIZE = 1114091


def _verify(payload: bytes) -> bytes:
    if sha256(payload).hexdigest() != DIGEST:
        raise ValueError("unexpected recommendation checksum")
    return payload


def fetch(path: Path) -> None:
    if path.exists():
        _verify(path.read_bytes())
        return
    with urlopen(URL, timeout=60) as response:
        data = _verify(response.read(SIZE + 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def _ids(engine: Ranker) -> dict[int, int]:
    mapping = {}
    for wid, work in engine.works.items():
        mal = work.get("mal_id")
        if mal is not None:
            if type(mal) is not int or mal <= 0 or mal in mapping:
                raise ValueError("invalid or ambiguous MAL mapping")
            mapping[mal] = wid
    return mapping


def suggestions(path: Path, engine: Ranker) -> dict[int, set[int]]:
    """Preserve direction and membership, with no inferred votes or order."""
    mapping = _ids(engine)
    result: dict[int, set[int]] = defaultdict(set)
    rows = csv.reader(
        io.StringIO(_verify(path.read_bytes()).decode("utf8")), strict=True
    )
    if next(rows, None) != ["mal_id", "recommendation_mal_id"]:
        raise ValueError("invalid recommendation columns")
    for pair in rows:
        if (
            len(pair) != 2
            or not all(re.fullmatch("[1-9][0-9]*", s) for s in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError("invalid MAL pair")
        a, b = (mapping.get(int(s)) for s in pair)
        if a and b and engine.family[a] != engine.family[b]:
            result[a].add(b)
    return dict(result)


def coverage(
    engine: Ranker, baseline: Path, snapshot: Path, queries: Path | None = None
) -> dict:
    new = suggestions(snapshot, engine)
    old = edges(baseline, engine)
    before = {(i, j) for i, targets in old.items() for j in targets}
    after = {(i, j) for i, targets in new.items() for j in targets}
    result: dict = {
        "cross_family_directed_pairs": {
            "2022": len(before),
            "2025": len(after),
            "added": len(after - before),
            "shared": len(before & after),
            "union": len(before | after),
        },
        "seeds": {
            "2022": len(old),
            "2025": len(new),
            "added": len(new.keys() - old.keys()),
            "union": len(old.keys() | new.keys()),
        },
        "added_unordered_pairs": len(
            {tuple(sorted(p)) for p in after} - {tuple(sorted(p)) for p in before}
        ),
    }
    if queries:
        supported = set()
        original = set()
        prior = set()
        count = 0
        for line in queries.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["split"] != "smoke":
                raise ValueError("expected smoke queries")
            if row["task"] != "similar" or len(row["references"]) != 1:
                continue
            count += 1
            seed = row["references"][0]
            if len({engine.family[j] for j in old.get(seed, {})}) >= 5:
                prior.add(row["qid"])
            if len({engine.family[j] for j in new.get(seed, ())}) >= 5:
                supported.add(row["qid"])
            if (
                len({engine.family[j] for j, v in old.get(seed, {}).items() if v >= 3})
                >= 5
            ):
                original.add(row["qid"])
        result["supported_single_reference_queries"] = {
            "eligible": count,
            "2022_votes_ge_3": len(original),
            "2025_presence": len(supported),
            "2022_presence": len(prior),
            "added_presence": len(supported - prior),
            "union_presence": len(supported | prior),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--queries", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        fetch(args.snapshot)
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        print(
            json.dumps(
                coverage(Ranker(db), args.baseline, args.snapshot, args.queries),
                indent=2,
            )
        )
