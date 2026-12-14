"""Aggregate co-likes on the private Cooper Union research snapshot."""

import argparse
import math
import os
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import file_digest
from importlib import import_module
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from .ratings_snapshot import DIGEST, ratings

MINIMUM = 10
RECIPE = f"{DIGEST}:explicit-8:degree-200:min-{MINIMUM}:v1"


def _digest(database):
    with database.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _mapping(database):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        pairs = list(
            db.execute(
                "SELECT json_extract(body,'$.mal_id'),id FROM works WHERE json_extract(body,'$.mal_id') IS NOT NULL"
            )
        )
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("Ambiguous catalog IDs")
    return mapping


def _profiles(archive, mapping):
    for _, group in groupby(ratings(archive), key=itemgetter(0)):
        liked = []
        degree = 0
        for _, mal, rating in group:
            if rating != -1 and not 1 <= rating <= 10:
                raise ValueError("Invalid explicit score")
            if rating >= 1:
                degree += 1
            if degree <= 200 and rating >= 8 and mal in mapping:
                liked.append(mapping[mal])
        if degree <= 200 and liked:
            yield liked


def build(database: Path, archive: Path, target: Path) -> None:
    np = import_module("numpy")
    if target.exists():
        raise FileExistsError(target)
    digest = _digest(database)
    mapping = _mapping(database)
    likes: Counter[int] = Counter()
    for profile in _profiles(archive, mapping):
        likes.update(profile)
    ids = sorted(i for i, n in likes.items() if n >= MINIMUM)
    if not 1 <= len(ids) <= 12000:
        raise ValueError("Unsupported co-like vocabulary size")
    print(f"{len(ids)} supported works", flush=True)
    cells = np.zeros((len(ids), len(ids)), dtype=np.uint32)
    positions = {i: j for j, i in enumerate(ids)}
    for profile in _profiles(archive, mapping):
        active = [positions[i] for i in profile if i in positions]
        if len(active) >= 2:
            cells[np.ix_(active, active)] += 1
    np.fill_diagonal(cells, 0)
    cells[cells < MINIMUM] = 0
    print(f"{np.count_nonzero(cells) // 2} supported pairs", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent) as f:
        np.savez_compressed(
            f,
            ids=np.array(ids, dtype=np.int64),
            likes=np.array([likes[i] for i in ids], dtype=np.uint32),
            cells=cells,
            recipe=RECIPE,
            database=digest,
        )
        f.flush()
        del cells
        load(Path(f.name), database)
        os.link(f.name, target)


class CoLikes:
    def __init__(self, ids, likes, cells):
        self._positions = {int(i): j for j, i in enumerate(ids)}
        self._likes = likes
        self._cells = cells

    def support(self, i: int, j: int) -> int:
        a, b = self._positions.get(i), self._positions.get(j)
        if a is None or b is None:
            return 0
        return int(self._cells[a, b])

    def score(self, i: int, j: int) -> float:
        count = self.support(i, j)
        if not count:
            return 0.0
        first = int(self._likes[self._positions[i]])
        second = int(self._likes[self._positions[j]])
        return count / math.sqrt(first * second) * count / (count + 50)


def load(path: Path, database: Path) -> CoLikes:
    np = import_module("numpy")
    try:
        with np.load(path, allow_pickle=False) as z:
            if (
                z["database"].item() != _digest(database)
                or z["recipe"].item() != RECIPE
            ):
                raise ValueError("Stale co-like cache")
            ids, likes, cells = z["ids"], z["likes"], z["cells"]
        n = len(ids)
    except (EOFError, BadZipFile, TypeError, KeyError) as exc:
        raise ValueError("Invalid co-like archive") from exc
    if (
        not 1 <= n <= 12000
        or ids.shape != (n,)
        or ids.dtype != np.int64
        or not np.all(ids[:-1] < ids[1:])
        or not set(ids) <= set(_mapping(database).values())
        or likes.shape != (n,)
        or likes.dtype != np.uint32
        or np.any(likes < MINIMUM)
        or cells.shape != (n, n)
        or cells.dtype != np.uint32
        or np.any(cells.diagonal())
    ):
        raise ValueError("Invalid co-like index")
    for start in range(0, n, 256):
        block = cells[start : start + 256]
        if (
            not np.array_equal(block, cells.T[start : start + 256])
            or np.any(block > likes)
            or np.any((block > 0) & (block < MINIMUM))
        ):
            raise ValueError("Invalid co-like support")
    return CoLikes(ids, likes, cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    build(args.database, args.archive, args.target)
