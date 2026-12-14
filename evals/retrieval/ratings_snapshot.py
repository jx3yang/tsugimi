"""Verify the public Cooper Union v1 archive and reduce to one MAL neighborhood."""

import argparse
import hashlib
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from zipfile import ZipFile

from .collaborative import neighbors

DIGEST = "f2cf790539cff9c7ac462d546381493a5748fc22bedaaf3fbf32d2e10294ab62"


def _grouped(rows):
    for uid, group in groupby(rows, key=itemgetter(0)):
        ratings = {}
        repeats = set()
        for _, item, rating in group:
            if item in ratings:
                repeats.add(item)
            ratings[item] = rating
        for item, rating in ratings.items():
            if item not in repeats:
                yield f"{uid:010d}", item, rating


def ratings(archive: Path):
    with ZipFile(archive) as z:
        if (
            z.namelist() != ["rating.csv"]
            or z.getinfo("rating.csv").file_size != 111404899
        ):
            raise ValueError("Unexpected ratings archive")
        with z.open("rating.csv") as f:
            checksum = hashlib.sha256()
            while block := f.read(1024 * 1024):
                checksum.update(block)
            if checksum.hexdigest() != DIGEST:
                raise ValueError("Unexpected rating snapshot")
        with z.open("rating.csv") as f:
            next(f)
            yield from _grouped(tuple(map(int, line.split(b","))) for line in f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--mal-id", required=True, type=int)
    args = p.parse_args()
    result = neighbors(
        ratings(args.archive),
        args.mal_id,
        center="user",
        max_degree=200,
        min_support=50,
        shrinkage=100.0,
        limit=12000,
    )
    print(json.dumps(result))
