"""One-pass signed similarity for one seed in a permitted, local ratings snapshot."""

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from heapq import nlargest
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TextIO

Rating = tuple[str, int, int | None]


def read_ratings(source: TextIO) -> Iterator[Rating]:
    reader = csv.reader(source, strict=True)
    if next(reader, None) != ["user_id", "anime_id", "rating"]:
        raise ValueError("Expected user_id,anime_id,rating")
    for row in reader:
        try:
            user, work, rating = row
            yield user, int(work), int(rating) if rating else None
        except ValueError:
            raise ValueError("Invalid rating row") from None


@dataclass
class _Overlap:
    support: int = 0
    agree: int = 0
    dot: float = 0
    xx: float = 0
    yy: float = 0

    def add(self, x: float, y: float) -> None:
        self.support += 1
        self.agree += int(x * y > 0)
        self.dot += x * y
        self.xx += x * x
        self.yy += y * y

    def score(self, shrinkage: float) -> float:
        return (
            self.dot
            / math.sqrt(self.xx * self.yy)
            * self.support
            / (self.support + shrinkage)
        )


def neighbors(
    rows: Iterable[Rating],
    seed: int,
    *,
    center: str = "midpoint",
    min_support: int = 5,
    max_degree: int = 200,
    shrinkage: float = 10.0,
    limit: int = 20,
) -> dict:
    """Group input by ascending user and emit only aggregate item-level evidence."""
    if (
        any(
            type(n) is not int or n < bound
            for n, bound in ((seed, 1), (min_support, 2), (max_degree, 2), (limit, 1))
        )
        or center not in ("midpoint", "user")
        or not math.isfinite(shrinkage)
        or shrinkage < 0
    ):
        raise ValueError("Invalid similarity settings")
    stats = {"explicit": 0, "missing": 0, "implicit": 0, "over_cap": 0}
    evidence: dict[int, _Overlap] = defaultdict(_Overlap)
    previous = ""
    for user, group in groupby(rows, key=itemgetter(0)):
        if not isinstance(user, str) or not user.strip() or user <= previous:
            raise ValueError("Expected nonempty pseudonyms sorted lexicographically")
        previous = user
        scores: dict[int, int] = {}
        for _, work, rating in group:
            if type(work) is not int or work < 1:
                raise ValueError("Invalid work ID")
            if rating is None:
                stats["missing"] += 1
            elif type(rating) is not int or (rating != -1 and not 1 <= rating <= 10):
                raise ValueError(
                    "Expected an explicit 1–10 score, -1 or a missing value"
                )
            elif rating == -1:
                stats["implicit"] += 1
            else:
                stats["explicit"] += 1
                if len(scores) > max_degree:
                    continue
                if work in scores:
                    raise ValueError("Unexpected duplicate explicit rating")
                scores[work] = rating
        if len(scores) > max_degree:
            stats["over_cap"] += 1
        elif seed in scores:
            if center == "user" and len(scores) < 3:
                continue
            mean = sum(scores.values()) / len(scores) if center == "user" else 5.5
            x = scores.pop(seed) - mean
            if not x:
                continue
            for work, rating in scores.items():
                if rating != mean:
                    evidence[work].add(x, rating - mean)
    ranked = nlargest(
        limit,
        (
            (pair.score(shrinkage), -i)
            for i, pair in evidence.items()
            if pair.support >= min_support
        ),
    )
    return {
        "seed": seed,
        "stats": stats,
        "neighbors": [
            {
                "id": -neg,
                "similarity": score,
                "support": pair.support,
                "agree": pair.agree,
                "disagree": pair.support - pair.agree,
            }
            for score, neg in ranked
            for pair in [evidence[-neg]]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path)
    parser.add_argument("--center", choices=("midpoint", "user"), default="midpoint")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--max-degree", type=int, default=200)
    parser.add_argument("--shrinkage", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    try:
        with args.ratings.open("r", encoding="utf-8-sig", newline="") as source:
            result = neighbors(
                read_ratings(source),
                args.seed,
                center=args.center,
                min_support=args.min_support,
                max_degree=args.max_degree,
                shrinkage=args.shrinkage,
                limit=args.limit,
            )
    except (OSError, ValueError, csv.Error):
        parser.error("Check the local ratings file, row order and settings")
    print(json.dumps(result))
