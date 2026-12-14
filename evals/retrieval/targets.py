"""Known-item plot diagnostics. Only retrieval of the intended ID counts."""

import argparse
import json
import sqlite3
from contextlib import closing
from math import log2
from pathlib import Path
from statistics import fmean

from tsugimi.research import Settings

from .capture import compare


def summarize(ranks: list[int | None]) -> dict:
    return {
        "ranks": ranks,
        "hit@1": ranks.count(1) / len(ranks),
        "hit@10": sum(r is not None and r <= 10 for r in ranks) / len(ranks),
        "ndcg@10": fmean(
            1 / log2(1 + r) if r is not None and r <= 10 else 0 for r in ranks
        ),
    }


def run(database: Path, queries: Path, settings: Settings) -> dict:
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        ranker = settings.ranker(db, database)
        ranks: dict[str, list[int | None]] = {}
        for line in queries.read_text().splitlines():
            row = json.loads(line)
            if row["target"] not in ranker.works:
                raise ValueError("Missing target")
            for name, hits in compare(ranker, row["query"]).items():
                ranks.setdefault(name, []).append(
                    hits.index(row["target"]) + 1 if row["target"] in hits else None
                )
    return {name: summarize(values) for name, values in ranks.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("queries", type=Path)
    p.add_argument("--cross", type=Path)
    p.add_argument("--stem", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            run(
                args.database,
                args.queries,
                Settings("hybrid", cross=args.cross, stem=args.stem),
            ),
            indent=2,
        )
    )
