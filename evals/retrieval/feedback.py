"""Recover direct community suggestions without using them to rank candidates."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from hashlib import file_digest
from math import log2
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from tsugimi.recommend import Ranker
from tsugimi.research import Settings

from .capture import compare

DIGEST = "3c8aa6e52620aa291d99fa8918ba009ccbe713c34ef580a2e0cca0f0c59c5b5a"


def edges(path: Path, engine: Ranker) -> dict[int, dict[int, int]]:
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected suggestion snapshot")
    mapping = {w["mal_id"]: i for i, w in engine.works.items() if w.get("mal_id")}
    result: dict[int, dict[int, int]] = defaultdict(dict)
    with path.open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["recommendation"] != "1" or row["related"] != "0":
                continue
            a = mapping.get(int(row["animeA"]))
            b = mapping.get(int(row["animeB"]))
            if a and b and engine.family[a] != engine.family[b]:
                result[a][b] = max(result[a].get(b, 0), int(row["num_recommenders"]))
    return dict(result)


def recovery(
    ranking: list[int], votes: dict[int, int], family: dict[int, int]
) -> float:
    """nDCG of observed votes by candidate family. Unobserved votes give no gain."""
    gains: dict[int, float] = {}
    for i, v in votes.items():
        key = family[i]
        gains[key] = max(gains.get(key, 0), log2(1 + v))
    ideal = sum(
        g / log2(2 + j) for j, g in enumerate(sorted(gains.values(), reverse=True)[:10])
    )
    if not ideal:
        raise ValueError("No observed suggestions")
    return (
        sum(gains.pop(family[i], 0) / log2(2 + j) for j, i in enumerate(ranking[:10]))
        / ideal
    )


def benchmark(
    engine: Ranker, observed: dict[int, dict[int, int]], cases: list[dict]
) -> dict:
    scores: dict[str, list[float]] = defaultdict(list)
    eligible = 0
    used = []
    weak = []
    clusters: dict[int, list[float]] = defaultdict(list)
    for row in cases:
        if row["split"] != "smoke":
            raise ValueError("Expected synthetic benchmark")
        if row["task"] != "similar" or len(row["references"]) != 1:
            continue
        eligible += 1
        seed = row["references"][0]
        votes = {i: v for i, v in observed.get(seed, {}).items() if v >= 3}
        if len({engine.family[i] for i in votes}) < 5:
            continue
        rankings = compare(engine, row["query"], 10)
        used.append(row["qid"])
        weak.append(
            {
                "qid": row["qid"],
                "reference": seed,
                "votes": votes,
                "source": "svanoo-v2",
                "signal": "observed_recommendations",
                "human_judged": False,
            }
        )
        for name, hits in rankings.items():
            scores[name].append(recovery(hits, votes, engine.family))
        clusters[engine.family[seed]].append(
            scores["hybrid"][-1] - scores["metadata"][-1]
        )
    if not used:
        raise ValueError("No supported cases")
    rng = Random(42)
    groups = list(clusters.values())
    deltas = (
        fmean(v for group in rng.choices(groups, k=len(groups)) for v in group)
        for _ in range(10000)
    )
    cuts = quantiles(deltas, n=40, method="inclusive")
    return {
        "families": len(groups),
        "hybrid_vs_metadata_ci95": [cuts[0], cuts[-1]] if len(groups) > 1 else None,
        "weak": weak,
        "single_reference": eligible,
        "evaluated": len(used),
        "observed_vote_ndcg@10": {n: fmean(s) for n, s in scores.items()},
        "qids": used,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("edges", type=Path)
    p.add_argument("queries", type=Path)
    p.add_argument("--weak", type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Settings("hybrid").ranker(db, args.database)
        result = benchmark(
            engine,
            edges(args.edges, engine),
            list(map(json.loads, args.queries.read_text().splitlines())),
        )
        if args.weak:
            with args.weak.open("x", encoding="utf8") as out:
                for row in result["weak"]:
                    print(json.dumps(row), file=out)
        result["observations"] = sum(len(r["votes"]) for r in result.pop("weak"))
        print(json.dumps(result))
