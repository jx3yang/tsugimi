"""Remove metadata and all adjustments from the shared-card hybrid."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import groupby
from math import isfinite, log2
from pathlib import Path
from statistics import fmean

from tsugimi.minilm import REVISION
from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import freeze
from .feedback import edges
from .jina_snapshot import INPUT, MANIFEST, ROOT, SOURCE
from .learn import digest
from .lm_student import lines, read


def rank(ids, values):
    if len(set(ids)) != len(ids) or not all(map(isfinite, values)):
        raise ValueError("Invalid slate")
    # Never let the original retrieval order break ties.
    return [
        i for i, _ in sorted(zip(ids, values, strict=True), key=lambda x: (-x[1], x[0]))
    ]


def expected(ids, scores, votes, family):
    """Marginalize uniform random tie breaking within every equal-score group."""
    gains: dict[int, float] = {}
    for i, count in votes.items():
        if count >= 3:
            f = family[i]
            gains[f] = max(gains.get(f, 0), log2(1 + count))
    ideal = sum(
        x / log2(i + 2) for i, x in enumerate(sorted(gains.values(), reverse=True)[:10])
    )
    dcg = hits = 0.0
    pos = 0
    for _, group in groupby(ids, key=scores.__getitem__):
        values = [gains.get(family[i], 0.0) for i in group]
        end = min(pos + len(values), 10)
        dcg += fmean(values) * sum(1 / log2(i + 2) for i in range(pos, end))
        hits += (end - pos) * fmean(v > 0 for v in values)
        pos = end
        if pos == 10:
            break
    return {"ndcg@10": dcg / ideal, "recall@10": hits / len(gains)}


def report(engine, path):
    data = read(path)
    rows = freeze(ROOT, engine)
    if (
        digest(INPUT) != SOURCE
        or rows != lines(INPUT)
        or data["input"] != SOURCE
        or data["manifest"] != MANIFEST
        or data["revision"] != REVISION
        or set(data["components"]) != {r["qid"] for r in rows}
    ):
        raise ValueError("Mismatched control data")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    results: dict[str, list[dict]] = {}
    ties = 0
    for row in rows:
        ids, qid = row["ids"], row["qid"]
        parts = data["components"][qid]
        scores = {
            "embedding": [x["embedding"] for x in parts],
            "metadata": [x["metadata"] for x in parts],
            "embedding_adjusted": [x["embedding"] + x["adjustment"] for x in parts],
            "hybrid": [x["metadata"] + x["embedding"] + x["adjustment"] for x in parts],
        }
        if data["scores"][qid] != scores["hybrid"]:
            raise ValueError("Unmatched components")
        for method, values in scores.items():
            order = rank(ids, values)
            support = votes[row["seed"]]
            results.setdefault(method, []).append(
                metrics(order, support, engine.family)
            )
            if method == "embedding":
                mapping = dict(zip(ids, values, strict=True))
                ties += int(mapping[order[9]] == mapping[order[10]])
                results.setdefault("expected_embedding", []).append(
                    expected(order, mapping, support, engine.family)
                )
    keys = ("ndcg@10", "recall@10")
    return {
        "queries": len(rows),
        "ties_at_10": ties,
        "means": {
            name: {k: fmean(m[k] for m in measures) for k in keys}
            for name, measures in results.items()
        },
        "embedding_minus_hybrid": {
            k: paired(
                [m[k] for m in results["embedding"]], [m[k] for m in results["hybrid"]]
            )
            for k in keys
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("details", type=Path)
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(json.dumps(report(Ranker(db), p.parse_args().details), indent=2))
