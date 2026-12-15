"""Recheck a generated training pool by decoding every training comparison."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from tsugimi.ingest import normalize
from tsugimi.recommend import Ranker

from .learn import digest, split
from .lm_student import card, lines, read
from .training_pool import identity


def verify(engine, requests, benchmark, stream):
    held, _ = split(benchmark, engine.family)
    texts = {normalize(r["query"]) for r in benchmark}
    intents = {identity(r, engine.family) for r in benchmark}
    candidates = set()
    counts: Counter = Counter()
    widths: Counter = Counter()
    exposures: Counter = Counter()
    losses: Counter = Counter()
    wins: Counter = Counter()
    total = 0
    for r in requests:
        text = normalize(r["query"])
        key = identity(r, engine.family)
        if key in intents or text in texts or not text:
            raise ValueError("Duplicate request")
        texts.add(text)
        intents.add(key)
        groups = {engine.family[i] for i in r["ids"] + r["references"]}
        if groups & held or len(groups) != 8 + len(r["references"]):
            raise ValueError("Evaluation or repeated family")
        candidates.update(r["ids"])
        counts[r["source"]] += 1
        widths[len(r["references"])] += 1
        lookup = {json.dumps(card(engine, i)): i for i in r["ids"]}
        observed: dict[int, set[int]] = {i: set() for i in r["ids"]}
        truth = {tuple(pair) for pair in r["pairs"]}
        if (
            not truth
            or len(truth) != len(r["pairs"])
            or any((b, a) in truth for a, b in truth)
        ):
            raise ValueError("Empty or contradictory preferences")
        total += len(truth)
        for _ in range(8):
            row = json.loads(next(stream))
            ids = [lookup[json.dumps(c)] for c in row["cards"]]
            pairs = row["pairs"]
            if row["query"] != r["query"] or len(ids) != 8 or set(ids) != set(r["ids"]):
                raise ValueError("Candidate mismatch")
            for slot, i in enumerate(ids):
                observed[i].add(slot)
                exposures[i] += 1
            if (
                len(pairs) != len(truth)
                or {(ids[a], ids[b]) for a, b in pairs} != truth
            ):
                raise ValueError("Preference remapping error")
            for a, b in pairs:
                wins[a] += 1
                losses[b] += 1
        if any(len(positions) != 8 for positions in observed.values()):
            raise ValueError("Missing position")
    if next(stream, None) is not None or any(
        wins[i] != total or losses[i] != total for i in range(8)
    ):
        raise ValueError("Unexpected rows or imbalance")
    return {
        "queries": len(requests),
        "sources": dict(counts),
        "reference_count": dict(widths),
        "distinct_candidates": len(candidates),
        "max_requests_per_candidate": max(exposures.values()) // 8,
        "pairs": total,
        "blocked_families": len(held),
        "per_slot_wins_and_losses": total,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    p.add_argument("--queries", type=Path, default=Path(".tsugimi/benchmark.jsonl"))
    args = p.parse_args()
    meta = read(args.folder / "data.json")
    for name, path in (
        ("catalog", args.database),
        ("benchmark", args.queries),
        ("train.jsonl", args.folder / "train.jsonl"),
        ("requests.jsonl", args.folder / "requests.jsonl"),
    ):
        if digest(path) != meta[name]:
            raise ValueError("Changed audit input")
    with (
        closing(
            sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db,
        (args.folder / "train.jsonl").open() as stream,
    ):
        print(
            json.dumps(
                verify(
                    Ranker(db),
                    lines(args.folder / "requests.jsonl"),
                    lines(args.queries),
                    stream,
                )
            )
        )
