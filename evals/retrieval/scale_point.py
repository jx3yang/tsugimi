"""Prepare all audited teacher requests for title and genre training."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from random import Random

from tsugimi.recommend import Ranker

from .learn import digest, split
from .lm_student import card, lines, read, write


def prepare(engine, pool, held):
    if len({r["query"] for r in pool}) != len(pool) or len(pool) < 10000:
        raise ValueError("Expected at least 10,000 distinct queries")
    rows = []
    for r in pool:
        ids = r["ids"]
        groups = [engine.family[i] for i in ids + r["references"]]
        if (
            len(ids) != 8
            or len(set(groups)) != len(groups)
            or held.intersection(groups)
            or not r["pairs"]
            or r["source"] != "gpt-6.3-astra"
        ):
            raise ValueError("Invalid training list or held-out family")
        # The original trainer alternates evidence modes. Empty evidence
        # fields guarantee identical short prompts in both epochs.
        rows.append(
            {
                "query": r["query"],
                "ids": ids,
                "cards": [card(engine, i) for i in ids],
                "reference_ids": r["references"],
                "reference": [],
                "plots": [""] * 8,
                "pairs": [[ids.index(a), ids.index(b)] for a, b in r["pairs"]],
            }
        )
    Random(42).shuffle(rows)
    return rows


def build(root, out):
    data = root / "teacher-export-v6"
    meta = read(data / "data.json")
    db = root / "research.sqlite"
    benchmark = root / "benchmark.jsonl"
    pool = data / "requests.jsonl"
    for k, path in (
        ("catalog", db),
        ("benchmark", benchmark),
        ("requests.jsonl", pool),
    ):
        if meta[k] != digest(path):
            raise ValueError("Source drift")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Ranker(con)
        held, _ = split(lines(benchmark), engine.family)
        rows = prepare(engine, lines(pool), held)
    out.mkdir(mode=0o700)
    path = out / "train.jsonl"
    write(path, rows)
    manifest = {
        "train": {
            "sha256": digest(path),
            "requests": len(rows),
            "pairs": sum(len(r["pairs"]) for r in rows),
        },
        "teacher": digest(pool),
        "catalog": digest(db),
        "benchmark": digest(benchmark),
        "held_families": len(held),
        "evidence": "short",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    build(Path(".tsugimi"), p.parse_args().out)
