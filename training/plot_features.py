"""Frozen synopsis-only MiniLM scores for the offline fusion experiment."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from evals.retrieval.feedback import edges
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines
from tsugimi.minilm import REVISION, MiniLM
from tsugimi.recommend import Ranker

from .assets import digest
from .semantic_heads import embed

CATALOG = "55b126ce7812c72c880e3e0b82ae4c4884c988ddf44774f0e6f4282a44398d9c"
TRAIN = "be947532c0ddc9f0c19038aa1839f8aa81b6d28ab4b41f68272d9938d1703abc"
POOLS = "5fab83a3de3330354dbd64eeabc298076cc4a6aa75a5f7a47cce74744d0ce643"


def dataset():
    train = ROOT / "matched-intents-v1/train.jsonl"
    pools = ROOT / "matched-pools-v2/pools.jsonl"
    db = ROOT / "research.sqlite"
    for path, expected in (
        (train, TRAIN),
        (pools, POOLS),
        (INPUT, SOURCE),
        (db, CATALOG),
    ):
        if digest(path) != expected:
            raise ValueError("Wrong snapshot")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        engine = Ranker(conn)
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    dev = lines(INPUT)
    family = engine.family
    held = {family[r["seed"]] for r in dev}
    rows = []
    for intent, pool in zip(lines(train), lines(pools), strict=True):
        if intent["qid"] != pool["qid"] or intent["split"] != "train":
            raise ValueError("Misaligned training pool")
        if intent["category"] != "single":
            continue
        (seed,) = intent["references"]
        ids = pool["ids"]
        if (
            family[seed] in held
            or len(ids) != 100
            or len({family[i] for i in [seed, *ids]}) != 101
        ):
            raise ValueError("Invalid training family")
        support = {family[i] for i, n in votes.get(seed, {}).items() if n >= 3} - held
        if any(family[i] in support for i in ids):
            rows.append({"qid": intent["qid"], "seed": seed, "ids": ids})
    if len(rows) != 695 or len({family[r["seed"]] for r in rows}) != len(rows):
        raise ValueError("Unexpected community coverage")
    return engine, rows, dev, held, votes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    engine, train, dev, _, _ = dataset()
    rows = train + dev
    texts = {
        i: engine.works[i]["description"].strip()
        for row in rows
        for i in [row["seed"], *row["ids"]]
    }
    unique = sorted(set(texts.values()) - {""})
    print("eligible", len(train), "descriptions", len(unique), flush=True)
    dense, n = embed(MiniLM(Path(".cache/minilm")), unique)
    scores = {}
    for row in rows:
        ref = dense[texts[row["seed"]]]
        scores[row["qid"]] = [
            float(ref @ dense[texts[i]]) if texts[i] else None for i in row["ids"]
        ]
    with args.out.open("x") as f:
        json.dump(
            {
                "code": digest(Path(__file__)),
                "encoder": REVISION,
                "catalog": CATALOG,
                "train": TRAIN,
                "pools": POOLS,
                "input": SOURCE,
                "chunks": n,
                "scores": scores,
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
