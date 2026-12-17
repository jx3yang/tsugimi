"""Reconstruct supervision from raw files without fitting."""

import csv
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from tsugimi.recommend import Ranker

if not __debug__:
    raise RuntimeError("Audits require Python assertions")

ROOT = Path(".tsugimi")
RAW = Path(".cache/ratings")


def read(path):
    return [json.loads(x) for x in (ROOT / path).read_text().splitlines()]


def labels(engine, include):
    family = engine.family
    links = {w["mal_id"]: i for i, w in engine.works.items() if w.get("mal_id")}
    targets: dict[int, dict[int, float]] = defaultdict(dict)
    with (RAW / "anime_anime.csv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = links.get(int(r["animeA"]))
            if (
                key is None
                or key not in include
                or (r["recommendation"], r["related"]) != ("1", "0")
            ):
                continue
            dest = links.get(int(r["animeB"]))
            n = int(r["num_recommenders"])
            if dest and family[dest] != family[key] and n >= 3:
                old = targets[key].get(family[dest], 0)
                targets[key][family[dest]] = max(old, math.log2(1 + n))
    return targets


def splits(engine, dev):
    family = engine.family
    reserved = {family[r["seed"]] for r in dev}
    for name in ("validation", "test"):
        reserved.update(
            family[i]
            for r in read(f"matched-intents-v1/{name}.jsonl")
            for i in r["references"]
        )
    source = {
        r["qid"]: r["references"][0]
        for r in read("matched-intents-v1/train.jsonl")
        if r["category"] == "single"
    }
    truth = labels(engine, set(source.values()))
    base = read("supervision-v1/train.jsonl")
    for k in range(-1, 5):
        name = "train" if k < 0 else f"fit-{k}"
        rows = read(f"supervision-v1/{name}.jsonl")
        held = reserved | {family[r["seed"]] for r in base if r["fold"] == k}
        assert len(rows) == len({family[r["seed"]] for r in rows})
        for row in rows:
            seed = row["seed"]
            assert source[row["qid"]] == seed
            fk = (
                int.from_bytes(
                    hashlib.sha256(b"42:" + str(family[seed]).encode()).digest()
                )
                % 5
            )
            assert row["fold"] == fk and fk != k
            groups = [family[i] for i in row["ids"]]
            assert len(groups) == 100 and len({family[seed], *groups}) == 101
            assert not held.intersection([family[seed], *groups])
            gains = [truth[seed].get(i, 0.0) for i in groups]
            assert gains == row["gains"]
            assert engine.works[seed]["description"].strip()
            assert any(
                g and engine.works[i]["description"].strip()
                for i, g in zip(row["ids"], gains, strict=True)
            )
        print(
            name,
            len(rows),
            len(held),
            sum(g > 0 for r in rows for g in r["gains"]),
            flush=True,
        )


if __name__ == "__main__":
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        e = Ranker(db)
    dev = read("deep-scale-v1/inputs.jsonl")
    splits(e, dev)
