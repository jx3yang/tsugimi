"""Freeze short and synopsis cards, training preferences and opposing requests."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from itertools import combinations, product
from pathlib import Path
from random import Random

from tsugimi.recommend import Ranker

from .learn import digest, split
from .listwise import orders
from .lm_student import card, lines, read, write

GENRES = (
    "Action",
    "Adventure",
    "Comedy",
    "Drama",
    "Fantasy",
    "Horror",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Slice of Life",
    "Sports",
    "Supernatural",
    "Suspense",
    "Mecha",
    "School",
    "Music",
)


def snippet(text):
    text = re.sub(r"<[^>]*>|\[Written by[^]]*\]", " ", text or "")
    return " ".join(text.split()[:24])


def pack(engine, query, refs, ids, pairs):
    def plot(i):
        return snippet(engine.works[i].get("description"))

    return {
        "query": query,
        "cards": [card(engine, i) for i in ids],
        "ids": ids,
        "plots": [plot(i) for i in ids],
        "reference": [plot(i) for i in refs],
        "pairs": [[ids.index(a), ids.index(b)] for a, b in pairs],
    }


def contrasts(engine, eligible, tags, n, rng, training):
    by_tag: dict[str, list[int]] = {t: [] for t in GENRES}
    for i in sorted(eligible):
        for g in engine.works[i]["genres"][:5]:
            if g in by_tag:
                by_tag[g].append(i)
    results = []
    for a, b in tags:
        chosen = []
        families = set()
        for inc, exc in ((a, b), (b, a)):
            pool = [i for i in by_tag[inc] if exc not in engine.works[i]["genres"]]
            rng.shuffle(pool)
            group = []
            for i in pool:
                family = engine.family[i]
                if family not in families:
                    group.append(i)
                    families.add(family)
                if len(group) == 4:
                    break
            chosen.append(group)
        left, right = chosen
        if len(left + right) != 8:
            continue
        ids = left + right
        rng.shuffle(ids)
        for inc, exc, pos, neg in ((a, b, left, right), (b, a, right, left)):
            q = (
                f"Recommend {inc} anime without {exc}."
                if training
                else f"I want {inc}. Please avoid {exc}."
            )
            results.append(pack(engine, q, [], ids, product(pos, neg)))
        if len(results) == 2 * n:
            return results
    raise ValueError("Insufficient genre combinations")


def prepare(root, out):
    rng = Random(42)
    db = root / "research.sqlite"
    source = root / "arms-v1/teacher"
    meta = read(source / "data.json")
    if digest(db) != meta["catalog"]:
        raise ValueError("Unexpected catalog")
    for name in ("private.jsonl", "requests.jsonl", "eval.jsonl"):
        if digest(source / name) != meta[name]:
            raise ValueError("Data drift")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Ranker(con)
        cases = lines(source / "private.jsonl")
        evaluation = [
            pack(engine, s["query"], [s["seed"]], orders(s["ids"], s["seed"])[0], [])
            for s in cases
        ]
        if [{"query": r["query"], "cards": r["cards"]} for r in evaluation] != lines(
            source / "eval.jsonl"
        )[::2]:
            raise ValueError("Evaluation inputs changed")
        held, _ = split(lines(root / "benchmark.jsonl"), engine.family)
        block = held | {engine.family[i] for s in cases for i in s["ids"] + s["tail"]}
        export = root / "teacher-export-v6"
        pool = read(export / "data.json")
        if (
            pool["catalog"] != digest(db)
            or pool["requests.jsonl"] != digest(export / "requests.jsonl")
            or pool["benchmark"] != digest(root / "benchmark.jsonl")
        ):
            raise ValueError("Teacher pool drift")
        candidates = [
            r
            for r in lines(export / "requests.jsonl")
            if len(r["references"]) == 1
            and all(engine.family[i] not in block for i in r["ids"] + r["references"])
        ]
        sample = rng.sample(candidates, 64)
        train = []
        for r in sample:
            ids = r["ids"][:]
            rng.shuffle(ids)
            train.append(pack(engine, r["query"], r["references"], ids, r["pairs"]))
        used = block | {
            engine.family[i] for r in sample for i in r["ids"] + r["references"]
        }
        eligible = {
            i
            for i, w in engine.works.items()
            if engine.family[i] not in used
            and i not in engine.upcoming
            and w.get("format") in {"TV", "MOVIE", "ONA", "OVA"}
            and w.get("description")
        }
        tags = list(combinations(GENRES, 2))
        rng.shuffle(tags)
        test = contrasts(engine, eligible, tags[:64], 48, rng, False)
        excluded = {engine.family[i] for r in test for i in r["ids"]}
        twin = contrasts(
            engine,
            {i for i in eligible if engine.family[i] not in excluded},
            tags[64:],
            32,
            rng,
            True,
        )
        groups = {"train": train + twin, "test": test, "eval": evaluation}
        out.mkdir(mode=0o700)
        info = {"teacher": pool["requests.jsonl"]}
        for k, rows in groups.items():
            path = out / f"{k}.jsonl"
            write(path, rows)
            info[k] = {
                "sha256": digest(path),
                "requests": len(rows),
                "plots": sum(bool(t) for r in rows for t in r["plots"]),
                "references": sum(bool(t) for r in rows for t in r["reference"]),
            }
        info["catalog"] = digest(db)
        info["source"] = digest(source / "data.json")
        info["shared_eval_candidates"] = sum(
            engine.family[i] in block for r in train for i in r["ids"]
        )
        (out / "manifest.json").write_text(json.dumps(info, indent=2))
        print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    prepare(Path(".tsugimi"), p.parse_args().out)
