"""Estimate additional weak supervision with binary suggestions only."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from evals.retrieval.feedback import edges
from evals.retrieval.suggestions import suggestions
from tsugimi.intent import Intent
from tsugimi.research import Settings

from .supervision import DB, INTENTS, SOURCES, digest, lines, load, reserved


def inventory(engine, rows, old, new, excluded):
    blocked = tuple(sorted(excluded))
    report = Counter()
    family = engine.family
    for r in rows:
        if r["category"] != "single":
            continue
        (seed,) = r["references"]
        if family[seed] in excluded:
            raise ValueError("Reserved query")
        if not engine.works[seed]["description"].strip():
            continue
        before = {family[i] for i in old.get(seed, {})} - excluded
        after = {family[i] for i in new.get(seed, set())} - excluded
        if not before | after:
            continue
        plan = Intent("similar", (seed,), excluded_references=blocked)
        ids = [h["id"] for h in engine._rank(plan, "anime", 100, "")]
        groups = {family[i] for i in ids}
        if len(groups) != 100 or groups & excluded or family[seed] in groups:
            raise ValueError("Invalid Hybrid pool")
        covered = {family[i] for i in ids if engine.works[i]["description"].strip()}
        for key, members in (
            ("old", before),
            ("new", after),
            ("union", before | after),
        ):
            n = len(covered & members)
            report[key + "_seeds"] += bool(n)
            report[key + "_slots"] += n
            report[key + "_multi"] += n >= 2
        report["seeds_only_new"] += bool(after & covered) and not before & covered
        report["incremental_slots"] += len((after - before) & covered)
    return dict(report)


def main():
    for path, h in SOURCES.items():
        if digest(path) != h:
            raise ValueError("Unexpected snapshot")
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = Settings("hybrid").ranker(db, DB)
    result = inventory(
        engine,
        lines(INTENTS / "train.jsonl"),
        edges(Path(".cache/ratings/anime_anime.csv"), engine),
        suggestions(Path(".cache/recommendations-2025.csv"), engine),
        reserved(engine.family),
    )
    result["primary_seeds"] = len(load())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
