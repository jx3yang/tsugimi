"""Count repeat candidates and verify complete context exclusions by fold."""

import json
import sqlite3
from contextlib import closing

from tsugimi.franchise import families

from .supervision import DB, INPUT, SOURCES, digest, fold_of, lines, load, reserved


def summary(rows, works, family, held, excluded):
    seen = set()
    candidates = []
    edges = set()
    missing = missing_positive = multi = 0
    blocked = excluded | {family[r["seed"]] for r in held}
    for row in rows:
        seed = family[row["seed"]]
        ids = row["ids"]
        groups = {family[i] for i in ids}
        if (
            seed in seen
            or row["fold"] != fold_of(seed)
            or len(ids) != 100
            or len(groups | {seed}) != 101
            or (groups | {seed}) & blocked
        ):
            raise ValueError("Duplicate or held family in fit")
        seen.add(seed)
        candidates.extend(groups)
        active = 0
        for i, g in zip(ids, row["gains"], strict=True):
            present = bool(works[i]["description"].strip())
            missing += not present
            if g > 0:
                edges.add((seed, family[i]))
                active += present
                missing_positive += not present
        if not active:
            raise ValueError("No supported passage")
        multi += active >= 2
    distinct = set(candidates)
    return {
        "seeds": len(seen),
        "candidates": len(candidates),
        "distinct": len(distinct),
        "held_candidate_slots_seen": sum(
            family[i] in distinct for r in held for i in r["ids"]
        ),
        "missing_plots": missing,
        "supported_slots": len(edges),
        "supported_missing_plot": missing_positive,
        "multi": multi,
        "reciprocal_pairs": sum(i < j and (j, i) in edges for i, j in edges),
    }


def main():
    for path, expected in SOURCES.items():
        if digest(path) != expected:
            raise ValueError("Different source")
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        works = {k: json.loads(v) for k, v in db.execute("SELECT id,body FROM works")}
    family = families(list(works.values()))
    base = load()
    excluded = reserved(family)
    print("train", summary(base, works, family, lines(INPUT), excluded))
    for k in range(5):
        held = [r for r in base if r["fold"] == k]
        print(
            "fold",
            k,
            "held",
            len(held),
            summary(load(k), works, family, held, excluded),
        )


if __name__ == "__main__":
    main()
