"""Create independent, blind review queues with extra community candidates."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.recommend import Ranker

from .feedback import edges
from .learn import digest, split
from .research_review import _read, prepare
from .teacher import Pair


def missing(
    votes: dict[int, int], family: dict[int, int], retrieved: set[int]
) -> set[int]:
    seen = {family[i] for i in retrieved}
    selected = set()
    for i in sorted(votes, key=lambda i: (-votes[i], i)):
        if votes[i] >= 3 and family[i] not in seen:
            selected.add(i)
            seen.add(family[i])
            if len(selected) == 3:
                break
    return selected


def build(database: Path, run: Path, folder: Path, graph: Path, queries: Path) -> dict:
    model = json.loads((run / "model.json").read_text())
    if (
        model["inputs"]["catalog"] != digest(database)
        or model["queries"] != digest(queries)
        or model["source"] != digest(graph)
    ):
        raise ValueError("Changed review inputs")
    rankings = run / "rankings.jsonl"
    if digest(rankings) != model["rankings_sha256"]:
        raise ValueError("Changed rankings")
    cases, ranks = _read(rankings)
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Ranker(db)
        observed = edges(graph, engine)
        _, rows = split(
            list(map(json.loads, queries.read_text().splitlines())), engine.family
        )
        refs = {r["qid"]: r for r in rows}
        extras = {}
        for c in cases:
            row = refs[c.qid]
            seed = row["references"][0]
            retrieved = {i for method in ranks.values() for i in method[c.qid]}
            if c.query != row["query"] or any(
                engine.family[i] == engine.family[seed] for i in retrieved
            ):
                raise ValueError("Invalid query or self-recommendation")
            extras[c.qid] = missing(observed[seed], engine.family, retrieved)
    folder.mkdir(mode=0o700)
    for name, shuffle in (("first", 42), ("second", 43)):
        count = prepare(database, rankings, folder / name, seed=shuffle, extras=extras)
    with (folder / "teacher-input.jsonl").open("x") as out:
        for card in map(
            json.loads, (folder / "first" / "pool.jsonl").read_text().splitlines()
        ):
            qid = card["qid"]
            pair = Pair(
                qid=qid,
                query=card["query"],
                references=refs[qid]["references"],
                work_id=card["work_id"],
            )
            print(pair.model_dump_json(), file=out)
    return {
        "queries": len(cases),
        "cards_per_reviewer": count,
        "added": sum(map(len, extras.values())),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("database", "run", "folder", "graph", "queries"):
        p.add_argument(field, type=Path)
    print(json.dumps(build(**vars(p.parse_args()))))
