"""Join independent evidence for review without writing human grades."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.enrich import digest
from tsugimi.recommend import Ranker

from .feedback import edges


def triage(
    engine: Ranker, observed: dict, overlap: dict, teacher: list[dict], version: str
) -> list[dict]:
    by_mal = {r["id"]: r for r in overlap["neighbors"]}
    results = []
    for row in teacher:
        if (
            row["provenance"]["catalog_sha256"] != version
            or len(row["references"]) != 1
        ):
            raise ValueError("Expected matching catalog and one reference")
        seed = row["references"][0]
        if engine.works[seed].get("mal_id") != overlap["seed"]:
            raise ValueError("Wrong rating neighborhood")
        target = row["work_id"]
        votes = observed.get(seed, {}).get(target)
        pair = by_mal.get(engine.works[target].get("mal_id"), {})
        flags = []
        if engine.family[seed] == engine.family[target]:
            flags.append("same_family")
        if row["grade"] is None:
            flags.append("teacher_abstained")
        if votes and votes >= 3 and row["grade"] == 0:
            flags.append("teacher_disagrees_with_votes")
        if votes and votes >= 3 and pair.get("similarity", 0) < 0:
            flags.append("ratings_diverge_from_votes")
        results.append(
            {
                "qid": row["qid"],
                "work_id": target,
                "reference": seed,
                "votes": votes,
                "rating_similarity": pair.get("similarity"),
                "support": pair.get("support"),
                "teacher_grade": row["grade"],
                "flags": flags,
                "human_grade": None,
            }
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "recommendations", "overlap", "teacher"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Ranker(db)
        for record in triage(
            engine,
            edges(args.recommendations, engine),
            json.loads(args.overlap.read_text()),
            list(map(json.loads, args.teacher.read_text().splitlines())),
            digest(args.database),
        ):
            print(json.dumps(record))
