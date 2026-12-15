"""Freeze and evaluate full hybrid top-100 reranking on observed suggestions."""

import argparse
import json
import sqlite3
from contextlib import closing
from math import isfinite
from pathlib import Path
from statistics import fmean

from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .feedback import edges
from .focus_data import pack
from .learn import digest
from .lm_student import lines, read, write


def freeze(root, engine):
    data = root / "arms-v1/teacher"
    meta = read(data / "data.json")
    path = root / "fit-v2/rankings.jsonl"
    if (
        digest(path) != meta["source_rankings"]
        or digest(root / "research.sqlite") != meta["catalog"]
        or digest(data / "private.jsonl") != meta["private.jsonl"]
    ):
        raise ValueError("Unmatched catalog or hybrid input")
    ranks = {r["qid"]: r for r in lines(path)}
    result = []
    for s in lines(data / "private.jsonl"):
        r = ranks[s["qid"]]
        ids = r["rankings"]["hybrid"][:100]
        if (
            len(ids) != 100
            or ids[:10] != s["ids"] + s["tail"]
            or r["query"] != s["query"]
            or len({engine.family[i] for i in ids + [s["seed"]]}) != 101
        ):
            raise ValueError("Incomplete or inconsistent slate")
        result.append(
            {
                "qid": s["qid"],
                "seed": s["seed"],
                **pack(engine, s["query"], [s["seed"]], ids, []),
            }
        )
    return result


def rerank(ids, scores):
    if (
        len(ids) != 100
        or len(set(ids)) != 100
        or len(scores) != 100
        or not all(map(isfinite, scores))
    ):
        raise ValueError("Need 100 unique candidates and finite scores")
    order = sorted(range(100), key=scores.__getitem__, reverse=True)
    position = {index: rank for rank, index in enumerate(order)}
    blend = sorted(range(100), key=lambda i: 2 * i + position[i])
    return [ids[i] for i in order], [ids[i] for i in blend]


def audit(root, rows, family, rankings, data):
    manifest = read(data / "manifest.json")
    pool = root / "teacher-export-v6/requests.jsonl"
    if (
        digest(data / "train.jsonl") != manifest["train"]["sha256"]
        or digest(pool) != manifest["teacher"]
    ):
        raise ValueError("Training input drift")
    train = lines(data / "train.jsonl")
    refs = {r["query"]: r["references"] for r in lines(pool)}
    used = {
        family[i]
        for r in train
        for i in r["ids"]
        + (refs[r["query"]] if r["reference"] or r.get("reference_ids") else [])
    }
    if any(family[r["seed"]] in used for r in rows):
        raise ValueError("Training family used as evaluation seed")
    return {
        "teacher_pool": len(refs),
        "pool_by_reference_count": {
            k: sum(len(ids) == k for ids in refs.values()) for k in range(4)
        },
        "top10_slots_seen_in_training": {
            name: sum(family[i] in used for ids in slates for i in ids[:10])
            for name, slates in rankings.items()
        },
        "training_queries": len({r["query"] for r in train}),
        "training_similarity": sum(
            bool(r["reference"] or r.get("reference_ids")) for r in train
        ),
        "candidate_slots_seen_in_training": {
            k: sum(family[i] in used for r in rows for i in r["ids"][:k])
            for k in (10, 100)
        },
        "queries_with_seen_candidates": sum(
            any(family[i] in used for i in r["ids"]) for r in rows
        ),
    }


def report(root, engine, out, rows, data, modes):
    path = out / "inputs.jsonl"
    if lines(path) != rows or not rows or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Changed or duplicate evaluation inputs")
    recipe = data / "q35-point/recipe.json"
    if read(recipe)["manifest"] != digest(data / "manifest.json"):
        raise ValueError("Checkpoint split mismatch")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    rankings = {"hybrid": [r["ids"] for r in rows]}
    for mode in modes:
        pred = read(out / (mode + ".json"))
        if (
            pred["input"] != digest(path)
            or pred["recipe"] != digest(recipe)
            or pred["mode"] != mode
            or pred["scores"].keys() != {r["qid"] for r in rows}
        ):
            raise ValueError("Prediction mismatch")
        orders = [rerank(r["ids"], pred["scores"][r["qid"]]) for r in rows]
        rankings[mode] = [x[0] for x in orders]
        rankings[mode + "_blend"] = [x[1] for x in orders]
    return {
        "queries": len(rows),
        "split": audit(root, rows, engine.family, rankings, data),
        "results": evaluate(rows, rankings, votes, engine.family),
    }


def evaluate(rows, rankings, votes, family):
    result: dict[str, dict] = {}
    baseline = {}
    for name in ["hybrid", *(k for k in rankings if k != "hybrid")]:
        slates = rankings[name]
        values = []
        for r, ids in zip(rows, slates, strict=True):
            if len(ids) != 100 or set(ids) != set(r["ids"]):
                raise ValueError("Candidate set changed")
            supported = {
                family[i] for i, count in votes[r["seed"]].items() if count >= 3
            }
            old = {family[i] for i in r["ids"][:10]} & supported
            new = {family[i] for i in ids[:10]} & supported
            values.append(
                {
                    **metrics(ids, votes[r["seed"]], family),
                    "lost": len(old - new),
                    "added": len(new - old),
                    "entrants": len(set(ids[:10]) - set(r["ids"][:10])),
                }
            )
        result[name] = {k: fmean(v[k] for v in values) for k in values[0]}
        for field in ("lost", "added"):
            result[name][field + "_total"] = sum(v[field] for v in values)
        for k in ("ndcg@10", "recall@10"):
            scores = [v[k] for v in values]
            if name == "hybrid":
                baseline[k] = scores
            else:
                result[name][k + "_delta"] = paired(scores, baseline[k])
    return result


if __name__ == "__main__":
    root = Path(".tsugimi")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--score", action="store_true")
    p.add_argument("--data", type=Path, default=root / "focus-v2")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    modes = ("short", "plots") if args.plots else ("short",)
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        engine = Ranker(db)
        rows = freeze(root, engine)
        if args.score:
            print(
                json.dumps(
                    report(root, engine, args.out, rows, args.data, modes), indent=2
                )
            )
        else:
            args.out.mkdir(mode=0o700)
            write(args.out / "inputs.jsonl", rows)
            print(len(rows), sum(len(r["ids"]) for r in rows))
