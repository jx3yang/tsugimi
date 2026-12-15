"""Replay a frozen model on additional families with binary suggestion evidence."""

import argparse
import json
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from functools import partial
from importlib import import_module
from pathlib import Path

from tsugimi.research import Settings

from .colikes import load
from .feedback import recovery
from .learn import digest, rerank, split
from .suggestions import suggestions


def select(rows: list[dict], family: dict, graph: dict, prior: set[int]) -> list[dict]:
    seen = prior.copy()
    selected = []
    for row in rows:
        seed = row["references"][0]
        if family[seed] in seen or len({family[i] for i in graph.get(seed, ())}) < 5:
            continue
        seen.add(family[seed])
        selected.append(row)
    return selected


def fallback(
    hybrid: list[int], learned: list[int], support: Callable[[int], int]
) -> list[int]:
    return learned if any(map(support, hybrid)) else hybrid


def run(
    database: Path, folder: Path, queries: Path, audience: Path, snapshot: Path
) -> dict:
    model = json.loads((folder / "model.json").read_text())
    if model["queries"] != digest(queries) or model["inputs"] != {
        "catalog": digest(database),
        "vectors": digest(database.with_name("vectors.npz")),
        "audience": digest(audience),
    }:
        raise ValueError("Expected original training inputs")
    if digest(folder / "rankings.jsonl") != model["rankings_sha256"]:
        raise ValueError("Changed rankings")
    index = load(audience, database)
    scores: dict[str, list[float]] = defaultdict(list)
    excluded = {
        row["qid"]
        for row in map(json.loads, (folder / "rankings.jsonl").read_text().splitlines())
    }
    cold = 0
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Settings("hybrid").ranker(db, database)
        graph = suggestions(snapshot, engine)
        held, rows = split(
            list(map(json.loads, queries.read_text().splitlines())), engine.family
        )
        prior = {
            engine.family[r["references"][0]] for r in rows if r["qid"] in excluded
        }
        if len(held) != model["blocked_families"] or len(prior) != model["evaluated"]:
            raise ValueError("Expected original evaluation groups")
        for row in select(rows, engine.family, graph, prior):
            seed = row["references"][0]
            result = engine.query(row["query"], "anime", 100)
            if result.get("references") != [seed] or result.get("unresolved"):
                raise ValueError("Changed resolution")
            base = [h["id"] for h in result["hits"]]
            learned = [
                h["id"]
                for h in rerank(
                    engine, result, model["models"]["collaborative"]["weights"], index
                )
            ]
            safe = fallback(base, learned, partial(index.support, seed))
            cold += int(safe is base)
            for name, ids in (
                ("hybrid", base),
                ("collaborative", learned),
                ("fallback", safe),
            ):
                scores[name].append(
                    recovery(ids, dict.fromkeys(graph[seed], 1), engine.family)
                )
    np = import_module("numpy")
    n = len(scores["hybrid"])
    if n < 2:
        raise ValueError("Insufficient transfer sample")
    draws = np.random.default_rng(42).integers(n, size=(10000, n))
    metrics = {}
    for name, values in scores.items():
        delta = np.asarray(values) - scores["hybrid"]
        metrics[name] = {
            "binary_ndcg@10": float(np.mean(values)),
            "delta_ci95": np.quantile(
                delta[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return {
        "queries": n,
        "cold": cold,
        "metrics": metrics,
        "model": digest(folder / "model.json"),
        "snapshot": digest(snapshot),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("database", "folder", "queries", "audience", "snapshot"):
        p.add_argument(field, type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
