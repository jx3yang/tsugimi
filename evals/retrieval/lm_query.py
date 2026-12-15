"""Rerank eight results locally using the saved Qwen3 student adapter."""

import argparse
import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.research import Settings

from .listwise import decode, orders, preserve
from .listwise_metrics import compare
from .lm_student import card, read, write


def query(args) -> dict:
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Settings("hybrid").ranker(db, args.database)
        result = engine.query(args.query, "anime", 8)
        ids = [h["id"] for h in result["hits"]]
        groups = {engine.family[i] for i in ids}
        refs = {engine.family[i] for i in result.get("references", [])}
        if result.get("unresolved") or len(groups) != 8 or refs & groups:
            raise ValueError(
                "Expected a resolved request and eight distinct candidate families"
            )
        permutations = orders(ids, 42)
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "request.jsonl", Path(tmp) / "predictions.json"
            write(
                source,
                [
                    {"query": args.query, "cards": [card(engine, i) for i in order]}
                    for order in permutations
                ],
            )
            subprocess.run(
                [
                    args.python,
                    "-m",
                    "training.student",
                    "predict",
                    args.data,
                    args.run,
                    "--request",
                    source,
                    "--output",
                    target,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            outputs = read(target)["tuned"]
        ballots = [
            decode(" ".join(answer), order)
            for answer, order in zip(outputs, permutations, strict=True)
        ]
        metrics = compare(ids, ballots, {}, engine.family)
        ranked = preserve(ids, metrics["consensus"], engine.upcoming)
        return {
            "query": args.query,
            "tau": metrics["mean_pairwise_kendall_tau"],
            "hits": [
                {
                    "id": i,
                    "title": engine.works[i]["title"],
                    "hybrid_rank": ids.index(i) + 1,
                    "upcoming": i in engine.upcoming,
                }
                for i in ranked
            ],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("query")
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    p.add_argument("--python", type=Path, default=Path(".cache/student-env/bin/python"))
    print(json.dumps(query(p.parse_args()), indent=2))
