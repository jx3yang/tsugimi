"""Replay two or more student runs on one frozen evaluation split."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from tsugimi.recommend import Ranker

from .learn import digest
from .lm_student import assess, read


def delta(tuned: dict, baseline: dict) -> dict:
    return {
        name: tuned[name] - value if value is not None else None
        for name, value in baseline.items()
    }


def paired(first: list[float], second: list[float]) -> dict | None:
    diffs = [a - b for a, b in zip(first, second, strict=True)]
    if not diffs:
        return None
    rng = Random(42)
    cuts = quantiles(
        (fmean(rng.choices(diffs, k=len(diffs))) for _ in range(10000)),
        n=40,
        method="inclusive",
    )
    return {
        "queries": len(diffs),
        "mean": fmean(diffs),
        "ci95": [cuts[0], cuts[-1]],
        "wins": sum(x > 0 for x in diffs),
        "losses": sum(x < 0 for x in diffs),
    }


def compare(
    engine: Ranker, database: Path, graph: Path, runs: list[tuple[Path, Path]]
) -> dict:
    if len(runs) < 2 or len({run.resolve() for _, run in runs}) != len(runs):
        raise ValueError("Provide at least two distinct student runs")
    shared: dict = {}
    results = []
    scores = {}
    for data, run in runs:
        recipe = read(run / "run.json")
        predictions = run / "predictions.json"
        saved = read(predictions)
        if "hybrid" in saved:
            raise ValueError("Predictions cannot override the hybrid baseline")
        if (
            saved["checkpoint"] != digest(run / "run.json")
            or recipe["adapter"] != digest(run / "adapter.safetensors")
            or recipe["train"] != digest(data / "train.jsonl")
            or recipe["train"] != saved["train"]
        ):
            raise ValueError(f"Checkpoint or training input mismatch in {run}")
        # Recompute against the same vote graph. Prediction hashes alone do
        # not identify teacher answers or the held-out titles in slots 9–10.
        report = assess(engine, database, data, predictions, graph, per_query=True)
        scores[str(run)] = report.pop("per_query")
        archived = read(run / "metrics.json")
        # Original checkpoints predate Recall@K. Compare all fields they recorded.
        replay = report
        if not any(
            k.startswith("recall@")
            for metrics in archived.get("metrics", {}).values()
            for k in metrics
        ):
            replay = {
                **report,
                "metrics": {
                    name: {
                        k: v for k, v in values.items() if not k.startswith("recall@")
                    }
                    for name, values in report["metrics"].items()
                },
            }
        if replay != archived:
            raise ValueError(f"Metrics replay mismatch in {run}")
        metrics = report["metrics"]
        inputs = {
            name: digest(data / name) if (data / name).exists() else None
            for name in (
                "eval.jsonl",
                "private.jsonl",
                "left.jsonl",
                "right.jsonl",
                "left.json",
                "right.json",
            )
        }
        current = {
            "inputs": inputs,
            "queries": report["queries"],
            "teacher_queries": report["teacher_queries"],
            "teacher_pairs": report["teacher_pairs"],
            "hybrid": metrics["hybrid"],
        }
        if shared and current != shared:
            raise ValueError(f"Different evaluation split or labels in {data}")
        shared = current
        results.append(
            {
                "run": str(run),
                "train": recipe["train"],
                "model": recipe["model"],
                "revision": recipe["revision"],
                "readout": recipe["readout"],
                "base": metrics["base"],
                "tuned": metrics["tuned"],
                "delta_vs_hybrid": delta(metrics["tuned"], metrics["hybrid"]),
                "delta_vs_base": delta(metrics["tuned"], metrics["base"]),
            }
        )
    return {
        **shared,
        "catalog": digest(database),
        "graph": digest(graph),
        "runs": results,
        "paired": [
            {
                "first": a,
                "second": b,
                "first_minus_second": {
                    k: paired(v, scores[b][k]) for k, v in scores[a].items()
                },
            }
            for a, b in combinations(scores, 2)
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        metavar=("DATA", "RUN"),
        type=Path,
        action="append",
        nargs=2,
        required=True,
    )
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    p.add_argument("--graph", type=Path, default=Path(".cache/ratings/anime_anime.csv"))
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        print(
            json.dumps(
                compare(Ranker(db), args.database, args.graph, args.run), indent=2
            )
        )
