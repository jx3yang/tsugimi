"""Replay two or more student runs on one frozen evaluation split."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.recommend import Ranker

from .learn import digest
from .lm_student import assess, read


def delta(tuned: dict, baseline: dict) -> dict:
    return {
        name: tuned[name] - value if value is not None else None
        for name, value in baseline.items()
    }


def compare(
    engine: Ranker, database: Path, graph: Path, runs: list[tuple[Path, Path]]
) -> dict:
    if len(runs) < 2 or len({run.resolve() for _, run in runs}) != len(runs):
        raise ValueError("Provide at least two distinct student runs")
    shared: dict = {}
    results = []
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
        report = assess(engine, database, data, predictions, graph)
        if report != read(run / "metrics.json"):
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
