"""Compare the full-pool ListMLE and pointwise runs with identical retrieval."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from training.list_groups import combine
from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import audit, evaluate, freeze, rerank
from .feedback import edges
from .learn import digest
from .lm_student import lines, read


def report(root, data, engine):
    point = root / "scale-point-v1"
    previous = root / "deep-scale-v1"
    inputs = previous / "inputs.jsonl"
    rows = freeze(root, engine)
    m = read(data / "manifest.json")
    recipe = read(data / "recipe.json")
    pred = read(data / "predictions.json")
    baseline = read(previous / "short.json")
    if (
        rows != lines(inputs)
        or m["source"] != digest(point / "manifest.json")
        or m["teacher"] != digest(root / "teacher-export-v6/data.json")
        or m["train"] != digest(data / "train.jsonl")
        or recipe["manifest"] != digest(data / "manifest.json")
        or recipe["adapter"] != digest(data / "epoch-2.safetensors")
        or pred["groups"] != digest(Path("training/list_groups.py"))
        or pred["recipe"] != digest(data / "recipe.json")
        or baseline["recipe"] != digest(point / "q35-point/recipe.json")
        or baseline["mode"] != "short"
        or not pred["input"] == baseline["input"] == digest(inputs)
        or not pred["logits"].keys()
        == baseline["scores"].keys()
        == {r["qid"] for r in rows}
    ):
        raise ValueError("Evaluation inputs or predictions changed")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    rankings = {"hybrid": [r["ids"] for r in rows]}
    for name, scores in (
        ("point", baseline["scores"]),
        ("list", {q: combine(q, z) for q, z in pred["logits"].items()}),
    ):
        orders = [rerank(r["ids"], scores[r["qid"]]) for r in rows]
        rankings[name] = [order[0] for order in orders]
        rankings[name + "_blend"] = [order[1] for order in orders]
    values = {
        name: [
            metrics(ids, votes[r["seed"]], engine.family)
            for ids, r in zip(rankings[name], rows, strict=True)
        ]
        for name in ("list", "point")
    }
    return {
        "queries": len(rows),
        "split": audit(root, rows, engine.family, rankings, point),
        "results": evaluate(rows, rankings, votes, engine.family),
        "list_minus_point": {
            k: paired([v[k] for v in values["list"]], [v[k] for v in values["point"]])
            for k in ("ndcg@10", "recall@10")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    root = Path(".tsugimi")
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        print(json.dumps(report(root, args.data, Ranker(con)), indent=2))
