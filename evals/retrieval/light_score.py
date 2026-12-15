"""Replay the released and adapted LightOn models on frozen hybrid results."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from training.light_assets import REVISION
from training.light_lists import replay
from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import audit, evaluate, freeze
from .feedback import edges
from .learn import digest
from .lm_student import lines, read


def report(root, data, source, engine):
    point = root / "scale-point-v1"
    inputs = root / "deep-scale-v1/inputs.jsonl"
    rows = freeze(root, engine)
    manifest = read(source / "manifest.json")
    recipe = read(data / "recipe.json")
    if (
        rows != lines(inputs)
        or manifest["source"] != digest(point / "manifest.json")
        or manifest["teacher"] != digest(root / "teacher-export-v6/data.json")
        or not recipe["train"] == manifest["train"] == digest(source / "train.jsonl")
        or recipe["adapter"] != digest(data / "epoch-2.safetensors")
        or recipe["revision"] != REVISION
        or recipe["code"]["light_lists"] != digest(Path("training/light_lists.py"))
    ):
        raise ValueError("Experiment input mismatch")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    rankings = {"hybrid": [r["ids"] for r in rows]}
    for name in ("base", "tuned"):
        p = read(data / (name + ".json"))
        expected = digest(data / "recipe.json") if name == "tuned" else None
        if (
            p["input"] != digest(inputs)
            or p["checkpoint"] != expected
            or p["recipe"]
            != {
                k: v
                for k, v in recipe.items()
                if k not in ("adapter", "loss", "seconds", "train")
            }
            or p["windows"].keys() != {r["qid"] for r in rows}
        ):
            raise ValueError("Prediction mismatch")
        rankings[name] = [
            [r["ids"][i] for i in replay(p["windows"][r["qid"]])] for r in rows
        ]
    values = {
        name: [
            metrics(ids, votes[r["seed"]], engine.family)
            for ids, r in zip(rankings[name], rows, strict=True)
        ]
        for name in ("base", "tuned")
    }
    return {
        "queries": len(rows),
        "split": audit(root, rows, engine.family, rankings, point),
        "results": evaluate(rows, rankings, votes, engine.family),
        "tuned_minus_base": {
            k: paired([v[k] for v in values["tuned"]], [v[k] for v in values["base"]])
            for k in ("ndcg@10", "recall@10")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    root = Path(".tsugimi")
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        print(json.dumps(report(root, args.data, args.source, Ranker(con)), indent=2))
