"""Evaluate native full-context and pointwise rerankers on the frozen top 100."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean

from training.ranker_assets import MODELS
from tsugimi.recommend import Ranker

from .ceiling import metrics
from .deep_rerank import evaluate, freeze, rerank
from .feedback import edges
from .learn import digest
from .lm_student import lines, read


def compare(rows, predictions):
    rankings = {"hybrid": [r["ids"] for r in rows]}
    for mode, scores in predictions.items():
        if scores.keys() != {r["qid"] for r in rows}:
            raise ValueError("Unmatched query IDs")
        pairs = [rerank(r["ids"], scores[r["qid"]]) for r in rows]
        rankings[mode] = [p[0] for p in pairs]
        rankings[mode + "_blend"] = [p[1] for p in pairs]
    stability = {}
    if "reverse" in predictions:
        both = list(zip(rankings["forward"], rankings["reverse"], strict=True))
        stability = {
            "same_winner": sum(a[0] == b[0] for a, b in both),
            "mean_shared_top10": fmean(len(set(a[:10]) & set(b[:10])) for a, b in both),
        }
        orders = [
            rerank(r["ids"], [-a.index(i) - b.index(i) for i in r["ids"]])
            for r, (a, b) in zip(rows, both, strict=True)
        ]
        rankings["rank_mean"] = [p[0] for p in orders]
        rankings["rank_mean_blend"] = [p[1] for p in orders]
    return rankings, stability


def historical(rows, ranks, votes, engine):
    # The community snapshot dates to March 2022. Flag only families
    # whose earliest known entry is strictly later than the snapshot year.
    first: dict[int, int] = {}
    for i, w in engine.works.items():
        if w.get("year"):
            family = engine.family[i]
            first[family] = min(first.get(family, 9999), w["year"])
    later = {i for i, f in engine.family.items() if first.get(f, 0) > 2022}
    results = {}
    for method, slates in ranks.items():
        scores = [
            metrics([i for i in ids if i not in later], votes[r["seed"]], engine.family)
            for ids, r in zip(slates, rows, strict=True)
        ]
        results[method] = {
            "post_2022_top10": sum(i in later for ids in slates for i in ids[:10]),
            **{k: fmean(v[k] for v in scores) for k in ("ndcg@10", "recall@10")},
        }
    return results


def report(root, out, name, engine):
    inputs = root / "deep-scale-v1/inputs.jsonl"
    rows = freeze(root, engine)
    if rows != lines(inputs) or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Retrieval drift")
    preds = {}
    codes = set()
    for mode in ("forward", "reverse") if name == "jina35" else ("point",):
        p = read(out / (mode + ".json"))
        if (
            p["revision"] != MODELS[name][1]
            or p["mode"] != mode
            or p["input"] != digest(inputs)
        ):
            raise ValueError("Prediction mismatch")
        codes.add((p["code"], p.get("task")))
        preds[mode] = p["scores"]
    if len(codes) != 1:
        raise ValueError("Inference code changed between runs")
    ranks, stability = compare(rows, preds)
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    return {
        "queries": len(rows),
        "model": name,
        "task": p.get("task"),
        "historical": historical(rows, ranks, votes, engine),
        "stability": stability,
        "results": evaluate(rows, ranks, votes, engine.family),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODELS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = Path(".tsugimi")
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        print(json.dumps(report(root, args.out, args.name, Ranker(con)), indent=2))
