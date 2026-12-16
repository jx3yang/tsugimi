"""Replay hybrid ablations and compare per-query placements against archived rerankers."""

import json
import re
import sqlite3
from contextlib import closing
from copy import copy
from pathlib import Path
from statistics import fmean

from tsugimi.research import Settings

from .ceiling import metrics
from .deep_rerank import freeze, rerank
from .feedback import edges
from .learn import digest
from .lm_student import lines, read


def report(root, engine):
    rows = freeze(root, engine)
    inputs = root / "deep-scale-v1/inputs.jsonl"
    if rows != lines(inputs):
        raise ValueError("Benchmark input changed")
    runs = {
        "Jina": "jina35-v1/forward.json",
        "Task": "jina35-task/forward.json",
        "Reverse": "jina35-v1/reverse.json",
        "Qwen": "deep-scale-v1/short.json",
    }
    if (root / "qwen4r-v1/point.json").is_file():
        runs["4B"] = "qwen4r-v1/point.json"
    saved = {k: read(root / p) for k, p in runs.items()}
    if (root / "jina35-v1/reference.json").exists():
        probe = read(root / "jina35-v1/reference.json")
        for name in ("named", "anonymous"):
            saved[name] = {"input": probe["input"], "scores": probe["scores"][name]}
    if any(
        p["input"] != digest(inputs) or p["scores"].keys() != {r["qid"] for r in rows}
        for p in saved.values()
    ):
        raise ValueError("Mismatched prediction inputs")
    methods = {}
    for method in ("hybrid", "metadata", "dense"):
        for use_prior in (True, False):
            ranker = copy(engine)
            ranker.method = method
            if method == "metadata":
                ranker.channel = None
            if not use_prior:
                ranker.prior = dict.fromkeys(engine.works, 0.0)
            methods[method + ("" if use_prior else "_raw")] = ranker
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    cases = []
    for r in rows:
        ranks = {}
        for name, ranker in methods.items():
            response = ranker.query(r["query"], "anime", 100)
            if response["references"] != [r["seed"]]:
                raise ValueError("Reference changed")
            ranks[name] = [h["id"] for h in response["hits"]]
        if ranks["hybrid"] != r["ids"]:
            raise ValueError("Hybrid replay does not match")
        for name, p in saved.items():
            ranks[name] = rerank(r["ids"], p["scores"][r["qid"]])[0]
        counts = votes[r["seed"]]
        peak: dict[int, int] = {}
        for i, n in counts.items():
            key = engine.family[i]
            peak[key] = max(peak.get(key, 0), n)
        stats = {
            name: metrics(ids, counts, engine.family) for name, ids in ranks.items()
        }
        seed = engine.vectors[r["seed"]]
        choices = []
        for i in r["ids"]:
            choices.append(
                {
                    "title": engine.works[i]["title"],
                    "year": engine.works[i].get("year"),
                    "votes": peak.get(engine.family[i], 0),
                    "metadata": sum(
                        v * seed.get(t, 0) for t, v in engine.vectors[i].items()
                    ),
                    "prior": engine.prior[i],
                    "positions": {
                        k: ids.index(i) + 1 if i in ids else None
                        for k, ids in ranks.items()
                    },
                }
            )
        cases.append(
            {
                "query": r["query"],
                "supported": sum(v >= 3 for v in peak.values()),
                "stats": stats,
                "choices": choices,
            }
        )
    summary = {
        name: {
            k: fmean(c["stats"][name][k] for c in cases)
            for k in ("ndcg@10", "recall@10")
        }
        for name in cases[0]["stats"]
    }
    return {
        "summary": summary,
        "diagnostics": diagnostics(cases, ["hybrid", *saved]),
        "cases": cases,
    }


def diagnostics(cases, names):
    def words(text):
        return set(re.findall(r"[a-z0-9]{4,}", text.lower()))

    results = {}
    for name in names:
        overlap = []
        support: list[int] = []
        for c in cases:
            seed = re.split(r"\b(?:like|similar to) ", c["query"], maxsplit=1)[1]
            ranked = sorted(c["choices"], key=lambda r: r["positions"][name])
            if words(seed) & words(ranked[0]["title"]):
                overlap.append(ranked[0]["votes"])
            support.extend(r["votes"] for r in ranked[:10])
        results[name] = {
            "winner_title_overlap": len(overlap),
            "supported_overlap": sum(v >= 3 for v in overlap),
            "top10_counts": {k: sum(v >= k for v in support) for k in (2, 3, 5)},
        }
    return results


if __name__ == "__main__":
    root = Path(".tsugimi")
    path = root / "research.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        print(json.dumps(report(root, Settings("hybrid").ranker(db, path))))
