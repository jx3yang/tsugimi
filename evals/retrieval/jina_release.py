"""Paired evaluation for the frozen, full-context Jina rerun."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean

from training.ranker_assets import MODELS
from tsugimi.minilm import REVISION
from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import freeze, rerank
from .feedback import DIGEST, edges
from .jina_snapshot import INPUT, MANIFEST, ROOT, SOURCE
from .learn import digest
from .lm_student import lines, read
from .pretrained import compare


def validate_trace(trace, scores, qids):
    if [r["qid"] for r in trace] != qids or len(scores) != len(qids):
        raise ValueError("Incomplete or misaligned trace")
    for row in trace:
        if (
            row["scores"] != scores[row["qid"]]
            or len(row["prompt"]) != 64
            or not 0 < row["tokens"] <= 131072
        ):
            raise ValueError("Trace mismatch")


def report(engine, rich, sparse, hybrid):
    rows = freeze(ROOT, engine)
    if (
        rows != lines(INPUT)
        or digest(INPUT) != SOURCE
        or digest(ROOT / "matched-v1/manifest.json") != MANIFEST
    ):
        raise ValueError("Snapshot mismatch")
    qids = [r["qid"] for r in rows]
    control = read(hybrid)
    if (
        control["input"] != SOURCE
        or control["manifest"] != MANIFEST
        or control["revision"] != REVISION
        or set(control["scores"]) != set(qids)
    ):
        raise ValueError("Wrong hybrid control")
    ranks = {
        "historical_hybrid": [r["ids"] for r in rows],
        "card_hybrid": [rerank(r["ids"], control["scores"][r["qid"]])[0] for r in rows],
    }
    stability = {}
    backends = set()
    tokens = {}
    for name, path in (("rich", rich), ("sparse", sparse)):
        preds = {}
        for mode in ("forward", "reverse"):
            p = read(path / (mode + ".json"))
            if (
                p["input"] != SOURCE
                or p["revision"] != MODELS["jina35"][1]
                or p["mode"] != mode
                or p["task"] is not None
            ):
                raise ValueError("Mismatched Jina run")
            if name == "rich":
                if p["manifest"] != MANIFEST:
                    raise ValueError("Unexpected card snapshot")
                trace = lines(path / (mode + ".jsonl"))
                validate_trace(trace, p["scores"], qids)
                lengths = [r["tokens"] for r in trace]
                tokens[mode] = [min(lengths), max(lengths)]
                backends.add(p["code"])
            else:
                backends.add(p["backend"])
            preds[mode] = p["scores"]
        orders, stability[name] = compare(rows, preds)
        for mode in ("forward", "reverse", "rank_mean"):
            ranks[name + "_" + mode] = orders[mode]
    if len(backends) != 1:
        raise ValueError("Different scoring backends")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    per_query = {
        name: [
            metrics(ids, votes[r["seed"]], engine.family)
            for r, ids in zip(rows, slates, strict=True)
        ]
        for name, slates in ranks.items()
    }
    keys = ("ndcg@10", "recall@10")
    means = {
        name: {k: fmean(m[k] for m in scores) for k in keys}
        for name, scores in per_query.items()
    }
    deltas = {
        name: {
            k: paired(
                [m[k] for m in per_query["rich_forward"]],
                [m[k] for m in per_query[name]],
            )
            for k in keys
        }
        for name in ("sparse_forward", "card_hybrid", "historical_hybrid")
    }
    return {
        "community": DIGEST,
        "queries": len(rows),
        "tokens": tokens,
        "stability": stability,
        "results": means,
        "rich_forward_minus": deltas,
        "recall@100": fmean(m["recall@100"] for m in per_query["rich_forward"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rich", "sparse", "hybrid"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(
            json.dumps(
                report(Ranker(db), args.rich, args.sparse, args.hybrid), indent=2
            )
        )
