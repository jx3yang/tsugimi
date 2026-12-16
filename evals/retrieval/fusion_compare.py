"""Paired replay of frozen semantic swaps after listwise fusion fitting."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.recommend import Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import freeze
from .feedback import edges
from .jina_ablation import rank
from .jina_snapshot import INPUT, ROOT, SOURCE
from .learn import digest
from .lm_student import lines, read


def compare(engine, minilm, jina):
    rows = freeze(ROOT, engine)
    if rows != lines(INPUT) or digest(INPUT) != SOURCE:
        raise ValueError("Wrong development snapshot")
    a, b = [read(p / "scores.json") for p in (minilm, jina)]
    if a["qids"] != b["qids"] or a["qids"] != [r["qid"] for r in rows]:
        raise ValueError("Misaligned query IDs")
    for name in ("metadata", "adjusted", "linear_meta", "mlp_meta"):
        if a["scores"][name] != b["scores"][name]:
            raise ValueError("Control changed across runs")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    result = {}
    for name in ("synopsis", "fixed_plot", "linear_plot", "mlp_plot"):
        left, right = (
            [
                metrics(rank(r["ids"], s), votes[r["seed"]], engine.family)
                for r, s in zip(rows, run["scores"][name], strict=True)
            ]
            for run in (a, b)
        )
        result[name] = {
            k: paired([m[k] for m in right], [m[k] for m in left])
            for k in ("ndcg@10", "recall@10")
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("minilm", type=Path)
    p.add_argument("jina", type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(json.dumps(compare(Ranker(db), args.minilm, args.jina), indent=2))
