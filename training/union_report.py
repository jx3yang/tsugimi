"""Verify all saved scores before measuring full-pool and top-ten outcomes."""

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean, median

from evals.retrieval.ceiling import metrics, recall
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.lm_student import lines
from tsugimi.recommend import Ranker

from .expanded_replay import check_scores, evidence
from .experiment import predict
from .union_replay import ARMS, DB, freeze


def validate(engine, job, record):
    if any(record[k] != v for k, v in job.items()) or record["evidence"] != evidence(
        engine, job
    ):
        raise ValueError("Prediction order or evidence mismatch")
    if (
        not 0 < record["tokens"] <= 131072
        or not math.isfinite(record["seconds"])
        or record["seconds"] <= 0
    ):
        raise ValueError("Invalid inference measurement")
    check_scores(engine, job, record["plots"], size=120)
    if len(record["logits"]) != 120 or not all(map(math.isfinite, record["logits"])):
        raise ValueError("Invalid fusion logits")


def verify(engine, records):
    import torch

    rows, before, _, jobs = freeze(engine)
    grouped = {
        "baseline": [dict(row, logits=b) for row, b in zip(rows, before, strict=True)]
    }
    for job, record in zip(jobs, records, strict=True):
        validate(engine, job, record)
        grouped.setdefault(job["method"], []).append(record)
    for arm in ARMS:
        items = grouped[arm]
        logits = predict(engine, items, {r["qid"]: r["plots"] for r in items})
        torch.testing.assert_close(
            torch.tensor(logits),
            torch.tensor([r["logits"] for r in items]),
            atol=1e-5,
            rtol=1e-5,
        )
    return grouped


def outcome(row, votes, family):
    ids = row["ids"]
    order = rank(ids, row["logits"])
    scores = metrics(order, votes, family)
    relevant = {family[i] for i, n in votes.items() if n >= 3}
    extra = set(ids[100:])
    entrants = extra.intersection(order[:10])
    retained = metrics([i for i in order if i not in extra], votes, family)
    return {
        "ndcg@10": scores["ndcg@10"],
        "recall@10": scores["recall@10"],
        "pool_recall": recall(ids, votes, family, (len(ids),))[f"recall@{len(ids)}"],
        "retained_ndcg": retained["ndcg@10"],
        "retained_recall": retained["recall@10"],
        "extra_supported": sum(family[i] in relevant for i in extra),
        "extra_top10": len(entrants),
        "supported_extra_top10": sum(family[i] in relevant for i in entrants),
        "top10": [family[i] for i in order[:10]],
    }


def report(grouped, truth, family):
    measures = ("ndcg@10", "recall@10", "pool_recall")
    summaries = {}
    values = {}
    for name, records in grouped.items():
        cases = [outcome(r, truth[r["seed"]], family) for r in records]
        values[name] = {key: [c[key] for c in cases] for key in measures}
        info = {
            **{key: fmean(scores) for key, scores in values[name].items()},
            **{
                k: sum(c[k] for c in cases)
                for k in ("extra_supported", "extra_top10", "supported_extra_top10")
            },
            "retained_ndcg": fmean(c["retained_ndcg"] for c in cases),
            "retained_recall": fmean(c["retained_recall"] for c in cases),
            "distinct_top10": len({i for c in cases for i in c["top10"]}),
        }
        if name != "baseline":
            info.update(
                median_score_seconds=median(r["seconds"] for r in records),
                mean_tokens=fmean(r["tokens"] for r in records),
                missing_extra=sum(v is None for r in records for v in r["plots"][100:]),
            )
        summaries[name] = info
    deltas = {}
    for method in ARMS:
        for ref in ("baseline", "hybrid"):
            if method == ref:
                continue
            deltas[f"{method}_minus_{ref}"] = {
                key: paired(values[method][key], values[ref][key]) for key in measures
            }
    return {"queries": len(grouped["baseline"]), "methods": summaries, "paired": deltas}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with (
        closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db,
        torch.inference_mode(),
    ):
        engine = Ranker(db)
        grouped = verify(engine, lines(args.predictions))
        truth = edges(Path(".cache/ratings/anime_anime.csv"), engine)
        print(
            json.dumps(report(grouped, truth, engine.family), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
