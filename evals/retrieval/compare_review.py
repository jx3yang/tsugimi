"""Paired query bootstrap on one completed local review."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from .research_review import report

RESAMPLES = 10_000


def compare(
    folder: Path, grades: Path, baseline: str, challenger: str, *, seed: int = 42
) -> dict:
    reviewed = report(folder, grades, per_query=True)
    values = reviewed["ndcg_by_method"]
    if baseline == challenger or baseline not in values or challenger not in values:
        raise ValueError("choose two distinct methods from the captured rankings")
    a, b = values[baseline], values[challenger]
    pairs = {qid: b[qid] - a[qid] for qid in sorted(a)}
    deltas = list(pairs.values())
    # A single request supplies a point estimate only.
    interval = None
    if len(deltas) > 1:
        rng = Random(seed)
        means = (fmean(rng.choices(deltas, k=len(deltas))) for _ in range(RESAMPLES))
        cuts = quantiles(means, n=40, method="inclusive")
        interval = [cuts[0], cuts[-1]]
    return {
        **{
            k: reviewed[k]
            for k in (
                "release",
                "rankings_hash",
                "qrels_hash",
                "pool_sha256",
                "split",
                "queries",
            )
        },
        "metric": "ndcg@10",
        "baseline": baseline,
        "challenger": challenger,
        "baseline_mean": fmean(a.values()),
        "challenger_mean": fmean(b.values()),
        "delta": fmean(deltas),
        "ci95": interval,
        "seed": seed,
        "resamples": RESAMPLES if interval is not None else 0,
        "wins": sum(d > 0 for d in deltas),
        "ties": deltas.count(0),
        "losses": sum(d < 0 for d in deltas),
        "per_query": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("grades", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("challenger")
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
