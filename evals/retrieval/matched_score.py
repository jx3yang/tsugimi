"""Community vote diagnostics on the frozen schedule-zero quartets.

The historical hybrid order is a richer retrieval reference. Only overlap
and the optional paired predictions use the shared four-card presentations.
The first three diagnostic queries are a smoke check, never a sealed test.
"""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean

from tsugimi.recommend import Ranker

from .ceiling import metrics
from .feedback import DIGEST, edges
from .matched import run, sources
from .matched_audit import baseline
from .matched_groups import aggregate, groups


def ranking(qid, ids, orders):
    """Map predicted local slots through schedule zero before Borda scoring."""
    if not isinstance(orders, list) or len(orders) != 100:
        raise ValueError("Expected 100 quartet orders")
    mapped = []
    for slots, order in zip(groups(qid), orders, strict=True):
        if (
            not isinstance(order, list)
            or any(type(i) is not int for i in order)
            or sorted(order) != [0, 1, 2, 3]
        ):
            raise ValueError("Invalid slot permutation")
        mapped.append([slots[i] for i in order])
    return [ids[i] for i in aggregate(qid, mapped)]


def predictions(data, inputs, qids):
    if (
        not isinstance(data, dict)
        or set(data) != {"model", "adapter", "inputs", "results"}
        or not isinstance(data["model"], str)
        or not data["model"].strip()
        or not isinstance(data["adapter"], str)
        or not re.fullmatch("[0-9a-f]{64}", data["adapter"])
        or data["inputs"] != inputs
        or not isinstance(data["results"], list)
        or len(data["results"]) != 3
    ):
        raise ValueError("Invalid prediction provenance or case count")
    result = {}
    for qid, row in zip(qids, data["results"], strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != {"qid", "released", "tuned"}
            or row["qid"] != qid
        ):
            raise ValueError("Unexpected prediction case")
        result[qid] = {key: row[key] for key in ("released", "tuned")}
    return result


def _mean(rows):
    return {
        name: {key: fmean(row[name][key] for row in rows) for key in scores}
        for name, scores in rows[0].items()
    }


def score(root: Path, graph: Path, prediction: Path | None = None):
    packets = root / "matched-v1"
    meta = run(root, packets, verify=True)
    checks, cases, by_id = sources(root)
    inputs = meta["files"]["inputs.jsonl"]
    report = {"sources": checks, "community": DIGEST, "inputs": inputs, "schedule": 0}
    predicted = {}
    if prediction is not None:
        data = json.loads(prediction.read_text())
        predicted = predictions(data, inputs, [c["qid"] for c in cases[:3]])
        report.update(model=data["model"], adapter=data["adapter"])
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        engine = Ranker(con)
        votes = edges(graph, engine)
    rows = []
    with (
        (packets / "inputs.jsonl").open() as prompts,
        (packets / "private.jsonl").open() as mappings,
    ):
        for case in cases:
            qid = case["qid"]
            ids = by_id[qid]["rankings"]["hybrid"][:100]
            orders = []
            for schedule in (0, 1):
                for slots in groups(qid, schedule):
                    text = next(prompts)
                    record = json.loads(next(mappings))
                    if (record["qid"], record["schedule"], record["slots"]) != (
                        qid,
                        schedule,
                        list(slots),
                    ):
                        raise ValueError("Mismatched schedule")
                    if schedule == 0:
                        orders.append(baseline(text))
            rankings = {
                "historical_hybrid_richer": ids,
                "matched_overlap": ranking(qid, ids, orders),
            }
            for name, output in predicted.get(qid, {}).items():
                rankings[name] = ranking(qid, ids, output)
            rows.append(
                {
                    name: metrics(order, votes[case["seed"]], engine.family)
                    for name, order in rankings.items()
                }
            )
    report["all"] = {
        "queries": len(rows),
        **_mean(
            [
                {
                    name: row[name]
                    for name in ("historical_hybrid_richer", "matched_overlap")
                }
                for row in rows
            ]
        ),
    }
    report["first_three"] = {"queries": 3, **_mean(rows[:3])}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            score(
                Path(".tsugimi"),
                Path(".cache/ratings/anime_anime.csv"),
                args.prediction,
            ),
            indent=2,
        )
    )
