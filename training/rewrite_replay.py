"""Replay free-form queries before ranking. Keep all failures and original IDs."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from evals.retrieval.discovery_suite import implicit_rows, rows

from .discovery_replay import violation
from .query_rewrite import interpret, load_engine, retrieve


def evaluate(engine, query, *, raw=False):
    plan = interpret(query, engine.aliases)
    result = {"plan": asdict(plan), "ids": []}
    if plan.route != "discovery":
        return dict(result, status=plan.route)
    try:
        ids = retrieve(engine, plan)["ids"]
        if raw and plan.rewrite:
            result["without_hint"] = retrieve(engine, replace(plan, rewrite=None))[
                "ids"
            ]
    except ValueError as exc:
        if not str(exc).startswith("No matches for these filters"):
            raise
        return dict(result, status="empty")
    return dict(result, status="ok" if len(ids) >= 5 else "short", ids=ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--implicit", action="store_true")
    args = p.parse_args()
    engine = load_engine()
    cases = implicit_rows if args.implicit else rows
    total = Counter()
    with args.output.open("x") as out:
        for row in cases():
            if row["split"] != "eval":
                continue
            try:
                record = evaluate(engine, row["query"], raw=args.implicit)
            except ValueError as exc:
                record = {"status": "error", "error": str(exc), "ids": []}
            total[record["status"]] += 1
            ids = record["ids"]
            total["slots"] += len(ids)
            total["missing_first_five"] += sum(
                not engine.works[i]["description"].strip() for i in ids[:5]
            )
            if row["constraints"]:
                checks = [violation(engine.works[i], row["constraints"]) for i in ids]
                total[row["intent"] + "_violations"] += checks.count(True)
                total[row["intent"] + "_unknown"] += checks.count(None)
                total[row["intent"] + "_short"] += len(ids) < 5
            print(json.dumps({"qid": row["qid"], **record}), file=out, flush=True)
    print(dict(total))


if __name__ == "__main__":
    main()
