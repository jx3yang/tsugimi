"""Paired free-text retrieval ablation. Only original text reaches the systems."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from evals.retrieval.discovery_suite import implicit_rows, rows
from tsugimi.intent import Intent

from .discovery_replay import violation
from .query_rewrite import Interpretation, interpret, load_engine, retrieve

ARMS = ("off", "structured", "on", "evidence")
OUT = Path(".tsugimi/understanding-discovery-v1")


def requests():
    cases = [
        r for source in (implicit_rows, rows) for r in source() if r["split"] == "eval"
    ]
    if len(cases) != 1200 or any(
        len({r[k] for r in cases}) != 1200 for k in ("qid", "query")
    ):
        raise ValueError("Unexpected discovery population")
    return cases


def rankings(engine, text):
    off = retrieve(
        engine,
        Interpretation(text, "discovery", Intent("discover")),
        require_synopsis=False,
    )["ids"]
    plan = interpret(text, engine.aliases)
    if plan.route != "discovery":
        return {"off": off, "structured": [], "on": [], "evidence": []}, plan.route

    def search(p, require):
        try:
            return retrieve(engine, p, require_synopsis=require)["ids"]
        except ValueError as exc:
            if not str(exc).startswith("No matches for these filters"):
                raise
            return []

    structured = search(replace(plan, rewrite=None), False)
    on = search(plan, False) if plan.rewrite else structured
    evidence = on if plan.metadata else search(plan, True)
    return {
        "off": off,
        "structured": structured,
        "on": on,
        "evidence": evidence,
    }, plan.route


def metrics(engine, row, ids):
    if (
        len(ids) > 100
        or any(i not in engine.works for i in ids)
        or len({engine.family[i] for i in ids}) != len(ids)
    ):
        raise ValueError("Invalid list")
    out = Counter(
        requests=1,
        returned=len(ids),
        short=len(ids) < 5,
        missing_slots=max(0, 5 - len(ids)),
    )
    out["missing_plot"] = sum(
        not engine.works[i]["description"].strip() for i in ids[:5]
    )
    if row["constraints"]:
        checks = [violation(engine.works[i], row["constraints"]) for i in ids]
        out.update(
            violations=checks[:5].count(True),
            unknown=checks[:5].count(None),
            valid=checks[:5].count(False),
            full_valid=len(ids) >= 5 and checks[:5].count(False) == 5,
            violations100=checks.count(True),
            unknown100=checks.count(None),
        )
    return out


def summarize(engine, cases, records):
    report = defaultdict(lambda: defaultdict(Counter))
    changes = defaultdict(Counter)
    pairs = defaultdict(dict)
    overlap = defaultdict(Counter)
    for row, r in zip(cases, records, strict=True):
        if (r["qid"], r["query"]) != (row["qid"], row["query"]) or set(r["ids"]) != set(
            ARMS
        ):
            raise ValueError("Mismatched arms or request")
        track = "implicit" if row["intent"] == "implicit" else "topics"
        if track == "implicit":
            pairs[row["scenario"]][row["variant"]] = r["ids"]
        for arm, ids in r["ids"].items():
            m = metrics(engine, row, ids)
            report[track][arm].update(m)
            if row["constraints"]:
                report[row["intent"]][arm].update(m)
        for a, b in (("off", "on"), ("structured", "on"), ("on", "evidence")):
            changes[track][a + " to " + b] += r["ids"][a] != r["ids"][b]
    for pair in pairs.values():
        if set(pair) != {"direct", "indirect"}:
            raise ValueError("Unpaired implicit scenario")
        for arm in ARMS:
            direct, indirect = pair["direct"][arm], pair["indirect"][arm]
            shared = set(direct[:5]) & set(indirect[:5])
            overlap[arm].update(
                pairs=1,
                shared5=len(shared),
                shared100=len(set(direct) & set(indirect)),
                shared5_missing_plot=sum(
                    not engine.works[i]["description"].strip() for i in shared
                ),
            )
    return {"scores": report, "changed_lists": changes, "implicit_id_overlap": overlap}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("pilot", "full", "report"))
    step = p.parse_args().step
    engine = load_engine()
    cases = requests()
    probes = {row["qid"] for row in [*cases[:4], *cases[48:56]]}
    if step == "pilot":
        cases = [r for r in cases if r["qid"] in probes]
    OUT.mkdir(mode=0o700, exist_ok=True)
    if step != "report":
        expected = {}
        if step == "full":
            pilot = list(
                map(json.loads, (OUT / "pilot.jsonl").read_text().splitlines())
            )
            expected = {r["qid"]: r for r in pilot}
            if set(expected) != probes or len(pilot) != len(probes):
                raise ValueError("Incomplete pilot")
        with (OUT / f"{step}.jsonl").open("x") as out:
            for row in cases:
                ids, route = rankings(engine, row["query"])
                record = {
                    "qid": row["qid"],
                    "query": row["query"],
                    "route": route,
                    "ids": ids,
                }
                if row["qid"] in expected and expected[row["qid"]] != record:
                    raise ValueError("Pilot drift")
                print(json.dumps(record), file=out, flush=True)
    path = OUT / ("pilot.jsonl" if step == "pilot" else "full.jsonl")
    with path.open() as f:
        print(json.dumps(summarize(engine, cases, map(json.loads, f)), indent=2))


if __name__ == "__main__":
    main()
