"""Measure the added query layer through the actual tuned studio ranker."""

import argparse
import json
import sqlite3
from contextlib import closing
from copy import copy

from . import discovery, experiment, query_rewrite
from .discovery_replay import violation
from .supervision import DB, ROOT, SOURCES, digest, lines
from .understanding_bench import requests

OUT = ROOT / "incremental-v1"
FILES = {
    "implicit-eval-v1.jsonl": "0c82fada750c8ec7671e32183d54a42cef3a36a76d375e2bc8896e92a8e45c85",
    "anime-pilot-v1/full.jsonl": "47c247561a50d44592589f4bea3bceced8519bcdb4ba6133d3ffc3e9fa74ccc5",
    "understanding-discovery-v1/full.jsonl": "e0a093db6cad0073d59b57c2b01346ea9ed30df8cecaca1bd9a8b390c7aa7415",
}
PROBES = (
    "what'll get my heart racing?",
    "I want action anime, TV series only",
    "rough day, need something to unwind with",
    "Can you recommend action anime?",
)


def inputs():
    for name, sha in FILES.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed retrieval artifact {name}")
    a, b, c = [lines(ROOT / name) for name in FILES]
    for case, old, new in zip(requests(), a + b, c, strict=True):
        if any(
            (r["qid"], r["query"]) != (case["qid"], case["query"]) for r in (old, new)
        ):
            raise ValueError("Request drift")
        yield case, old, new


def virtual(text, ids, metadata):
    return {
        "seed": -1,
        "ids": ids,
        "reference_work": {
            "id": -1,
            "title": None,
            "genres": list(metadata),
            "tags": [],
            "description": text,
        },
        "discovery": {"metadata": list(metadata)},
    }


def jobs(engine, case, old, new):
    q = case["query"]
    plan = query_rewrite.interpret(q, engine.aliases)
    if plan.route != new["route"] or plan.route != "discovery":
        raise ValueError("Treatment route drift")
    if old["status"] == "misrouted":
        try:
            baseline = experiment.prepare(engine, q, 0)
        except ValueError as error:
            if not str(error).startswith(
                ("Unknown title", "Expected at least one known title")
            ):
                raise
            baseline = None
        if baseline and ("seeds" in baseline or "reference_works" in baseline):
            raise ValueError("Unexpected reference")
    else:
        work = discovery.profile(q)[0]
        baseline = virtual(work["description"], old["ids"], work["genres"])
    result = {"studio": baseline}
    for arm in ("structured", "on"):
        result[arm] = virtual(q, new["ids"][arm], plan.metadata)
    return result


def score(engine, job):
    if job is None:
        return []
    from . import tuned

    ids = job["ids"]
    if not 1 <= len(ids) <= 100 or len({engine.family[i] for i in ids}) != len(ids):
        raise ValueError("Invalid candidate families")
    local = copy(engine)
    if "reference_work" in job:
        local.works = {**engine.works, -1: job["reference_work"]}
    (values,) = tuned.predict(local, [job])
    return experiment.rank(ids, values)


def evaluate(engine, case, old, new, force=False):
    arms = jobs(engine, case, old, new)
    identity = arms["studio"] == arms["on"] == arms["structured"]
    record = {"qid": case["qid"], "same_inputs": identity}
    if identity and not force:
        # If every candidate complies, every permutation's first five comply.
        if case["constraints"] and any(
            violation(engine.works[i], case["constraints"]) is not False
            for i in old["ids"]
        ):
            raise ValueError("Cannot certify unchanged constraint counts")
        return record
    seen = []
    output = {}
    for name, job in arms.items():
        if job in seen:
            output[name] = output[list(arms)[seen.index(job)]]
        else:
            output[name] = score(engine, job)
        seen.append(job)
    return dict(record, ranked=output)


def run(engine, pilot):
    cases = list(inputs())
    probes = [r for r in cases if r[0]["query"] in PROBES]
    if len(probes) != len(PROBES):
        raise ValueError("Incomplete controls")
    cli = {
        r["query"]: r["ranked_ids"]["tuned"]
        for r in json.loads((OUT / "cli.json").read_text())
    }
    expected = {} if pilot else {r["qid"]: r for r in lines(OUT / "pilot.jsonl")}
    if not pilot and set(expected) != {c["qid"] for c, _, _ in probes}:
        raise ValueError("Pilot mismatch")
    path = OUT / ("pilot.jsonl" if pilot else "full.jsonl")
    with path.open("x") as f:
        for case, old, new in probes if pilot else cases:
            control = case["query"] in PROBES
            result = evaluate(
                engine, case, old, new, control or case["intent"] == "implicit"
            )
            if control:
                if cli[case["query"]] != result["ranked"]["studio"]:
                    raise ValueError("CLI mismatch")
                if not pilot and result != expected[case["qid"]]:
                    raise ValueError("Pilot drift")
            print(json.dumps(result), file=f, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("pilot", "full"))
    args = p.parse_args()
    import torch

    torch.set_num_threads(2)
    for path in (DB, ROOT / "vectors.npz"):
        if digest(path) != SOURCES[path]:
            raise ValueError("Unexpected catalog")
    ids, matrix = experiment.load(ROOT / "vectors.npz", DB)
    channel = experiment.SemanticChannel(ids, matrix, None, {})
    with (
        torch.inference_mode(),
        closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as con,
    ):
        run(
            experiment.Ranker(con, method="hybrid", channel=channel),
            args.step == "pilot",
        )


if __name__ == "__main__":
    main()
