"""Paired title retrieval with query understanding off and on.

Use the same scoped catalog, Hybrid weights, priors and 100-family budget.
Raw text has no oracle seed, so reporting its self-recommendations is essential.
"""

import argparse
import json
from statistics import fmean

from evals.retrieval.compare_students import paired
from tsugimi.intent import Intent, parse

from . import anime_titles, discovery, query_rewrite
from . import supervision as s
from .binary_dev import measure

OUT = s.ROOT / "understanding-titles-v1"
ARMS = ("off", "on")
METRICS = ("ndcg10", "recall10", "recall100")


def raw(engine, text):
    """Encode only the literal request, without the discovery parser or facets."""
    vector = engine.channel.encoder.encode_queries([text])[0]
    work = {"id": -1, "title": None, "genres": [], "tags": [], "description": text}
    return discovery.rank(engine, text, work, vector, (), (), ())["ids"]


def score(engine, case, ids):
    if len(ids) != 100 or not set(ids) <= engine.works.keys():
        raise ValueError("Invalid candidate count or scope")
    groups = [engine.family[i] for i in ids]
    metrics = measure(ids, set(case["labels"]), engine.family)
    seed = case["family"]
    return {
        "ids": ids,
        **dict(zip(METRICS, metrics, strict=True)),
        "self10": seed in groups[:10],
        "self100": seed in groups,
    }


def evaluate(engine, case, frozen):
    text = case["query"]
    off = raw(engine, text)
    plan = query_rewrite.interpret(text, engine.aliases)
    if (
        plan.route != "reference"
        or plan.intent != parse(text, engine.aliases)
        or plan.intent != Intent("similar", (case["seed"],))
        or engine.family[case["seed"]] != case["family"]
    ):
        raise ValueError("Reference drift")
    ids = [h["id"] for h in engine._rank(plan.intent, "anime", 100, text)]
    on = score(engine, case, ids)
    if (
        on["self100"]
        or not case.items() <= frozen.items()
        or ids != frozen["ids"]
        or [on[k] for k in METRICS] != frozen["metrics"]
    ):
        raise ValueError("Frozen Hybrid mismatch")
    return {"seed": case["seed"], "off": score(engine, case, off), "on": on}


def report(results):
    summary = {}
    for arm in ARMS:
        values = [r[arm] for r in results]
        summary[arm] = {
            **{key: fmean(r[key] for r in values) for key in METRICS},
            "misses": sum(r["recall100"] == 0 for r in values),
            "self10": sum(r["self10"] for r in values),
            "self100": sum(r["self100"] for r in values),
        }
    summary["on_minus_off"] = {
        key: paired([r["on"][key] for r in results], [r["off"][key] for r in results])
        for key in METRICS
    }
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("pilot", "full"))
    step = parser.parse_args().step
    cases = anime_titles.OUT / "eval.jsonl"
    if s.digest(cases) != anime_titles.SPLITS["eval"]:
        raise ValueError("Changed title benchmark")
    pairs = list(
        zip(s.lines(cases), s.lines(anime_titles.OUT / "hybrid.jsonl"), strict=True)
    )
    if step == "pilot":
        pairs = pairs[:5]
    engine = query_rewrite.load_engine()
    reserved = s.reserved(engine.family)
    engine.works = {
        i: work
        for i, work in engine.works.items()
        if engine.family[i] not in reserved and anime_titles.eligible(work)
    }
    if len(engine.works) != 5911:
        raise ValueError("Unexpected title scope")
    results = []
    pilot = s.lines(OUT / "pilot.jsonl") if step == "full" else None
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / f"{step}.jsonl").open("x") as out:
        for case, frozen in pairs:
            result = evaluate(engine, case, frozen)
            results.append(result)
            if len(results) == 5 and step == "full" and results != pilot:
                raise ValueError("Pilot drift")
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
    report(results)


if __name__ == "__main__":
    main()
