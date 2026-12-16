"""Frozen development reranking. The input file fixes all three candidate pools."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from evals.retrieval import expansion
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines, read
from tsugimi.recommend import Ranker

from .assets import digest
from .expanded_replay import check_scores, evidence
from .experiment import BUNDLE, live, predict
from .ranker_assets import MODELS

GRAPH = ROOT / "graph-replay-v1.json"
GRAPH_SHA = "d38d4d18e012c5e7abfbd3982e863ae9e8f712d79262107b90e22b7ce8d76ac5"
CACHE = ROOT / "jina-plot-v1.json"
DB = ROOT / "research.sqlite"
ARMS = ("hybrid", "shrunk", "penalized")
WEIGHTS = {
    17: "6ccb8a28853f0b710e04215e74c4a9de037cf51acb4d2d04dedf40d942094063",
    29: "121eaa3b280fd7cec3482daafa8c2e7a32a6d5e8f17566c8caf9718cecbba239",
    43: "1e5721ec588b652c536229d951609c90ba90cd6896f9661bbe817bb75369a938",
}


def pools(engine, rows, graph):
    for n, (row, saved) in enumerate(zip(rows, graph, strict=True)):
        methods = saved["methods"]
        seed = row["seed"]
        if (
            saved["seed"] != seed
            or len(row["ids"]) != 100
            or methods["hybrid"]["ids"] != row["ids"]
        ):
            raise ValueError("Changed seed or Hybrid prefix")
        # Rotate execution order independently of candidate order.
        for method in ARMS[n % 3 :] + ARMS[: n % 3]:
            extra = methods[method]["extra"]
            ids = row["ids"] + extra
            if len(ids) != 120 or len({engine.family[i] for i in [seed, *ids]}) != 121:
                raise ValueError("Invalid candidate count or franchise collision")
            if any(
                engine.works[i]["kind"] != "anime"
                or (
                    method != "hybrid"
                    and engine.works[i]["metadata"]["status"]
                    not in {"ONGOING", "FINISHED"}
                )
                for i in extra
            ):
                raise ValueError("Ineligible tail")
            yield {"qid": row["qid"], "seed": seed, "ids": ids, "method": method}


def freeze(engine):
    import torch

    for path, expected in [
        (DB, expansion.CATALOG),
        (INPUT, SOURCE),
        (GRAPH, GRAPH_SHA),
        (CACHE, read(BUNDLE / "report.json")["features"]),
        *((BUNDLE / f"mlp_plot-{s}.pt", h) for s, h in WEIGHTS.items()),
    ]:
        if digest(path) != expected:
            raise ValueError(f"Changed input {path.name}")
    rows = lines(INPUT)
    jobs = list(pools(engine, rows, read(GRAPH)))
    ref = read(BUNDLE / "scores.json")
    cache = read(CACHE)
    if (
        len(rows) != 119
        or len({r["qid"] for r in rows}) != 119
        or ref["qids"] != [r["qid"] for r in rows]
        or cache["input"] != SOURCE
        or cache["catalog"] != expansion.CATALOG
        or cache["tier"] != "synopsis"
        or cache["revision"] != MODELS["jina35"][1]
    ):
        raise ValueError("Changed baseline")
    plots = cache["scores"]
    for r in rows:
        check_scores(engine, r, plots[r["qid"]])
        if evidence(engine, r) != cache["evidence"][r["qid"]]:
            raise ValueError("Baseline synopsis changed")
    before = predict(engine, rows, plots)
    torch.testing.assert_close(
        torch.tensor(before),
        torch.tensor(ref["scores"]["mlp_plot"]),
        atol=1e-5,
        rtol=1e-5,
    )
    return rows, before, plots, jobs


def prepare(engine, jobs):
    from .jina_release import encode
    from .semantic_heads import _jina_runtime

    model, tok, module, raw = _jina_runtime()
    lengths = {}
    encoded = []
    for job in jobs:
        q, *docs = [
            engine.works[i]["description"].strip() for i in [job["seed"], *job["ids"]]
        ]
        for text in [q, *docs]:
            if text not in lengths:
                lengths[text] = len(raw.encode(text).ids)
        sizes = [lengths[d] for d in docs]
        if (
            not q
            or lengths[q] >= 1024
            or max(sizes) >= 8192
            or len(docs) >= 125
            or 2 * lengths[q] + sum(sizes) + 8192 >= tok.model_max_length
        ):
            raise ValueError("Native truncation or block split risk")
        ids, _ = encode(tok, raw, module, model, q, docs)
        encoded.append(ids)
    return encoded


def run(engine, output):
    import torch

    from .jina_release import score
    from .semantic_heads import _jina_runtime

    rows, _, plots, jobs = freeze(engine)
    encoded = prepare(engine, jobs)
    model = _jina_runtime()[0]
    print(
        "Preflight",
        len(jobs),
        min(map(len, encoded)),
        max(map(len, encoded)),
        flush=True,
    )
    probe = rows[0]
    actual = live(engine, [probe])[probe["qid"]]
    check_scores(engine, probe, actual)
    if any(
        a is not None and abs(a - b) > 1e-5
        for a, b in zip(actual, plots[probe["qid"]], strict=True)
    ):
        raise ValueError("Live baseline drift")
    for method in ARMS:
        idx = max(
            (i for i, j in enumerate(jobs) if j["method"] == method),
            key=lambda i: len(encoded[i]),
        )
        job = jobs[idx]
        # live() checks against model.rerank. Also compare the pre-encoded path.
        native = live(engine, [job])[job["qid"]]
        direct = score(model, encoded[idx])
        if any(
            v is not None and abs(v - w) > 1e-6
            for v, w in zip(native, direct, strict=True)
        ):
            raise ValueError("Prepared scores differ from release")
        print("Parity", method, job["qid"], len(encoded[idx]), flush=True)
    torch.cuda.reset_peak_memory_stats()
    with output.open("x") as f:
        for n, (job, ids) in enumerate(zip(jobs, encoded, strict=True), 1):
            start = perf_counter()
            raw = score(model, ids).tolist()
            seconds = perf_counter() - start
            values = [
                v if engine.works[i]["description"].strip() else None
                for i, v in zip(job["ids"], raw, strict=True)
            ]
            check_scores(engine, job, values, size=120)
            (logits,) = predict(engine, [job], {job["qid"]: values})
            record = dict(
                job,
                plots=values,
                logits=logits,
                tokens=len(ids),
                seconds=seconds,
                evidence=evidence(engine, job),
            )
            print(json.dumps(record, allow_nan=False), file=f, flush=True)
            if n % 12 == 0 or n == len(jobs):
                print("Scored", n, len(jobs), flush=True)
    print("Peak allocated bytes", torch.cuda.max_memory_allocated(), flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().parent != ROOT.resolve():
        parser.error("Choose a new file inside .tsugimi/")
    torch.set_num_threads(2)
    with (
        closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db,
        torch.inference_mode(),
    ):
        run(Ranker(db), args.output)


if __name__ == "__main__":
    main()
