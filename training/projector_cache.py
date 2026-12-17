"""Private contextual marker states. Run probes before the full, resumable extraction."""

import argparse
import json
import sqlite3
from contextlib import closing
from time import perf_counter

import torch

from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines, read
from evals.retrieval.matched import fingerprint
from tsugimi.recommend import Ranker

from .assets import digest
from .projector import cosine, states
from .ranker_assets import MODELS
from .semantic_heads import _jina_runtime
from .supervision import CATALOG, DB, load
from .union_replay import BUNDLE, CACHE, prepare

OUT = ROOT / "projector-v1"


def key(row):
    return fingerprint(
        json.dumps(
            [
                MODELS["jina35"][1],
                CATALOG,
                "bf16-jina_window-v1",
                row["seed"],
                row["ids"],
            ]
        )
    )


def get(row, ids=None):
    name = key(row)
    path = OUT / (name + ".pt")
    if digest(path) != path.with_suffix(".sha256").read_text():
        raise ValueError("Corrupt state cache")
    data = torch.load(path, map_location="cpu", weights_only=True)
    x = data["states"]
    if (
        data["key"] != name
        or (ids is not None and data["tokens"] != fingerprint(json.dumps(ids)))
        or x.shape != (101, 1024)
        or x.dtype != torch.bfloat16
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid cache binding")
    return x


def save(row, ids, x):
    name = key(row)
    path = OUT / (name + ".pt")
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"key": name, "tokens": fingerprint(json.dumps(ids)), "states": x.cpu()}, tmp
    )
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(digest(path))


def reference():
    if (
        digest(DB) != CATALOG
        or digest(INPUT) != SOURCE
        or digest(CACHE) != read(BUNDLE / "report.json")["features"]
    ):
        raise ValueError("Snapshot mismatch")
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return Ranker(db), lines(INPUT)


def parity(row, actual, expected):
    if len(expected) != 100 or len(actual) != 100:
        raise ValueError("Expected full list")
    ids = [i for i, v in zip(row["ids"], expected, strict=True) if v is not None]
    a = [a for a, v in zip(actual, expected, strict=True) if v is not None]
    b = [v for v in expected if v is not None]
    torch.testing.assert_close(torch.tensor(a), torch.tensor(b), rtol=0, atol=1e-4)
    if rank(ids, a)[:10] != rank(ids, b)[:10]:
        raise ValueError("Top ten changed")
    return max(abs(i - j) for i, j in zip(a, b, strict=True))


@torch.no_grad()
def extract(engine, rows, probe):
    from .jina_release import score

    model = _jina_runtime()[0].requires_grad_(False)
    ref = read(CACHE)["scores"]
    encoded = prepare(engine, rows)
    checks = {0, max(range(len(rows)), key=lambda i: len(encoded[i]))}
    missing = next(
        (
            n
            for n, r in enumerate(rows)
            if any(not engine.works[i]["description"].strip() for i in r["ids"])
        ),
        None,
    )
    if missing is not None:
        checks.add(missing)
    order = sorted(checks) + [i for i in range(len(rows)) if i not in checks]
    times = []
    for n, i in enumerate(order[:32] if probe else order):
        row, ids = rows[i], encoded[i]
        if (OUT / (key(row) + ".sha256")).exists() and i not in checks and not probe:
            cached = get(row, ids)
            if row["qid"] in ref:
                parity(
                    row,
                    cosine(model.projector, cached[None].cuda())[0].tolist(),
                    ref[row["qid"]],
                )
            continue
        start = perf_counter()
        t = torch.tensor([ids], device="cuda")
        h = model.model(
            input_ids=t,
            use_cache=False,
            output_hidden_states=False,
            attention_mask={"full_attention": None, "sliding_attention": None},
        ).last_hidden_state
        x = states(h, t, 100)
        del h
        values = cosine(model.projector, x[None])[0].tolist()
        times.append(perf_counter() - start)
        if row["qid"] in ref:
            parity(row, values, ref[row["qid"]])
        if i in checks:
            q, *docs = [
                engine.works[k]["description"].strip()
                for k in [row["seed"], *row["ids"]]
            ]
            native = sorted(model.rerank(q, docs), key=lambda r: r["index"])
            err = parity(row, values, [float(r["relevance_score"]) for r in native])
            parity(row, values, score(model, ids).tolist())
            print("parity", i, len(ids), err, flush=True)
        save(row, ids, x)
        torch.testing.assert_close(get(row, ids), x.cpu(), rtol=0, atol=0)
        if n % 20 == 0:
            print("progress", n + 1, len(rows), flush=True)
    print(
        "fresh",
        len(times),
        "seconds",
        sum(times),
        "peak bytes",
        torch.cuda.max_memory_allocated(),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev-probe", "fit-probe", "full"))
    mode = parser.parse_args().mode
    OUT.mkdir(mode=0o700, exist_ok=True)
    engine, dev = reference()
    if mode == "dev-probe":
        extract(engine, dev, True)
    elif mode == "fit-probe":
        extract(engine, load(), True)
    else:
        for rows in [dev, load(), *(load(k) for k in range(5))]:
            extract(engine, rows, False)


if __name__ == "__main__":
    main()
