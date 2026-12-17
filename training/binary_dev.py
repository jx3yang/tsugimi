"""Frozen ranking comparison on new families with binary community evidence."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from evals.retrieval.suggestions import suggestions
from tsugimi.intent import Intent
from tsugimi.research import Settings

from . import supervision as s

OUT = s.ROOT / "binary-dev-v1"


def select(family, works, edges, blocked, reserved):
    selected = {}
    for seed in sorted(edges):
        group = family[seed]
        if (
            group in blocked
            or group in selected
            or not works[seed]["description"].strip()
        ):
            continue
        labels = {family[i] for i in edges[seed]} - reserved - {group}
        if labels:
            selected[group] = (seed, labels)
    return dict(selected.values())


def setup():
    for path, h in s.SOURCES.items():
        if s.digest(path) != h:
            raise ValueError("Changed inputs")
    with closing(sqlite3.connect(s.DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = Settings("hybrid").ranker(db, s.DB)
    family = engine.family
    reserved = s.reserved(family)
    blocked = reserved | {
        family[i] for r in s.lines(s.INTENTS / "train.jsonl") for i in r["references"]
    }
    blocked.update(
        family[i]
        for k in [None, *range(5)]
        for r in s.load(k)
        for i in [r["seed"], *r["ids"]]
    )
    labels = select(
        family,
        engine.works,
        suggestions(Path(".cache/recommendations-2025.csv"), engine),
        blocked,
        reserved,
    )
    return engine, labels


def build(engine, labels):
    rows = []
    for seed in labels:
        ids = [
            h["id"] for h in engine._rank(Intent("similar", (seed,)), "anime", 100, "")
        ]
        if len(ids) != 100 or len({engine.family[i] for i in [seed, *ids]}) != 101:
            raise ValueError("Incomplete or repeated family")
        rows.append({"qid": f"binary-{seed}", "seed": seed, "ids": ids})
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / "rows.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    print("new queries", len(rows), "labels", sum(map(len, labels.values())))


def lists():
    path = OUT / "rows.jsonl"
    if (
        s.digest(path)
        != "f67a89572bcc4376634230505637e2ddd4b7d7b3313aa31f883f564679b271d0"
    ):
        raise ValueError("Unexpected query set")
    return s.lines(path)


def score(engine, rows):
    import torch

    from . import cf_jina as joint
    from . import cf_tuned, tuned
    from . import projector_fit as fit
    from .projector import cosine

    torch.set_num_threads(1)
    with torch.inference_mode():
        heads, _, graph = tuned.assets()
        x, valid = fit.batch(engine, rows)
        base = fit.predict(fit.release(), x, valid)
        tuned_scores = torch.stack(
            [torch.cat([cosine(h, r[None]) for r in x]).cpu() for h in heads]
        ).mean(0)
        output = [dict(r) for r in rows]
        for name, folder, sha, values in [
            (
                "frozen",
                joint.OUT,
                "5992e36d24d15dd444ce0214a085a2d5d80f48094a27d972ff02fe0aed13e8ce",
                base,
            ),
            (
                "tuned",
                cf_tuned.OUT,
                "3783ef2773d7f81406a849c6f5407d115e2f7db0583f2b5a119f246f28be7ad4",
                tuned_scores,
            ),
        ]:
            path = folder / "scores.json"
            if s.digest(path) != sha:
                raise ValueError("Changed checkpoint manifest")
            weights = json.loads(path.read_text())["weights"]
            features = cf_tuned.assemble(engine, rows, graph, values)
            for arm in ["combined", "audience"] if name == "frozen" else ["combined"]:
                predictions = []
                for seed in fit.SEEDS:
                    file = folder / f"{arm}-{seed}.pt"
                    ck = tuned.checked(file, weights[file.name])
                    predictions.append(
                        joint.checkpoint(file, arm, ck["mu"], ck["sd"], features)
                    )
                for row, p in zip(
                    output, torch.stack(predictions).mean(0).tolist(), strict=True
                ):
                    row[name if arm == "combined" else arm] = p
        with (OUT / "predictions.json").open("x") as f:
            json.dump(output, f, allow_nan=False)


def measure(order, labels, family):
    from math import log2

    hits = [family[i] in labels for i in order]
    if not labels or len({family[i] for i in order}) != len(order):
        raise ValueError("Invalid families")

    def dcg(flags):
        return sum(v / log2(i + 2) for i, v in enumerate(flags[:10]))

    return (
        dcg(hits) / dcg([1] * len(labels)),
        sum(hits[:10]) / len(labels),
        sum(hits) / len(labels),
    )


def report(engine, labels):
    from statistics import fmean

    from evals.retrieval.compare_students import paired
    from evals.retrieval.jina_ablation import rank

    rows = json.loads((OUT / "predictions.json").read_text())
    for r, p in zip(lists(), rows, strict=True):
        if any(r[k] != p[k] for k in r):
            raise ValueError("Changed list")
    results = {}
    for name in ("hybrid", "audience", "frozen", "tuned"):
        scores = []
        for row in rows:
            ids = row["ids"]
            if name != "hybrid":
                ids = rank(ids, row[name])
            scores.append(measure(ids, labels[row["seed"]], engine.family))
        results[name] = list(zip(*scores, strict=True))
        print(name, list(map(fmean, results[name])))
    print("pool misses", results["hybrid"][2].count(0))
    for j in (0, 1):
        print(paired(results["tuned"][j], results["frozen"][j]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["build", "extract", "score", "report"])
    mode = p.parse_args().step
    if mode in ("build", "report"):
        (build if mode == "build" else report)(*setup())
    else:
        from .projector_cache import extract, reference

        engine, _ = reference()
        if mode == "extract":
            extract(engine, lists(), False)
        else:
            score(engine, lists())


if __name__ == "__main__":
    main()
