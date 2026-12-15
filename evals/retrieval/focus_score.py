"""Paired synopsis, training and model comparisons on frozen ranker inputs."""

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean

from tsugimi.recommend import Ranker

from .ceiling import recall
from .compare_students import paired
from .feedback import edges, recovery
from .learn import digest
from .listwise import preserve
from .listwise_metrics import compare
from .lm_student import accuracy, lines, read, stable_pairs
from .teacher_audit import rank


def combine(order, a, b, prior):
    if (
        sorted(order) != sorted(prior)
        or len(set(order)) != 8
        or len(a) != 8
        or len(b) != 8
        or not all(map(math.isfinite, a + b))
    ):
        raise ValueError("Invalid ranking")
    first, second = [
        sorted(ids, key=dict(zip(ids, z, strict=True)).__getitem__, reverse=True)
        for ids, z in ((order, a), (order[::-1], b))
    ]
    total = {i: first.index(i) + second.index(i) for i in order}
    ranked = sorted(prior, key=total.__getitem__)
    # Prior receives twice the weight of the mean student rank.
    blend = sorted(prior, key=lambda i: 4 * prior.index(i) + total[i])
    return first, second, ranked, blend


def opposing(test, values):
    scores = []
    correct = []
    switched = []
    if len(test) % 2 or len(values) != len(test) * 2:
        raise ValueError("Incomplete controls")
    for j in range(0, len(test), 2):
        left, right = test[j : j + 2]
        if (
            left["ids"] != right["ids"]
            or left["cards"] != right["cards"]
            or left["query"] == right["query"]
            or sorted(left["pairs"]) != sorted([[b, a] for a, b in right["pairs"]])
        ):
            raise ValueError("Unmatched pair")
        winners = []
        rates = []
        hits = []
        for i, r in enumerate((left, right), start=j):
            ids = r["ids"]
            pairs = [(ids[a], ids[b]) for a, b in r["pairs"]]
            _, _, order, _ = combine(ids, values[2 * i], values[2 * i + 1], ids)
            winners.append(order[0])
            rates.append(accuracy(order, pairs))
            hits.append(order[0] in {a for a, b in pairs})
        scores.append(fmean(rates))
        correct.append(all(hits))
        switched.append(winners[0] != winners[1])
    return {"pair": scores, "both": correct, "switch": switched}


def evaluate(engine, targets, test, values):
    m = 2 * len(targets)
    result = opposing(test, values[m:])
    ndcg = []
    blend = []
    teacher = []
    taus = []
    for j, (s, truth, pairs, order) in enumerate(targets):
        a, b, ranked, mixed = combine(order, values[2 * j], values[2 * j + 1], s["ids"])
        taus.append(
            compare(s["ids"], [a, b], {}, engine.family)["mean_pairwise_kendall_tau"]
        )
        ranked = preserve(s["ids"], ranked, engine.upcoming)
        mixed = preserve(s["ids"], mixed, engine.upcoming)
        if pairs:
            teacher.append(accuracy(ranked, pairs))
        for prefix, order_ids in (("", ranked), ("blend_", mixed)):
            for metric, value in recall(
                order_ids + s["tail"], truth, engine.family
            ).items():
                result.setdefault(prefix + metric, []).append(value)
        ndcg.append(recovery(ranked + s["tail"], truth, engine.family))
        blend.append(recovery(mixed + s["tail"], truth, engine.family))
    return dict(result, ndcg=ndcg, blend=blend, teacher=teacher, tau=taus)


def report(root, data, names, engine):
    source = root / "arms-v1/teacher"
    meta = read(data / "manifest.json")
    if meta["source"] != digest(source / "data.json") or meta["catalog"] != digest(
        root / "research.sqlite"
    ):
        raise ValueError("Source changed")
    for k in ("test", "eval", "train"):
        if meta[k]["sha256"] != digest(data / f"{k}.jsonl"):
            raise ValueError("Input changed")
    test = lines(data / "test.jsonl")
    labels = [read(source / f"{side}.json") for side in ("left", "right")]
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    targets = []
    hybrid = []
    baselines: dict[str, dict[str, list[float]]] = {"hybrid": {}, "astra": {}}
    for s, r in zip(
        lines(source / "private.jsonl"), lines(data / "eval.jsonl"), strict=True
    ):
        if sorted(s["ids"]) != sorted(r["ids"]) or s["query"] != r["query"]:
            raise ValueError("Evaluation mismatch")
        truth = {i: v for i, v in votes[s["seed"]].items() if v >= 3}
        pairs = stable_pairs(s, [a[s["qid"]] for a in labels], engine.family, set())
        answers = [a[s["qid"]] for a in labels]
        reference = {"hybrid": s["ids"]}
        if all(answers):
            reference["astra"] = rank(
                s["ids"], s["seed"], answers, engine.family, engine.upcoming
            )[0]
        for method, order in reference.items():
            full = order + s["tail"]
            metrics = {
                "ndcg": recovery(full, truth, engine.family),
                **recall(full, truth, engine.family),
            }
            for metric, value in metrics.items():
                baselines[method].setdefault(metric, []).append(value)
        targets.append((s, truth, pairs, r["ids"]))
        hybrid.append(recovery(s["ids"] + s["tail"], truth, engine.family))
    source_meta = read(source / "data.json")
    for path in ("left.json", "right.json", "private.jsonl"):
        if digest(source / path) != source_meta[path]:
            raise ValueError("Changed held-out labels")
    raw = {}
    diffs = {}
    for name in names:
        for stage in ("base", "control", "adapter", "point", "pointfit"):
            if (
                stage.startswith("point")
                and not (data / name / f"{stage}.json").exists()
            ):
                continue
            pred = read(data / name / f"{stage}.json")
            rec = pred["recipe"]
            if rec["manifest"] != digest(data / "manifest.json"):
                raise ValueError("Unmatched model inputs")
            if rec["revision"] != read(data / name / "recipe.json")["revision"]:
                raise ValueError("Model revision mismatch")
            if stage in ("control", "adapter", "pointfit"):
                path = data / (
                    name
                    + {"control": "-control", "pointfit": "-point", "adapter": ""}[
                        stage
                    ]
                )
                if rec != read(path / "recipe.json") or rec["adapter"] != digest(
                    path / "adapter.safetensors"
                ):
                    raise ValueError("Checkpoint mismatch")
            key = f"{name}-{stage}"
            for mode in ("short", "plots"):
                scores = evaluate(engine, targets, test, pred[mode])
                if stage.startswith("point"):
                    del scores["tau"]
                raw[key + "-" + mode] = scores
                diffs[key + "-" + mode + " blend vs hybrid"] = paired(
                    scores["blend"], hybrid
                )
                diffs[key + "-" + mode + " vs hybrid"] = paired(scores["ndcg"], hybrid)
            diffs[key + " plots minus short"] = {
                k: paired(raw[key + "-plots"][k], raw[key + "-short"][k])
                for k in ("ndcg", "pair", "recall@3", "recall@5")
            }
        for mode in ("short", "plots"):
            for ref in (name + "-control", name + "-base", names[0] + "-adapter"):
                if ref == name + "-adapter":
                    continue
                diffs[f"{name}-adapter vs {ref} {mode}"] = {
                    k: paired(
                        raw[name + "-adapter-" + mode][k], raw[ref + "-" + mode][k]
                    )
                    for k in ("ndcg", "pair", "recall@3", "recall@5")
                }
        for mode in ("short", "plots"):
            for stage in ("point", "pointfit"):
                key = f"{name}-{stage}-{mode}"
                if key not in raw:
                    continue
                for ref in (
                    f"{names[0]}-{stage}-{mode}",
                    f"{name}-point-{mode}",
                    f"{name}-adapter-{mode}",
                ):
                    if ref != key and ref in raw:
                        diffs[f"{key} vs {ref}"] = {
                            k: paired(raw[key][k], raw[ref][k])
                            for k in ("ndcg", "pair", "recall@3", "recall@5")
                        }
    return {
        "hybrid": fmean(hybrid),
        "baselines": {
            name: {
                "queries": len(v.get("ndcg", [])),
                **{k: fmean(xs) for k, xs in v.items()},
            }
            for name, v in baselines.items()
        },
        "baseline_raw": baselines,
        "summary": {key: {k: fmean(v) for k, v in s.items()} for key, s in raw.items()},
        "differences": diffs,
        "raw": raw,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("names", nargs="+", choices=("q3", "q35"))
    args = p.parse_args()
    root = Path(".tsugimi")
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(json.dumps(report(root, args.data, args.names, Ranker(db)), indent=2))
