"""Evaluate paired students on unused multi-reference requests from a frozen snapshot."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from .compare_students import paired
from .learn import digest
from .listwise import decode, orders
from .lm_student import accuracy, lines, read, write
from .subsets import matched
from .teacher_queue import pool

ARMS = ("teacher", "community", "mixed")


def examples(source: Path, graded: Path, root: Path, count: int):
    if read(graded / "data.json")["teacher_queue"]["source"] != digest(
        source / "data.json"
    ):
        raise ValueError("Different parent pool")
    meta = read(source / "data.json")
    if digest(source / "requests.jsonl") != meta["requests.jsonl"]:
        raise ValueError("Changed source")
    used: set[str] = set()
    for arm in ARMS:
        data = root / arm
        manifest = read(data / "data.json")
        if any(
            digest(data / n) != manifest[n] for n in ("requests.jsonl", "train.jsonl")
        ):
            raise ValueError("Changed training data")
        used.update(r["query"] for r in lines(data / "requests.jsonl"))
    rows, cards = pool(graded)
    unseen = [r for r in rows if r["query"] not in used]
    groups = matched(lines(source / "requests.jsonl"), unseen, count)
    prompts = []
    for i, r in enumerate(groups["teacher"]):
        for order in orders(sorted(r["ids"]), i):
            prompts.append({"query": r["query"], "cards": [cards[j] for j in order]})
    return groups, prompts


def measure(groups: dict, predictions: list[str]):
    if len(predictions) != 2 * len(groups["teacher"]):
        raise ValueError("Missing predictions")
    values: dict[str, list[float]] = {"teacher": [], "community": [], "order_tau": []}
    for i, r in enumerate(groups["teacher"]):
        orders_in = orders(sorted(r["ids"]), i)
        a, b = [
            decode(" ".join(v), order)
            for v, order in zip(predictions[2 * i : 2 * i + 2], orders_in, strict=True)
        ]
        for source in ("teacher", "community"):
            pairs = groups[source][i]["pairs"]
            values[source].append((accuracy(a, pairs) + accuracy(b, pairs)) / 2)
        values["order_tau"].append(
            2 * accuracy(b, [(x, y) for j, x in enumerate(a) for y in a[j + 1 :]]) - 1
        )
    return values


def rotate_queries(prompts):
    return [
        {**p, "query": other["query"]}
        for p, other in zip(prompts, prompts[2:] + prompts[:2], strict=True)
    ]


def title_control(train, groups):
    wins: Counter = Counter()
    losses: Counter = Counter()
    for r in train:
        for a, b in r["pairs"]:
            wins[a] += 1
            losses[b] += 1

    def rate(i):
        return (wins[i] + 1) / (wins[i] + losses[i] + 2)

    def credit(a, b):
        return 0.5 if rate(a) == rate(b) else float(rate(a) > rate(b))

    return {
        k: fmean(fmean(credit(a, b) for a, b in r["pairs"]) for r in groups[k])
        for k in ("teacher", "community")
    }


def reversals(rows, predictions):
    """Match opposite preferences for each pair one to one across requests."""
    credits: dict[tuple, list[float]] = {}
    for i, r in enumerate(rows):
        rankings = [
            decode(" ".join(v), order)
            for v, order in zip(
                predictions[2 * i : 2 * i + 2], orders(sorted(r["ids"]), i), strict=True
            )
        ]
        for a, b in r["pairs"]:
            credits.setdefault((a, b), []).append(
                fmean(rank.index(a) < rank.index(b) for rank in rankings)
            )
    scores: list[float] = []
    for (a, b), xs in credits.items():
        if a < b:
            scores.extend(
                (x + y) / 2 for x, y in zip(xs, credits.get((b, a), []), strict=False)
            )
    return {
        "matched_reversals": len(scores),
        "accuracy": fmean(scores) if scores else None,
    }


def score(root, folder, groups, prompts):
    path = folder / "prompts.jsonl"
    if lines(path) != prompts:
        raise ValueError("Changed prompts")
    base = None
    result = {}
    flips = {}
    for arm in ARMS:
        run = root / f"run-{arm}"
        pred = read(folder / f"{arm}.json")
        if (
            pred["checkpoint"] != digest(run / "run.json")
            or pred["eval"] != digest(path)
            or pred["train"] != digest(root / arm / "train.jsonl")
        ):
            raise ValueError("Mismatched probe results")
        if base is None:
            base = pred["base"]
            result["base"] = measure(groups, base)
        if pred["base"] != base:
            raise ValueError("Different baseline predictions")
        result[arm] = measure(groups, pred["tuned"])
        for label, ballots in (("base", base), (arm, pred["tuned"])):
            flips[label] = {
                kind: reversals(groups[kind], ballots)
                for kind in ("teacher", "community")
            }
    return {
        "queries": len(groups["teacher"]),
        "reversals": flips,
        "title_control": title_control(
            lines(root / "community" / "requests.jsonl"), groups
        ),
        "means": {
            k: {name: fmean(xs) for name, xs in v.items()} for k, v in result.items()
        },
        "teacher_minus_community": {
            name: paired(v, result["community"][name])
            for name, v in result["teacher"].items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "graded", "root", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--score", action="store_true")
    p.add_argument("--rotate", action="store_true")
    args = p.parse_args()
    groups, prompts = examples(args.source, args.graded, args.root, args.count)
    if args.rotate:
        prompts = rotate_queries(prompts)
    if args.score:
        print(json.dumps(score(args.root, args.folder, groups, prompts), indent=2))
    else:
        args.folder.mkdir(mode=0o700)
        write(args.folder / "prompts.jsonl", prompts)
