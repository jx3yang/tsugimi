"""Diagnose listwise distillation with fixed lists, query swaps and slot rotations."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path
from statistics import fmean

from tsugimi.recommend import Ranker

from .compare_students import paired
from .feedback import edges, recovery
from .learn import digest
from .listwise import decode, orders, preserve
from .lm_student import accuracy, card, lines, read, stable_pairs, write
from .multi_probe import rotate_queries
from .suggestions import suggestions
from .teacher_audit import gain_counts, rank


def inputs(data):
    original = lines(data / "eval.jsonl")
    rows = original + rotate_queries(original)
    for n in (1, 2, 3):
        for i, r in enumerate(original):
            shift = n if i % 2 == 0 else -n
            cards = r["cards"]
            rows.append({**r, "cards": cards[shift:] + cards[:shift]})
    train = lines(data / "train.jsonl")
    for r in train[::8]:
        for cards in (r["cards"], r["cards"][::-1]):
            rows.append({"query": r["query"], "cards": cards})
    return rows


def agreement(a, b):
    return accuracy(a, list(combinations(b, 2)))


def probe(data, run, path, cases, engine):
    pred = read(path.with_suffix(".json"))
    prompt = path.with_suffix(".jsonl")
    if (
        lines(prompt) != inputs(data)
        or pred["eval"] != digest(prompt)
        or pred["checkpoint"] != digest(run / "run.json")
        or pred["train"] != digest(data / "train.jsonl")
    ):
        raise ValueError("Probe drift")
    m = 2 * len(cases)
    values = pred["tuned"]
    original = read(run / "predictions.json")["tuned"]
    train = lines(data / "train.jsonl")[::8]
    if len(values) != 5 * m + 2 * len(train):
        raise ValueError("Missing probe responses")
    fit = []
    for i, r in enumerate(train):
        ids = list(range(8))
        for j, order in enumerate((ids, ids[::-1])):
            ballot = decode(" ".join(values[5 * m + 2 * i + j]), order)
            fit.append(accuracy(ballot, r["pairs"]))
    labels = [read(data / f"{side}.json") for side in ("left", "right")]
    held = []
    changed = []
    for i, s in enumerate(cases):
        ids = s["ids"]
        pair = orders(ids, s["seed"])
        targets = stable_pairs(s, [a[s["qid"]] for a in labels], engine.family, set())
        results = []
        ballots = []
        for k, n in enumerate((0, 0, 1, 2, 3)):
            first = pair[0][n:] + pair[0][:n]
            votes = [
                decode(" ".join(values[k * m + 2 * i + j]), order)
                for j, order in enumerate((first, first[::-1]))
            ]
            ballots.append(votes)
            scores = {v: sum(o.index(v) for o in votes) for v in ids}
            results.append(
                preserve(ids, sorted(ids, key=scores.__getitem__), engine.upcoming)
            )
        if targets:
            held.append([accuracy(v, targets) for v in ballots[0]])
        changed.append((results, ballots))
    return changed, {
        "held_direction_accuracy": [fmean(row[j] for row in held) for j in (0, 1)],
        "held_count": len(held),
        "train_direction_accuracy": [fmean(fit[j::2]) for j in (0, 1)],
        "exact_replay_ballots": sum(
            a == b for a, b in zip(values[:m], original, strict=True)
        ),
    }


def report(engine, root, folder):
    data = root / "paired-v1/teacher"
    cases = lines(data / "private.jsonl")
    expected = [
        {"query": s["query"], "cards": [card(engine, i) for i in order]}
        for s in cases
        for order in orders(s["ids"], s["seed"])
    ]
    if lines(data / "eval.jsonl") != expected:
        raise ValueError("Card mapping changed")
    labels = [read(data / f"{side}.json") for side in ("left", "right")]
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    newer = suggestions(Path(".cache/ratings/recommendations-2025.csv"), engine)
    methods = {}
    diagnostics = {}
    for name in ("paired-v1", "arms-v1"):
        d = root / name
        for arm in ("teacher", "community", "mixed"):
            run = d / f"run-{arm}"
            pred = read(run / "predictions.json")
            if any(
                digest(d / arm / n) != digest(data / n)
                for n in ("private.jsonl", "eval.jsonl", "left.json", "right.json")
            ):
                raise ValueError("Different evaluation inputs")
            if (
                pred["eval"] != digest(data / "eval.jsonl")
                or pred["checkpoint"] != digest(run / "run.json")
                or pred["train"] != digest(d / arm / "train.jsonl")
            ):
                raise ValueError("Mismatched run")
            key = f"{name}/{arm}"
            methods[key] = pred["tuned"]
            if arm == "teacher":
                methods["base"] = pred["base"]
                changed, stats = probe(d / arm, run, folder / name, cases, engine)
                diagnostics[key] = stats
                stats["same_top"] = [
                    sum(results[0][0] == results[k][0] for results, _ in changed)
                    for k in range(1, 5)
                ]
                stats["agreement"] = [
                    fmean(agreement(results[0], results[k]) for results, _ in changed)
                    for k in range(1, 5)
                ]
                stats["same_vote_top"] = sum(v[0][0] == v[1][0] for _, v in changed)
                stats["orderings"] = [r for r, _ in changed]
    rows = []
    for j, s in enumerate(cases):
        seed = s["seed"]
        ids = s["ids"]
        truth = {i: v for i, v in votes[seed].items() if v >= 3}
        gain = gain_counts(truth, engine.family)
        rankings = {"hybrid": ids}
        tau = {}
        for k, v in {
            "astra": [a[s["qid"]] for a in labels],
            **{name: preds[2 * j : 2 * j + 2] for name, preds in methods.items()},
        }.items():
            rankings[k], stats = rank(ids, seed, v, engine.family, engine.upcoming)
            tau[k] = stats["mean_pairwise_kendall_tau"]
        for name, diag in diagnostics.items():
            for n, r in enumerate(diag["orderings"][j]):
                rankings[f"{name}-{n}"] = r
        for key in methods:
            rest = [i for i in rankings[key] if i != ids[0]]
            rankings[key + "-pin"] = preserve(ids, [ids[0], *rest], engine.upcoming)
        scores = {}
        for name, target in (
            ("votes", truth),
            ("all", votes[seed]),
            ("new", dict.fromkeys(newer.get(seed, ()), 1)),
        ):
            if target:
                scores[name] = {
                    k: recovery(r + s["tail"], target, engine.family)
                    for k, r in rankings.items()
                }
        rows.append(
            {
                "seed": engine.works[seed]["title"],
                "tau": tau,
                "votes": {str(i): gain.get(engine.family[i], 0) for i in ids},
                "titles": {str(i): engine.works[i]["title"] for i in ids},
                "year": {str(i): engine.works[i].get("year") for i in ids},
                "raw": {
                    str(i): gain_counts(votes[seed], engine.family).get(
                        engine.family[i], 0
                    )
                    for i in ids
                },
                "rankings": rankings,
                "scores": scores,
            }
        )
    for dstat in diagnostics.values():
        del dstat["orderings"]
    summary = {}
    for k in rows[0]["rankings"]:
        deltas = [
            r["scores"]["votes"][k] - r["scores"]["votes"]["hybrid"] for r in rows
        ]
        tops = [r["votes"][str(r["rankings"][k][0])] for r in rows]
        before = [r["votes"][str(r["rankings"]["hybrid"][0])] for r in rows]
        summary[k] = {
            "post2022_top": sum(
                (r["year"][str(r["rankings"][k][0])] or 0) > 2022 for r in rows
            ),
            "astra_top_match": sum(
                r["rankings"][k][0] == r["rankings"]["astra"][0] for r in rows
            ),
            "mean_astra_first_rank": fmean(
                r["rankings"][k].index(r["rankings"]["astra"][0]) + 1 for r in rows
            ),
            "scores": [
                fmean(r["scores"][v][k] for r in rows if v in r["scores"])
                for v in ("votes", "all", "new")
            ],
            "wins": sum(d > 1e-10 for d in deltas),
            "losses": sum(d < -1e-10 for d in deltas),
            "top_supported": sum(t > 0 for t in tops),
            "top_lost": sum(a > 0 and not b for a, b in zip(before, tops, strict=True)),
            "top_gained": sum(
                b > 0 and not a for a, b in zip(before, tops, strict=True)
            ),
            "top_same": sum(
                r["rankings"][k][0] == r["rankings"]["hybrid"][0] for r in rows
            ),
            "tau": fmean(r["tau"].get(k, 0) for r in rows),
        }
    for k in methods:
        if k == "base":
            continue
        directory, arm = k.split("/")
        saved = read(root / directory / f"run-{arm}" / "metrics.json")
        if (
            abs(
                summary[k]["scores"][0]
                - saved["metrics"]["tuned"]["observed_vote_ndcg@10"]
            )
            > 1e-10
        ):
            raise ValueError("Score replay mismatch")
    for key, stats in diagnostics.items():
        for method in (key, key + "-pin"):
            summary[method]["vs_hybrid"] = paired(
                [r["scores"]["votes"][method] for r in rows],
                [r["scores"]["votes"]["hybrid"] for r in rows],
            )
        for flag in (True, False):
            subset = [
                r
                for r in rows
                if (r["rankings"]["hybrid"][0] == r["rankings"]["astra"][0]) == flag
            ]
            if subset:
                stats["shared_first" if flag else "different_first"] = {
                    "n": len(subset),
                    "matched_teacher": sum(
                        r["rankings"][key][0] == r["rankings"]["astra"][0]
                        for r in subset
                    ),
                    "scores": {
                        k: fmean(r["scores"]["votes"][k] for r in subset)
                        for k in ("hybrid", "astra", key)
                    },
                }
    return {"diagnostics": diagnostics, "summary": summary, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    root = Path(".tsugimi")
    if args.prepare:
        args.folder.mkdir(mode=0o700)
        for name in ("paired-v1", "arms-v1"):
            write(args.folder / f"{name}.jsonl", inputs(root / name / "teacher"))
    else:
        with closing(
            sqlite3.connect(
                (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as db:
            print(json.dumps(report(Ranker(db), root, args.folder)))
