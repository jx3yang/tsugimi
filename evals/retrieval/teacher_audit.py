"""Audit full-list teacher rankings against the students and two historical graphs."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from tsugimi.recommend import Ranker

from .distill import packet, validate
from .feedback import edges, recovery
from .learn import digest
from .listwise import decode, orders, preserve
from .listwise_metrics import compare
from .lm_student import lines, read, write
from .suggestions import suggestions


def gain_counts(votes: dict, family: dict) -> dict:
    gains: dict = {}
    for i, v in votes.items():
        gains[family[i]] = max(gains.get(family[i], 0), v)
    return gains


def rank(
    ids: list[int], seed: int, responses: list[str], family: dict, upcoming: set[int]
) -> tuple[list[int], dict]:
    ballots = [
        decode(" ".join(answer), order)
        for answer, order in zip(responses, orders(ids, seed), strict=True)
    ]
    stats = compare(ids, ballots, {}, family)
    return preserve(ids, stats["consensus"], upcoming), stats


def teachers(
    engine: Ranker, data: Path, extra: Path, cases: list, prepare: bool
) -> dict:
    if prepare:
        extra.mkdir(mode=0o700)
    labels = {}
    for idx, side in enumerate(("left", "right")):
        original = {x["qid"] for x in lines(data / f"{side}.jsonl")}
        groups = [(data / side, [c for c in cases if c["qid"] in original])]
        rest = [c for c in cases if c["qid"] not in original]
        groups.extend(
            (extra / f"{side}{j // 24}", rest[j : j + 24])
            for j in range(0, len(rest), 24)
        )
        answers = {}
        for path, group in groups:
            expected = {
                s["qid"]: packet(engine, s, orders(s["ids"], s["seed"])[idx])
                for s in group
            }
            source = path.with_suffix(".jsonl")
            if prepare and path.parent == extra:
                write(source, list(expected.values()))
            rows = lines(source)
            if len(rows) != len(expected) or {r["qid"]: r for r in rows} != expected:
                raise ValueError("Unexpected teacher input")
            if not prepare:
                answers.update(validate(read(path.with_suffix(".json")), set(expected)))
        labels[side] = answers
    return labels


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    output: dict = {"queries": len(rows)}
    for name in rows[0]:
        values = [r[name] for r in rows]
        delta = [r[name] - r["hybrid"] for r in rows]
        cuts = None
        if len(rows) > 1 and name == "teacher":
            rng = Random(42)
            points = quantiles(
                (fmean(rng.choices(delta, k=len(rows))) for _ in range(10000)),
                n=40,
                method="inclusive",
            )
            cuts = [points[0], points[-1]]
        output[name] = {
            "mean": fmean(values),
            "wins": sum(d > 0 for d in delta),
            "losses": sum(d < 0 for d in delta),
            "ties": delta.count(0),
        }
        if cuts:
            output[name]["delta_ci95"] = cuts
    return output


def audit(
    engine: Ranker, cases: list, labels: dict, predictions: dict, old: dict, new: dict
) -> dict:
    results: dict = {
        k: [] for k in ("votes", "stable_votes", "binary_2025", "all_counts")
    }
    counts: Counter = Counter()
    tau = []
    examples = []
    for j, s in enumerate(cases):
        seed, ids, qid = s["seed"], s["ids"], s["qid"]
        family = engine.family
        truth = {i: v for i, v in old[seed].items() if v >= 3}
        gain = gain_counts(truth, family)
        full = ids + s["tail"]
        if len({family[i] for i in full + [seed]}) != 11:
            raise ValueError("Expected ten distinct other families")
        known = sum(family[i] in gain for i in full)
        counts["observed_slots"] += known
        counts["no_gain_queries"] += known == 0
        counts["no_gain_top8"] += not any(family[i] in gain for i in ids)
        counts["observed_families"] += len(gain)
        counts["any_counts_slots"] += sum(
            family[i] in gain_counts(old[seed], family) for i in full
        )
        newer = dict.fromkeys(new.get(seed, ()), 1)
        counts["newer_slots"] += sum(
            family[i] in gain_counts(newer, family) for i in full
        )
        counts["post2022_slots"] += sum(
            (engine.works[i].get("year") or 0) > 2022 for i in full
        )
        ballots = [labels[k][qid] for k in ("left", "right")]
        if not all(ballots):
            counts["abstained"] += 1
            continue
        teacher, stats = rank(ids, seed, ballots, family, engine.upcoming)
        tau.append(stats["mean_pairwise_kendall_tau"])
        rankings = {"hybrid": ids, "teacher": teacher}
        for name, methods in predictions.items():
            rankings[name] = rank(
                ids, seed, methods[2 * j : 2 * j + 2], family, engine.upcoming
            )[0]
        for name, target in (
            ("votes", truth),
            ("binary_2025", newer),
            ("all_counts", old[seed]),
        ):
            if target:
                gains = gain_counts(target, family)
                ideal = sorted(ids, key=lambda i: -gains.get(family[i], 0))
                rankings["oracle"] = preserve(ids, ideal, engine.upcoming)
                results[name].append(
                    {
                        k: recovery(r + s["tail"], target, family)
                        for k, r in rankings.items()
                    }
                )
        row = results["votes"][-1]
        if stats["mean_pairwise_kendall_tau"] >= 0.5 and stats["top3_overlap"] >= 2 / 3:
            results["stable_votes"].append(row)
        examples.append(
            {
                "query": s["query"],
                "scores": row,
                "qid": qid,
                "teacher_first": engine.works[teacher[0]]["title"],
                "hybrid_first": engine.works[ids[0]]["title"],
            }
        )
    return {
        "coverage": dict(counts),
        "top_positions": {
            name: dict(Counter(order[0] for order in methods))
            for name, methods in predictions.items()
        },
        "teacher_tau": fmean(tau) if tau else None,
        **{name: summary(rows) for name, rows in results.items() if rows},
        "examples": examples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".tsugimi"))
    p.add_argument("--ratings", type=Path, default=Path(".cache/ratings"))
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    root = args.root
    folder = root / "lm-v2"
    meta = read(folder / "data.json")
    db = root / "research.sqlite"
    if (
        digest(db) != meta["catalog"]
        or digest(folder / "private.jsonl") != meta["private.jsonl"]
    ):
        raise ValueError("Unexpected catalog or case list")
    cases = lines(folder / "private.jsonl")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        engine = Ranker(conn)
        labels = teachers(engine, folder, root / "teacher-audit", cases, args.prepare)
        if args.prepare:
            return
        predictions = {}
        for name in ("letter", "relevance"):
            run = read(root / f"qwen3-{name}-v2" / "predictions.json")
            if run["eval"] != meta["eval.jsonl"] or run["train"] != meta["train.jsonl"]:
                raise ValueError("Mismatched student inputs")
            for stage in ("base", "tuned"):
                predictions[f"{name}_{stage}"] = run[stage]
        result = audit(
            engine,
            cases,
            labels,
            predictions,
            edges(args.ratings / "anime_anime.csv", engine),
            suggestions(args.ratings / "recommendations-2025.csv", engine),
        )
        result["teacher_files"] = {
            str(path): digest(path)
            for path in [
                folder / "left.json",
                folder / "right.json",
                *(root / "teacher-audit").glob("*[0-9].json"),
            ]
        }
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
