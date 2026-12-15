"""Prepare LLM distillation examples and score blinded student rankings."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from random import Random
from statistics import fmean

from tsugimi.recommend import Ranker

from .ceiling import recall
from .distill import TEACHER, packet, preferences, validate
from .experiment import _unique_fields
from .feedback import edges, recovery
from .learn import digest, split
from .listwise import decode, orders, preserve
from .listwise_metrics import compare


def stable_pairs(s: dict, answers: list, family: dict, held: set[int]) -> list:
    groups = {family[i] for i in [s["seed"], *s["ids"]]}
    if len(groups) != 9 or groups & held:
        raise ValueError("Family overlap")
    a, b = [
        decode(" ".join(ans), order) if ans else None
        for ans, order in zip(answers, orders(s["ids"], s["seed"]), strict=True)
    ]
    return preferences(a, b)


def examples(query: str, cards: dict, pairs: list, n: int) -> list:
    rows = []
    for j in range(n):
        ids = Random(f"{query}:{j}").sample(sorted(cards), len(cards))
        rows.append(
            {
                "query": query,
                "cards": [cards[i] for i in ids],
                "pairs": [[ids.index(a), ids.index(b)] for a, b in pairs],
            }
        )
    return rows


def read(path: Path) -> dict:
    return json.loads(path.read_text(), object_pairs_hook=_unique_fields)


def lines(path: Path) -> list[dict]:
    return [
        json.loads(line, object_pairs_hook=_unique_fields)
        for line in path.read_text().splitlines()
    ]


def write(path: Path, rows: list) -> None:
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def card(engine: Ranker, i: int) -> list:
    w = engine.works[i]
    return [w["title"], w["genres"][:5]]


def training(engine: Ranker, folder: Path, held: set[int]) -> list:
    slates = read(folder / "manifest.json")["slates"]
    keys = {s["qid"] for s in slates}
    if len(keys) != len(slates):
        raise ValueError("Duplicate training IDs")
    answers = []
    for idx, label in enumerate(("left", "right")):
        packets = lines(folder / f"{label}.jsonl")
        if packets != [
            packet(engine, s, orders(s["ids"], s["seed"])[idx]) for s in slates
        ]:
            raise ValueError("Changed teacher input")
        answers.append(validate(read(folder / f"{label}.json"), keys))
    rows = []
    for s in slates:
        pairs = stable_pairs(s, [a[s["qid"]] for a in answers], engine.family, held)
        if pairs:
            rows.extend(
                examples(s["query"], {i: card(engine, i) for i in s["ids"]}, pairs, 4)
            )
    if not rows:
        raise ValueError("No stable training labels")
    return rows


def prepare(
    engine: Ranker,
    database: Path,
    folder: Path,
    out: Path,
    queries: Path,
    rankings: Path,
) -> None:
    m = read(folder / "manifest.json")
    if (
        m["teacher"] != TEACHER
        or m["catalog"] != digest(database)
        or m["queries"] != digest(queries)
    ):
        raise ValueError("Unexpected teacher or benchmark")
    held, cases = split(lines(queries), engine.family)
    train = training(engine, folder, held)
    by_id = {r["qid"]: r for r in cases}
    private = []
    inputs = []
    seen = set()
    for r in lines(rankings):
        row = by_id[r["qid"]]
        seed = row["references"][0]
        ids = r["rankings"]["hybrid"][:8]
        groups = {engine.family[i] for i in [seed, *ids]}
        if (
            row["query"] != r["query"]
            or len(groups) != 9
            or engine.family[seed] in seen
        ):
            raise ValueError("Invalid evaluation list")
        seen.add(engine.family[seed])
        s = {"qid": r["qid"], "seed": seed, "query": r["query"], "ids": ids}
        s["tail"] = r["rankings"]["hybrid"][8:10]
        private.append(s)
        for order in orders(ids, seed):
            inputs.append(
                {"query": s["query"], "cards": [card(engine, i) for i in order]}
            )
    if not private:
        raise ValueError("Empty evaluation")
    out.mkdir(mode=0o700)
    write(out / "train.jsonl", train)
    write(out / "eval.jsonl", inputs)
    write(out / "private.jsonl", private)
    sample = Random(42).sample(private, min(24, len(private)))
    for idx, label in enumerate(("left", "right")):
        write(
            out / f"{label}.jsonl",
            [packet(engine, s, orders(s["ids"], s["seed"])[idx]) for s in sample],
        )
    files: dict = {p.name: digest(p) for p in out.glob("*.jsonl")}
    files.update(
        catalog=digest(database),
        source_rankings=digest(rankings),
        teacher=TEACHER,
        teacher_files={p.name: digest(p) for p in folder.glob("*.json*")},
    )
    (out / "data.json").write_text(json.dumps(files, indent=2))
    print(
        json.dumps(
            {
                "train_rows": len(train),
                "pairs": sum(len(r["pairs"]) for r in train) // 4,
                "eval": len(private),
            }
        )
    )


def accuracy(order: list[int], pairs: list[tuple[int, int]]) -> float:
    return fmean(order.index(a) < order.index(b) for a, b in pairs)


def assess(
    engine: Ranker,
    database: Path,
    folder: Path,
    predictions: Path,
    graph: Path,
    *,
    per_query: bool = False,
) -> dict:
    meta = read(folder / "data.json")
    if digest(database) != meta["catalog"]:
        raise ValueError("Different evaluation catalog")
    for name in ("eval.jsonl", "private.jsonl", "left.jsonl", "right.jsonl"):
        if digest(folder / name) != meta[name]:
            raise ValueError("Changed evaluation inputs")
    cases = lines(folder / "private.jsonl")
    lookup = {s["qid"]: s for s in cases}
    selected = [lookup[p["qid"]] for p in lines(folder / "left.jsonl")]
    teacher = {}
    if (folder / "left.json").exists() or (folder / "right.json").exists():
        labels = [
            validate(read(folder / f"{side}.json"), {s["qid"] for s in selected})
            for side in ("left", "right")
        ]
        for s in selected:
            pairs = stable_pairs(s, [a[s["qid"]] for a in labels], engine.family, set())
            if pairs:
                teacher[s["qid"]] = pairs
    votes = edges(graph, engine)
    result = read(predictions)
    if result["eval"] != meta["eval.jsonl"] or result["train"] != meta["train.jsonl"]:
        raise ValueError("Different student run")
    output: dict = {}
    scores = {}
    individual = {}
    for name in ("hybrid", "base", "tuned"):
        methods = result.get(name, [])
        if name != "hybrid" and len(methods) != 2 * len(cases):
            raise ValueError("Missing predictions")
        tau = []
        agreement = []
        ndcg = []
        recalls: dict[str, list[float]] = {}
        for j, s in enumerate(cases):
            seed = s["seed"]
            ids = s["ids"]
            truth = {i: v for i, v in votes[seed].items() if v >= 3}
            ranked = ids
            if methods:
                ballots = []
                for response, order in zip(
                    methods[2 * j : 2 * j + 2], orders(ids, seed), strict=True
                ):
                    if not isinstance(response, str) or len(response) != 8:
                        raise ValueError("Invalid student ranking")
                    ballots.append(decode(" ".join(response), order))
                stats = compare(ids, ballots, {}, engine.family)
                tau.append(stats["mean_pairwise_kendall_tau"])
                ranked = preserve(ids, stats["consensus"], engine.upcoming)
            if s["qid"] in teacher:
                agreement.append(accuracy(ranked, teacher[s["qid"]]))
            # Rank eight candidates and leave positions 9–10 fixed.
            full = ranked + s["tail"]
            ndcg.append(recovery(full, truth, engine.family))
            for key, value in recall(full, truth, engine.family).items():
                recalls.setdefault(key, []).append(value)
        if name == "tuned":
            individual = {
                **recalls,
                "observed_vote_ndcg@10": ndcg,
                "teacher_pair_accuracy": agreement,
                "mean_order_tau": tau,
            }
        scores[name] = ndcg
        output[name] = {
            **{k: fmean(v) for k, v in recalls.items()},
            "observed_vote_ndcg@10": fmean(ndcg),
            "teacher_pair_accuracy": fmean(agreement) if agreement else None,
            "mean_order_tau": fmean(tau) if tau else None,
        }
    from statistics import quantiles

    for name in ("base", "hybrid"):
        rng = Random(42)
        delta = [a - b for a, b in zip(scores["tuned"], scores[name], strict=True)]
        cuts = quantiles(
            (fmean(rng.choices(delta, k=len(delta))) for _ in range(10000)),
            n=40,
            method="inclusive",
        )
        output["tuned"][f"delta_vs_{name}_ci95"] = [cuts[0], cuts[-1]]
    return {
        **({"per_query": individual} if per_query else {}),
        "queries": len(cases),
        "teacher_queries": len(teacher),
        "teacher_pairs": sum(map(len, teacher.values())),
        "metrics": output,
        "predictions": digest(predictions),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    p.add_argument("--teacher", type=Path, default=Path(".tsugimi/distill-v1"))
    p.add_argument("--queries", type=Path, default=Path(".tsugimi/benchmark.jsonl"))
    p.add_argument(
        "--rankings", type=Path, default=Path(".tsugimi/fit-v2/rankings.jsonl")
    )
    p.add_argument("--predictions", type=Path)
    p.add_argument("--graph", type=Path, default=Path(".cache/ratings/anime_anime.csv"))
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        if args.predictions:
            print(
                json.dumps(
                    assess(
                        Ranker(db),
                        args.database,
                        args.out,
                        args.predictions,
                        args.graph,
                    ),
                    indent=2,
                )
            )
        else:
            prepare(
                Ranker(db),
                args.database,
                args.teacher,
                args.out,
                args.queries,
                args.rankings,
            )
