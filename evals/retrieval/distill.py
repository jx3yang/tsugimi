"""Blind, mirrored teacher rankings and local preference distillation."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tsugimi.research import Settings

from .feedback import edges
from .learn import digest, split
from .listwise import orders

TEACHER = "gpt-6.3-astra"
WIDTH = 8


def prepare(database: Path, queries: Path, graph: Path, out: Path, n: int = 24):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Settings("hybrid").ranker(db, database)
        held, _ = split(
            list(map(json.loads, queries.read_text().splitlines())), engine.family
        )
        votes = edges(graph, engine)
        used = set(held)
        slates: list[dict] = []
        for seed in sorted(votes, key=lambda i: (-len(votes[i]), i)):
            group = engine.family[seed]
            if group in used:
                continue
            query = "anime like " + engine.works[seed]["title"]
            result = engine.query(query, "anime", 100)
            if result.get("references") != [seed] or result.get("unresolved"):
                continue
            candidates = [
                h["id"]
                for h in result["hits"]
                if not h["upcoming"] and engine.family[h["id"]] not in held
            ]
            if len(candidates) < WIDTH:
                continue
            ids = candidates[:5]
            seen = {engine.family[i] for i in ids}
            for i in sorted(votes[seed], key=lambda i: (-votes[seed][i], i)):
                if engine.family[i] not in seen | held and i not in engine.upcoming:
                    ids.append(i)
                    seen.add(engine.family[i])
                if len(ids) == 7:
                    break
            for i in reversed(candidates):
                if engine.family[i] not in seen:
                    ids.append(i)
                    seen.add(engine.family[i])
                if len(ids) == WIDTH:
                    break
            slates.append(
                {
                    "qid": f"q{len(slates) + 1:02}",
                    "query": query,
                    "seed": seed,
                    "ids": ids,
                }
            )
            used.add(group)
            if len(slates) == n:
                break
        if len(slates) != n:
            raise ValueError("Insufficient distinct training families")
        out.mkdir(mode=0o700)
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "teacher": TEACHER,
                    "catalog": digest(database),
                    "queries": digest(queries),
                    "vectors": digest(database.with_name("vectors.npz")),
                    "graph": digest(graph),
                    "slates": slates,
                }
            )
        )
        for index, label in enumerate(("left", "right")):
            with (out / f"{label}.jsonl").open("x") as f:
                for s in slates:
                    order = orders(s["ids"], s["seed"])[index]
                    print(
                        json.dumps(
                            packet(engine, s, order),
                            ensure_ascii=False,
                        ),
                        file=f,
                    )


def packet(engine, s: dict, order: list[int]) -> dict:
    cards = {
        chr(65 + j): [engine.works[i]["title"], engine.works[i]["genres"][:5]]
        for j, i in enumerate(order)
    }
    return {"qid": s["qid"], "query": s["query"], "candidates": cards}


def validate(answers: dict, expected: set[str]) -> dict:
    if not isinstance(answers, dict) or set(answers) != expected:
        raise ValueError("Missing or unexpected teacher request")
    for answer in answers.values():
        if answer is not None and (
            not isinstance(answer, str) or sorted(answer) != list("ABCDEFGH")
        ):
            raise ValueError("Invalid teacher permutation")
    return answers


def preferences(a: list[int] | None, b: list[int] | None) -> list[tuple[int, int]]:
    if not a or not b:
        return []
    pairs = [
        (i, j) for k, i in enumerate(a) for j in a[k + 1 :] if b.index(i) < b.index(j)
    ]
    # Require Kendall tau >= 0.5 and two of the top three in common.
    if len(pairs) < 21 or len(set(a[:3]) & set(b[:3])) < 2:
        return []
    return pairs


def distill(database: Path, queries: Path, graph: Path, out: Path, audience: Path):
    from .colikes import load
    from .experiment import _unique_fields
    from .learn import FIELDS, evaluate_models, features, fit
    from .listwise import decode

    index = load(audience, database)
    manifest = json.loads((out / "manifest.json").read_text())
    for name, path in (
        ("queries", queries),
        ("catalog", database),
        ("graph", graph),
        ("vectors", database.with_name("vectors.npz")),
    ):
        if manifest[name] != digest(path) or manifest["teacher"] != TEACHER:
            raise ValueError("Changed distillation inputs")
    slates = manifest["slates"]
    expected = {s["qid"] for s in slates}
    if len(expected) != len(slates):
        raise ValueError("Repeated request")
    labels = ("left", "right")
    answers = [
        validate(
            json.loads(
                (out / f"{name}.json").read_text(), object_pairs_hook=_unique_fields
            ),
            expected,
        )
        for name in labels
    ]
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Settings("hybrid").ranker(db, database)
        held, rows = split(
            list(map(json.loads, queries.read_text().splitlines())), engine.family
        )
        for idx, label in enumerate(labels):
            actual = [
                json.loads(line, object_pairs_hook=_unique_fields)
                for line in (out / f"{label}.jsonl").read_text().splitlines()
            ]
            if actual != [
                packet(engine, s, orders(s["ids"], s["seed"])[idx]) for s in slates
            ]:
                raise ValueError("Teacher candidate mapping changed")
        matrices: dict[str, list] = {"content": [], "collaborative": []}
        accepted = []
        history = set()
        for s in slates:
            seed = s["seed"]
            groups = {engine.family[i] for i in [seed, *s["ids"]]}
            if (
                len(s["ids"]) != WIDTH
                or groups & held
                or len(groups) != WIDTH + 1
                or engine.family[seed] in history
            ):
                raise ValueError("Invalid family split")
            history.add(engine.family[seed])
            ballots = []
            for label, answer, order in zip(
                labels, answers, orders(s["ids"], seed), strict=True
            ):
                ballot_text = answer[s["qid"]]
                ballots.append(
                    decode(" ".join(ballot_text), order) if ballot_text else None
                )
            pairs = preferences(*ballots)
            if not pairs:
                continue
            accepted.append(s["qid"])
            for name, x in matrices.items():
                vectors = {
                    i: features(
                        engine, seed, i, index if name == "collaborative" else None
                    )
                    for i in s["ids"]
                }
                for i, j in pairs:
                    x.append(
                        [a - b for a, b in zip(vectors[i], vectors[j], strict=True)]
                    )
        if not accepted:
            raise ValueError("No stable teacher rankings")
        models = {
            name: {
                "fit_seeds": len(accepted),
                "pairs": len(x),
                "weights": dict(zip(FIELDS, fit(x), strict=True)),
            }
            for name, x in matrices.items()
        }
        report = evaluate_models(
            engine, edges(graph, engine), held, rows, models, index
        )
    target = out / "students"
    target.mkdir(mode=0o700)
    with (target / "rankings.jsonl").open("x") as f:
        for example in report.pop("examples"):
            print(json.dumps(example), file=f)
    report.update(
        inputs={
            "catalog": manifest["catalog"],
            "vectors": manifest["vectors"],
            "audience": digest(audience),
        },
        source=manifest["graph"],
        queries=manifest["queries"],
        rankings_sha256=digest(target / "rankings.jsonl"),
        teacher=TEACHER,
        accepted=accepted,
        files={p.name: digest(p) for p in out.glob("*.json*")},
    )
    (target / "model.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    p.add_argument("--queries", type=Path, default=Path(".tsugimi/benchmark.jsonl"))
    p.add_argument("--graph", type=Path, default=Path(".cache/ratings/anime_anime.csv"))
    p.add_argument("--audience", type=Path, default=Path(".tsugimi/colikes.npz"))
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.database, args.queries, args.graph, args.out, n=args.count)
    else:
        distill(args.database, args.queries, args.graph, args.out, args.audience)
