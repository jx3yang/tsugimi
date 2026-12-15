"""Fit and evaluate a private pairwise reranker on aggregate recommendations."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from hashlib import file_digest
from importlib import import_module
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from typing import Any

from tsugimi.recommend import Ranker
from tsugimi.research import Settings

from .feedback import DIGEST, edges, recovery

FIELDS = (
    "metadata_cosine",
    "plot_cosine",
    "genre_overlap",
    "shared_format",
    "year_proximity",
    "quality_prior",
    "audience_cosine",
)


def split(cases: list[dict], family: dict[int, int]) -> tuple[set[int], list[dict]]:
    if any(row["split"] != "smoke" for row in cases):
        raise ValueError("Expected synthetic benchmark")
    rows = [r for r in cases if r["task"] == "similar" and len(r["references"]) == 1]
    return {family[r["references"][0]] for r in rows}, rows


def contrasts(
    votes: dict[int, dict[int, int]], family: dict[int, int], blocked: set[int]
):
    """Prefer more recommendations among observed, distinct candidate families."""
    for seed, counts in sorted(votes.items()):
        if family[seed] in blocked:
            continue
        representatives: dict[int, tuple[int, int]] = {}
        for candidate, count in counts.items():
            group = family[candidate]
            if group not in blocked and group != family[seed]:
                representatives[group] = max(
                    (count, -candidate), representatives.get(group, (0, 0))
                )
        pairs = [
            (seed, -a, -b)
            for (va, a), (vb, b) in combinations(
                sorted(representatives.values(), reverse=True), 2
            )
            if va > vb
        ]
        # Limit the leverage of highly connected titles.
        yield from Random(seed).sample(pairs, min(64, len(pairs)))


def fit(differences: list[list[float]]) -> list[float]:
    """L2-regularized pairwise logistic loss, fixed full-batch gradient steps."""
    np = import_module("numpy")
    x = np.asarray(differences, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid or empty training contrasts")
    w = np.zeros(x.shape[1])
    for _ in range(400):
        gradient = x.T @ (1 / (1 + np.exp(np.clip(x @ w, -40, 40)))) / len(x)
        w += gradient - 0.01 * w
    return w.tolist()


def features(engine: Ranker, a: int, b: int, audience: Any = None) -> list[float]:
    if engine.channel is None:
        raise ValueError("Expected a semantic catalog")
    vec = engine.channel
    av, bv = engine.vectors[a], engine.vectors[b]
    m, n = engine.works[a], engine.works[b]
    g, h = set(m["genres"]), set(n["genres"])
    return [
        math.fsum(v * bv.get(t, 0.0) for t, v in av.items()),
        float(vec.matrix[vec.positions[a]] @ vec.matrix[vec.positions[b]]),
        len(g & h) / max(1, len(g | h)),
        float(m.get("format") == n.get("format")),
        math.exp(-abs(m["year"] - n["year"]) / 10)
        if m.get("year") and n.get("year")
        else 0.0,
        engine.prior[b],
        float(audience.score(a, b)) if audience is not None else 0.0,
    ]


def rank(hits: list[dict], score: Callable[[int], float]) -> list[dict]:
    """Only reorder available candidates. Retain franchise and preview constraints."""
    available = sorted(
        (h for h in hits if not h["upcoming"]), key=lambda h: -score(h["id"])
    )
    it = iter(available)
    return [
        {**(h if h["upcoming"] else next(it)), "rank": j} for j, h in enumerate(hits, 1)
    ]


def train(engine: Ranker, graph: dict, held: set[int], audience: Any = None) -> dict:
    differences = []
    seeds = set()
    cache = {}
    for seed, best, other in contrasts(graph, engine.family, held):
        seeds.add(seed)
        for i in (best, other):
            if (seed, i) not in cache:
                cache[seed, i] = features(engine, seed, i, audience)
        differences.append(
            [x - y for x, y in zip(cache[seed, best], cache[seed, other], strict=True)]
        )
    return {
        "fit_seeds": len(seeds),
        "pairs": len(differences),
        "weights": dict(zip(FIELDS, fit(differences), strict=True)),
    }


def rerank(
    engine: Ranker, result: dict, weights: dict, audience: Any = None
) -> list[dict]:
    if len(result.get("references", [])) != 1 or result["strategy"] != "similar":
        raise ValueError("One resolved reference required")
    seed = result["references"][0]

    def score(i: int) -> float:
        return math.sumprod(
            features(engine, seed, i, audience), [weights[k] for k in FIELDS]
        )

    return rank(result["hits"], score)


def experiment(
    engine: Ranker, graph: dict, cases: list[dict], audience: Any = None
) -> dict:
    held, rows = split(cases, engine.family)
    models = {"content": train(engine, graph, held)}
    if audience is not None:
        models["collaborative"] = train(engine, graph, held, audience)
    return evaluate_models(engine, graph, held, rows, models, audience)


def evaluate_models(
    engine: Ranker,
    graph: dict,
    held: set[int],
    rows: list[dict],
    models: dict,
    audience: Any = None,
) -> dict:
    scores: dict[str, list[float]] = defaultdict(list)
    examples = []
    groups = []
    for r in rows:
        seed = r["references"][0]
        truth = {i: v for i, v in graph.get(seed, {}).items() if v >= 3}
        if len({engine.family[i] for i in truth}) < 5:
            continue
        result = engine.query(r["query"], "anime", 100)
        if result.get("references") != [seed] or result.get("unresolved"):
            raise ValueError("Benchmark title resolution mismatch")
        rankings = {"hybrid": result["hits"]}
        for name, model in models.items():
            rankings[name] = rerank(
                engine,
                result,
                model["weights"],
                audience if name == "collaborative" else None,
            )
        ids = {name: [h["id"] for h in hits] for name, hits in rankings.items()}
        for name, ranked in ids.items():
            scores[name].append(recovery(ranked, truth, engine.family))
        groups.append(engine.family[seed])
        examples.append(
            {"qid": r["qid"], "query": r["query"], "task": "similar", "rankings": ids}
        )
    if len(groups) < 2 or len(groups) != len(set(groups)):
        raise ValueError("Need distinct evaluation families for paired intervals")
    intervals = {}
    for name in models:
        delta = [b - a for a, b in zip(scores["hybrid"], scores[name], strict=True)]
        rng = Random(42)
        cuts = quantiles(
            (fmean(rng.choices(delta, k=len(delta))) for _ in range(10000)),
            n=40,
            method="inclusive",
        )
        intervals[name] = [cuts[0], cuts[-1]]
    return {
        "models": models,
        "blocked_families": len(held),
        "evaluated": len(groups),
        "observed_vote_ndcg@10": {n: fmean(s) for n, s in scores.items()},
        "delta_vs_hybrid_ci95": intervals,
        "examples": examples,
    }


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--audience", type=Path)
    p.add_argument("--query")
    p.add_argument("--graph", type=Path, default=Path(".cache/ratings/anime_anime.csv"))
    p.add_argument("--queries", type=Path, default=Path(".tsugimi/benchmark.jsonl"))
    args = p.parse_args()
    manifest = args.folder / "model.json"
    inputs = {
        "catalog": digest(args.database),
        "vectors": digest(args.database.with_name("vectors.npz")),
        "audience": digest(args.audience) if args.audience else None,
    }
    audience = None
    if args.audience:
        from .colikes import load

        audience = load(args.audience, args.database)
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Settings("hybrid").ranker(db, args.database)
        if args.query:
            model = json.loads(manifest.read_text())
            if model["inputs"] != inputs:
                raise ValueError("Model inputs changed")
            name = "collaborative" if audience is not None else "content"
            result = engine.query(args.query, "anime", 100)
            hits = rerank(engine, result, model["models"][name]["weights"], audience)
            print(
                json.dumps(
                    {
                        "method": name,
                        "hits": [
                            {
                                "rank": h["rank"],
                                "id": h["id"],
                                "title": h["title"],
                                "upcoming": h["upcoming"],
                            }
                            for h in hits[:10]
                        ],
                    }
                )
            )
            return
        if args.folder.exists():
            raise FileExistsError(args.folder)
        report = experiment(
            engine,
            edges(args.graph, engine),
            list(map(json.loads, args.queries.read_text().splitlines())),
            audience,
        )
        args.folder.mkdir(mode=0o700)
        with (args.folder / "rankings.jsonl").open("x") as out:
            for example in report.pop("examples"):
                print(json.dumps(example), file=out)
        report["rankings_sha256"] = digest(args.folder / "rankings.jsonl")
        report.update(inputs=inputs, source=DIGEST, queries=digest(args.queries))
        manifest.write_text(json.dumps(report, indent=2))
        print(json.dumps(report))


if __name__ == "__main__":
    main()
