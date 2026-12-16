"""Single-reference anime experiments. The default reranks hybrid's top 100 with Jina and the MLP."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing, redirect_stdout
from copy import copy
from pathlib import Path
from statistics import fmean

from evals.retrieval.ceiling import metrics
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines, read
from tsugimi.channels import SemanticChannel
from tsugimi.intent import parse
from tsugimi.recommend import Ranker
from tsugimi.vectors import load

from .assets import digest
from .plot_features import CATALOG
from .semantic_heads import jina

DEFAULT = "jina-mlp"
BUNDLE = ROOT / "fusion-jina-v1"


def resolve_reference(engine, query):
    """Retry a single missing title as a whole-word prefix within one franchise."""
    plan = parse(query, engine.aliases)
    if plan.mode != "similar" or plan.references or len(plan.unresolved) != 1:
        return engine, plan
    words = plan.unresolved[0].strip('“”"').split()
    if len(words) < 2:
        return engine, plan
    # Only the original parser may consume a suffix as a filter. Never drop text.
    start = " ".join(words[:2]) + " "
    keys = [a for a in engine.aliases if a.startswith(start)]
    for end in range(len(words), 1, -1):
        prefix = " ".join(words[:end])
        matches = {
            i for a in keys if a.startswith(prefix + " ") for i in engine.aliases[a]
        }
        if not matches or prefix in engine.aliases:
            continue
        local = copy(engine)
        local.aliases = {**engine.aliases, prefix: matches}
        retry = parse(query, local.aliases)
        if retry.unresolved or len(retry.references) != 1:
            continue
        if len(matches) == 1:
            return local, retry
        families = {engine.family[i] for i in matches}
        if len(families) == 1:
            anchor = engine.first_tv.get(next(iter(families)))
            if anchor in matches:
                local.aliases[prefix] = {anchor}
                return local, parse(query, local.aliases)
        titles = sorted({engine.works[i]["title"] for i in matches})
        raise ValueError(
            f"Title {prefix!r} is ambiguous. Try a full title such as {', '.join(titles[:5])}"
        )
    return engine, plan


def retrieve(engine, query):
    engine, plan = resolve_reference(engine, query)
    if plan.mode != "similar" or plan.unresolved or len(plan.references) != 1:
        raise ValueError(
            f"Expected one known title in 'anime like TITLE'. Unresolved: {list(plan.unresolved)}"
        )
    seed = plan.references[0]
    if not engine.works[seed]["description"].strip():
        raise ValueError("The reference has no synopsis in this snapshot")
    result = engine.query(query, "anime", 100)
    ids = [h["id"] for h in result["hits"]]
    if not ids or len({engine.family[i] for i in [seed, *ids]}) != len(ids) + 1:
        raise ValueError("Empty results or duplicate franchise")
    return {"seed": seed, "ids": ids, "query": query}


def predict(engine, rows, plots):
    import torch

    from .fusion import FEATURES, SEEDS, features, model_for

    if read(BUNDLE / "report.json")["semantic_model"] != "jina35":
        raise ValueError("Expected Jina-trained fusion weights")
    raw = torch.tensor(
        [features(engine, row, plots[row["qid"]]) for row in rows], dtype=torch.float64
    )
    outputs = []
    for seed in SEEDS:
        bundle = torch.load(
            BUNDLE / f"mlp_plot-{seed}.pt", map_location="cpu", weights_only=True
        )
        if tuple(bundle["features"]) != FEATURES or not (bundle["sd"] > 0).all():
            raise ValueError("Incompatible fusion checkpoint")
        model = model_for(len(FEATURES), "mlp")
        model.load_state_dict(bundle["state"])
        x = raw.clone()
        x[:, :, 3].masked_fill_(x[:, :, 4].bool(), bundle["plot_mean"])
        outputs.append(
            model.eval()(((x - bundle["mu"]) / bundle["sd"]).float()).squeeze(-1)
        )
    values = torch.stack(outputs).mean(0)
    if not values.isfinite().all():
        raise ValueError("Invalid MLP predictions")
    return values.tolist()


def live(engine, rows):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Jina needs local CUDA access. Use --benchmark for cached replay."
        )
    prompts = []
    for r in rows:
        q, *items = [
            engine.works[i]["description"].strip() for i in [r["seed"], *r["ids"]]
        ]
        prompts.append((r["qid"], q, items))
    with redirect_stdout(sys.stderr):
        scores = jina(prompts)["scores"]
    for key, _, items in prompts:
        scores[key] = [
            v if text else None for v, text in zip(scores[key], items, strict=True)
        ]
    return scores


def benchmark(engine, fresh):
    import torch

    if digest(INPUT) != SOURCE:
        raise ValueError("Changed benchmark fixture")
    rows = lines(INPUT)
    for r in rows:
        if retrieve(engine, r["query"]) != {k: r[k] for k in ("query", "seed", "ids")}:
            raise ValueError(f"Hybrid changed on {r['qid']}")
    cache = ROOT / "jina-plot-v1.json"
    report = read(BUNDLE / "report.json")
    if not fresh and digest(cache) != report["features"]:
        raise ValueError("Wrong Jina release")
    plots = live(engine, rows) if fresh else read(cache)["scores"]
    values = predict(engine, rows, plots)
    reference = read(BUNDLE / "scores.json")
    if reference["qids"] != [r["qid"] for r in rows]:
        raise ValueError("Misaligned predictions")
    torch.testing.assert_close(
        torch.tensor(values),
        torch.tensor(reference["scores"]["mlp_plot"]),
        atol=1e-5,
        rtol=1e-5,
    )
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    methods = {"hybrid": [], DEFAULT: []}
    for r, scores in zip(rows, values, strict=True):
        for name, ids in (("hybrid", r["ids"]), (DEFAULT, rank(r["ids"], scores))):
            methods[name].append(metrics(ids, votes[r["seed"]], engine.family))
    fields = ("ndcg@10", "recall@10", "recall@5", "recall@20", "recall@100")
    result = {
        "queries": len(rows),
        "candidates": 100,
        "jina": "live" if fresh else "cached",
    }
    for name, data in methods.items():
        result[name] = {field: fmean(r[field] for r in data) for field in fields}
    result["delta"] = {
        k: paired([r[k] for r in methods[DEFAULT]], [r[k] for r in methods["hybrid"]])
        for k in fields[:2]
    }
    return result


def run(engine, queries, k, compare):
    rows = [{**retrieve(engine, q), "qid": str(i)} for i, q in enumerate(queries)]
    plots = live(engine, rows)
    results = []
    for row in rows:
        values = predict(engine, [row], plots)[0]
        ids = row["ids"]
        order = rank(ids, values)

        def titles(items):
            return [
                engine.works[i]["title"]
                + (" [upcoming]" if i in engine.upcoming else "")
                for i in items[:k]
            ]

        entry = {
            "query": row["query"],
            "reference": engine.works[row["seed"]]["title"],
            "candidates": len(ids),
            DEFAULT: titles(order),
        }
        if compare:
            entry["hybrid"] = titles(ids)
        results.append(entry)
    return results


def main():
    p = argparse.ArgumentParser(prog="scripts/experiment", description=__doc__)
    p.add_argument("queries", nargs="*")
    p.add_argument(
        "--compare",
        action="store_true",
        help="Print original hybrid alongside the experimental default",
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Replay all 119 development lists with paired intervals",
    )
    p.add_argument(
        "--fresh", action="store_true", help="Recompute Jina on GPU during benchmark"
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if (
        bool(args.queries) == args.benchmark
        or (args.fresh and not args.benchmark)
        or not 1 <= args.k <= 100
    ):
        p.error(
            "Provide quoted queries or --benchmark [--fresh]. Use --k from 1 to 100."
        )
    import torch

    torch.set_num_threads(2)
    db = ROOT / "research.sqlite"
    try:
        if digest(db) != CATALOG:
            raise ValueError("Expected the pinned research catalog")
        ids, matrix = load(ROOT / "vectors.npz", db)
        # Single-reference retrieval uses only the precomputed reference vector.
        channel = SemanticChannel(ids, matrix, None, {})
        with (
            torch.inference_mode(),
            closing(
                sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
            ) as con,
        ):
            engine = Ranker(con, method="hybrid", channel=channel)
            if args.benchmark:
                print(json.dumps(benchmark(engine, args.fresh), indent=2))
                return
            results = run(engine, args.queries, args.k, args.compare)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return
        for entry in results:
            print(
                f"\n{entry['query']}  ({entry['reference']}, {entry['candidates']} candidates)"
            )
            for name in ("hybrid", DEFAULT) if args.compare else (DEFAULT,):
                print(f"\n{name}")
                for j, title in enumerate(entry[name], 1):
                    print(f"{j:>3}. {title}")
    except (ValueError, RuntimeError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
