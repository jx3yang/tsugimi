"""Title and free-text anime experiments. The default reranks hybrid's top 100 with Jina and the MLP."""

import argparse
import json
import sqlite3
import sys
from collections import ChainMap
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
from tsugimi.franchise import _name
from tsugimi.intent import parse
from tsugimi.recommend import Ranker
from tsugimi.vectors import load

from . import candidate_pool, discovery, reference_search
from .assets import digest
from .plot_features import CATALOG
from .semantic_heads import jina

DEFAULT = "jina-mlp"
BUNDLE = ROOT / "fusion-jina-v1"


class CheckedAliases:
    """Keep a per-parse mapping from consumed ambiguous aliases to sentinel IDs."""

    def __init__(self, engine):
        self.engine = engine
        self.collisions = {}

    def get(self, alias):
        ids = self.engine.aliases.get(alias)
        if ids and len(ids) > 1 and len({self.engine.family[i] for i in ids}) > 1:
            key = -1 - len(self.collisions)
            self.collisions[key] = alias, ids
            return {key}
        return ids


def checked_parse(engine, query):
    """Only reject collisions actually consumed by the longest-match parser."""
    aliases = CheckedAliases(engine)
    plan = parse(query, aliases)
    for wid in plan.references:
        if wid in aliases.collisions:
            ambiguity(engine, *aliases.collisions[wid])
    return plan


def ambiguity(engine, prefix, matches):
    titles = sorted({engine.works[i]["title"] for i in matches})
    raise ValueError(
        f"Title {prefix!r} is ambiguous. Try a full title such as {', '.join(titles[:5])}"
    )


def resolve_reference(engine, query, *, search=False):
    """Resolve a single missing title without consuming filters or other titles."""
    plan = checked_parse(engine, query)
    if plan.mode != "similar" or plan.references or len(plan.unresolved) != 1:
        return engine, plan
    words = plan.unresolved[0].strip('“”"').split()
    prefixes = []
    for end in range(len(words), 0, -1):
        prefix = " ".join(words[:end])
        if prefix in engine.aliases or not _name(prefix):
            continue
        trial = parse(query, {prefix: {-1}})
        if trial.references == (-1,) and not trial.unresolved:
            prefixes.append(prefix)
    index = (
        reference_search.title_index(engine)
        if isinstance(engine, Ranker)
        else reference_search.TitleIndex(engine.aliases)
    )
    partial = None
    for prefix in prefixes:
        name = _name(prefix)
        matches = index.exact(name)
        if matches:
            return bind(engine, query, prefix, matches)
        if partial is None and (" " in name or len(name) >= 4):
            matches = index.prefix(name)
            if matches:
                partial = (prefix, matches)
    if not partial:
        for prefix in prefixes:
            matches = index.corrections(_name(prefix))
            if matches:
                partial = (prefix, matches)
                break
    if search and prefixes:
        result = reference_search.helper(
            text=prefixes[-1], names=list(map(_name, prefixes)), suggest=partial is None
        )
        if work := result.get("work"):
            local = (
                reference_search.extend(engine, work, result["vector"])
                if work["id"] not in engine.works
                else copy(engine)
            )
            names = set(map(_name, work["aliases"]))
            key = next(p for p in prefixes if _name(p) in names)
            local.aliases = ChainMap({key: {work["id"]}}, engine.aliases)
            return local, checked_parse(local, query)
    if partial:
        return bind(engine, query, *partial)
    if search and prefixes:
        options = reference_search.suggest(engine, prefixes[-1], 3, result)
        raise ValueError(
            f"Unknown title {prefixes[-1]!r}. Spelling matches {options['spelling']}. Plot matches {options['plot']}. Retry with a full title."
        )
    return engine, plan


def bind(engine, query, prefix, matches):
    if len(matches) > 1:
        groups = {engine.family[i] for i in matches}
        anchor = engine.first_tv.get(next(iter(groups))) if len(groups) == 1 else None
        released = matches - engine.upcoming
        if len(groups) == 1 and len(released) == 1:
            anchor = next(iter(released))
        if anchor not in matches:
            ambiguity(engine, prefix, matches)
        matches = {anchor}
    local = copy(engine)
    local.aliases = ChainMap({prefix: matches}, engine.aliases)
    return local, checked_parse(local, query)


def retrieve(engine, query, *, search=False, pool=None):
    original = engine
    engine, plan = resolve_reference(engine, query, search=search)
    if plan.mode == "similar" and (plan.references or len(plan.unresolved) > 1):
        for name in dict.fromkeys(plan.unresolved):
            engine, _ = resolve_reference(engine, f"like {name}", search=search)
        plan = checked_parse(engine, query)
    if plan.mode != "similar" or plan.unresolved or not plan.references:
        raise ValueError(
            f"Expected at least one known title after 'like'. Unresolved: {list(plan.unresolved)}"
        )
    plan = reference_search.exclusions(engine, query, plan)
    seeds = plan.references
    seed = seeds[0]
    for i in seeds:
        if not engine.works[i]["description"].strip():
            raise ValueError(
                f"No synopsis for {engine.works[i]['title']} in this snapshot"
            )
    if len(seeds) > 1:
        best = plan.alternatives
        hits = engine._rank(plan, "anime", 100, query, best_match=best)
    elif plan.excluded_references:
        hits = engine._rank(plan, "anime", 100, query)
    else:
        hits = engine.query(query, "anime", 100)["hits"]
    ids = [h["id"] for h in hits]
    base_size = len(ids)
    if pool:
        ids = candidate_pool.extend(engine, plan, query, ids, pool)
    banned = {engine.family[i] for i in (*seeds, *plan.excluded_references)}
    groups = {engine.family[i] for i in ids}
    if not ids or len(groups) != len(ids) or groups & banned:
        raise ValueError("Empty results or duplicate franchise")
    row = {"seed": seed, "ids": ids, "query": query}
    if pool:
        row["base_size"] = base_size
    if len(seeds) > 1:
        row.update(seeds=seeds, aggregation="max" if best else "mean")
    if extra := {i: engine.works[i] for i in seeds if i not in original.works}:
        row["reference_works"] = extra
    return row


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


def prepare(engine, query, index, pool=None):
    mode = parse(query, engine.aliases).mode
    if mode in {"discover", "search"}:
        if pool:
            raise ValueError("--pool needs one unfiltered title.")
        row = discovery.retrieve(engine, query, -1 - index)
    else:
        # In the recommendation interface a bare catalog title is a seed.
        text = f"anime like {query}" if mode == "lookup" else query
        row = retrieve(engine, text, search=True, pool=pool)
    return {**row, "query": query, "qid": str(index)}


def run(engine, queries, k, compare, *, method=DEFAULT, pool=None):
    rows = [prepare(engine, q, i, pool) for i, q in enumerate(queries)]
    extra = {r["seed"]: r["reference_work"] for r in rows if "reference_work" in r}
    for row in rows:
        extra.update(row.get("reference_works", {}))
    if extra:
        engine = copy(engine)
        engine.works = {**engine.works, **extra}
    batches = [
        [
            {**row, "seed": seed, "qid": f"{row['qid']}-{j}"}
            for j, seed in enumerate(row["seeds"])
        ]
        if "seeds" in row
        else [row]
        for row in rows
    ]
    controls = {}
    if compare and pool:
        for row in rows:
            if row["base_size"] < len(row["ids"]):
                controls[row["qid"]] = {
                    **row,
                    "qid": row["qid"] + "-base",
                    "ids": row["ids"][: row["base_size"]],
                }
    rerank = compare or method == DEFAULT
    if rerank:
        plots = live(
            engine,
            [item for batch in batches for item in batch] + list(controls.values()),
        )
    results = []
    for row, batch in zip(rows, batches, strict=True):
        ids = row["ids"]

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
        }
        if pool:
            entry.update(pool=pool, added=len(ids) - row["base_size"])
        if "seeds" in row:
            names = [engine.works[i]["title"] for i in row["seeds"]]
            entry.update(
                references=names,
                reference=" / ".join(names),
                aggregation=row["aggregation"],
            )
        if "discovery" in row:
            entry["discovery"] = row["discovery"]
        ranked_ids = {}
        if compare or method == "hybrid":
            ranked_ids["hybrid"] = ids[: row.get("base_size", len(ids))][:k]
            if baseline := controls.get(row["qid"]):
                (scores,) = predict(engine, [baseline], plots)
                ranked_ids["jina-mlp-base"] = rank(baseline["ids"], scores)[:k]
        if rerank or method == "tuned":
            if method == "tuned":
                from . import tuned

                logits = tuned.predict(engine, batch)
            else:
                logits = predict(engine, batch, plots)
            reduce = max if row.get("aggregation") == "max" else fmean
            values = [reduce(column) for column in zip(*logits, strict=True)]
            ranked_ids["tuned" if method == "tuned" else DEFAULT] = rank(ids, values)[
                :k
            ]
        entry["ranked_ids"] = ranked_ids
        for name, ordered in ranked_ids.items():
            entry[name] = titles(ordered)
        results.append(entry)
    return results


def main():
    p = argparse.ArgumentParser(prog="scripts/experiment", description=__doc__)
    p.add_argument("queries", nargs="*")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--method",
        choices=(DEFAULT, "hybrid", "tuned"),
        help=f"Rank queries with one method (default {DEFAULT})",
    )
    mode.add_argument(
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
    p.add_argument(
        "--find", help="Suggest references by title spelling and plot similarity"
    )
    p.add_argument(
        "--studio",
        nargs="?",
        type=int,
        const=8765,
        metavar="PORT",
        help="Start the local research UI on 127.0.0.1 (default port 8765)",
    )
    p.add_argument(
        "--pool",
        choices=candidate_pool.OPTIONS,
        help="Experimental Jina-MLP pool for one unfiltered title. Append up to 20 candidates to Hybrid’s 100.",
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.pool and (not args.queries or args.method == "hybrid"):
        p.error("--pool requires a Jina-MLP query or --compare")
    if (
        sum(
            [
                bool(args.queries),
                args.benchmark,
                args.find is not None,
                args.studio is not None,
            ]
        )
        != 1
        or (args.studio is not None and not 1 <= args.studio <= 65535)
        or (
            args.find is not None
            and (args.compare or not 1 <= len(args.find.strip()) <= 500)
        )
        or (not args.queries and (args.method or args.compare))
        or (args.fresh and not args.benchmark)
        or not 1 <= args.k <= 100
    ):
        p.error(
            "Provide quoted queries, --find TEXT --studio [PORT] or --benchmark [--fresh]. Use --k from 1 to 100."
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
                sqlite3.connect(
                    db.resolve().as_uri() + "?mode=ro",
                    uri=True,
                    check_same_thread=args.studio is None,
                )
            ) as con,
        ):
            engine = Ranker(con, method="hybrid", channel=channel)
            if args.studio:
                from .studio import serve

                serve(engine, args.studio)
                return
            if args.find:
                print(
                    json.dumps(
                        reference_search.suggest(engine, args.find, args.k),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            if args.benchmark:
                print(json.dumps(benchmark(engine, args.fresh), indent=2))
                return
            results = run(
                engine,
                args.queries,
                args.k,
                args.compare,
                method=args.method or DEFAULT,
                pool=args.pool,
            )
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return
        for entry in results:
            print(
                f"\n{entry['query']}  ({entry['reference'] or 'discovery · experimental transfer'}, {entry['candidates']} candidates)"
            )
            if args.pool:
                print(f"  Pool: {args.pool} (+{entry['added']} candidates)")
            for name in entry["ranked_ids"]:
                print(f"\n{name}")
                for j, title in enumerate(entry[name], 1):
                    print(f"{j:>3}. {title}")
    except (ValueError, RuntimeError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
