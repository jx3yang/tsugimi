"""Compare anonymous CF retrieval and additions to a fixed Hybrid shortlist."""

import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import fmean

from tsugimi.intent import parse
from tsugimi.research import Settings

from .ceiling import metrics, recall
from .colikes import load
from .compare_students import paired
from .expansion import AUDIENCE, CATALOG, VECTORS, replay
from .feedback import edges
from .jina_snapshot import INPUT, ROOT, SOURCE
from .learn import digest
from .ratings_graph import load_graph, walks

CACHE = Path(".cache/ratings")


def direct_scores(degree, common, first, col):
    np = import_module("numpy")
    n = np.where(common >= 10, common, 0)
    cosine = n / np.sqrt(degree.astype(float) * degree[col])
    direct = np.where(n > 0, first, 0)
    return {
        "popularity": degree,
        "common": n,
        "cosine": cosine,
        "shrunk": cosine * n / (n + 50),
        "jaccard": n / (degree[col] + degree - n),
        "walk": direct,
        "penalized": direct / np.sqrt(degree),
    }


def scores(degree, common, first, second, col):
    np = import_module("numpy")
    return {
        **direct_scores(degree, common, first, col),
        "double_matched": np.where(common >= 10, second, 0),
        "double": second,
        "blend": (first + second) / 2,
    }


def shortlist(engine, seed, items, base, *, limit=100):
    seen = {engine.family[seed]}
    excluded = {engine.family[i] for i in base}
    standalone: list[int] = []
    extra: list[int] = []
    for _, i in sorted((-v, i) for i, v in items if v > 0):
        family = engine.family[i]
        if family in seen or engine.works[i]["metadata"].get("status") not in {
            "ONGOING",
            "FINISHED",
        }:
            continue
        seen.add(family)
        if len(standalone) < limit:
            standalone.append(i)
        if family not in excluded and len(extra) < 20:
            extra.append(i)
        if len(standalone) == limit and len(extra) == 20:
            break
    return {"ids": standalone, "extra": extra}


def predict(engine, old, rows, x, ids):
    np = import_module("numpy")
    lookup = {i: j for j, i in enumerate(ids)}
    cols = [lookup[r["seed"]] for r in rows if r["seed"] in lookup]
    if not cols:
        raise ValueError("No evaluation references supported by the graph")
    degree, common, first, second = walks(x, cols)
    supported = {c: j for j, c in enumerate(cols)}
    old_ids = tuple(engine.works)
    predictions = []
    for row in rows:
        seed = row["seed"]
        base = list(replay(engine, row["query"], seed, row["ids"]))
        plan = parse(row["query"], engine.aliases)
        full = [h["id"] for h in engine._rank(plan, "anime", 120, row["query"])]
        if full[:100] != base or len(full) != 120:
            raise ValueError("Unexpected Hybrid control")
        col = lookup.get(seed)
        index = supported[col] if col is not None else 0
        methods = scores(
            degree, common[index], first[index], second[index], cols[index]
        )
        candidates = {}
        for method, values in methods.items():
            if not np.isfinite(values).all():
                raise ValueError("Invalid graph scores")
            candidates[method] = shortlist(
                engine,
                seed,
                zip(ids, values.tolist(), strict=True)
                if col is not None or method == "popularity"
                else [],
                base,
            )
        candidates["cooper"] = shortlist(
            engine, seed, ((i, old.score(seed, i)) for i in old_ids), base
        )
        candidates["hybrid"] = {"ids": base, "extra": full[100:]}
        predictions.append({"seed": seed, "methods": candidates})
    return predictions


def summarize(predictions, truth, family):
    result = {}
    recalls = {}
    for name in predictions[0]["methods"]:
        lists = [r["methods"][name]["ids"] for r in predictions]
        extras = [r["methods"][name]["extra"] for r in predictions]
        standalone = []
        extended = []
        control = []
        for row, ids, extra in zip(predictions, lists, extras, strict=True):
            seed = row["seed"]
            hybrid = row["methods"]["hybrid"]
            base = hybrid["ids"]
            votes = truth[seed]
            for pool in (ids, base + extra):
                if len({family[i] for i in [seed, *pool]}) != len(pool) + 1:
                    raise ValueError("Duplicate or seed family")
            standalone.append(metrics(ids, votes, family))
            extended.append(recall(base + extra, votes, family, (120,))["recall@120"])
            control.append(
                recall(base + hybrid["extra"][: len(extra)], votes, family, (120,))[
                    "recall@120"
                ]
            )
        recalls[name] = [s["recall@100"] for s in standalone]
        result[name] = {
            **{
                m: fmean(s[m] for s in standalone)
                for m in ("ndcg@10", "recall@10", "recall@100")
            },
            "pool_sha256": sha256(json.dumps(lists).encode()).hexdigest(),
            "distinct": len({family[i] for ids in lists for i in ids}),
            "full": sum(len(ids) == 100 for ids in lists),
            "empty": lists.count([]),
            "mean_union_size": 100 + fmean(map(len, extras)),
            "union_recall": fmean(extended),
            "matched_hybrid_recall": fmean(control),
            "union_delta": paired(extended, control),
        }
    for name, values in result.items():
        values["delta_vs_shrunk"] = paired(recalls[name], recalls["shrunk"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().parent != ROOT.resolve():
        parser.error("Choose a new filename inside .tsugimi/")
    db = ROOT / "research.sqlite"
    archive = ROOT / "colikes.npz"
    matrix = ROOT / "vectors.npz"
    for path, expected in (
        (db, CATALOG),
        (matrix, VECTORS),
        (archive, AUDIENCE),
        (INPUT, SOURCE),
    ):
        if digest(path) != expected:
            raise ValueError(f"Unexpected {path.name}")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Settings("hybrid", matrix, Path(".cache/minilm")).ranker(con, db)
        rows = [json.loads(line) for line in INPUT.read_text().splitlines()]
        if len(rows) != 119 or len({engine.family[r["seed"]] for r in rows}) != 119:
            raise ValueError("Invalid evaluation cohort")
        x, ids, stats = load_graph(CACHE, engine)
        print(json.dumps(stats), flush=True)
        predictions = predict(engine, load(archive, db), rows, x, ids)
        with args.output.open("x") as f:
            json.dump(predictions, f, allow_nan=False)
        truth = edges(CACHE / "anime_anime.csv", engine)
        print(json.dumps(summarize(predictions, truth, engine.family), allow_nan=False))


if __name__ == "__main__":
    main()
