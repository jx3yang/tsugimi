"""One predeclared expansion rule on the 119 development retrieval lists."""

import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from tsugimi.intent import Intent, parse
from tsugimi.recommend import Ranker
from tsugimi.research import Settings

from .ceiling import metrics
from .colikes import CoLikes, load
from .compare_students import paired
from .feedback import edges
from .jina_snapshot import SOURCE
from .learn import digest

CATALOG = "55b126ce7812c72c880e3e0b82ae4c4884c988ddf44774f0e6f4282a44398d9c"
AUDIENCE = "53e9cb7764a3d7c093c670cdc46f9b7d1d219b3ea054a9c9b728f73b2cc88632"
VECTORS = "48169c8b0273e03ee2f030c61a9cbb72971c330dec04708247dcf0bfb503db1a"


def replay(
    engine: Ranker, text: str, seed: int, expected: list[int]
) -> tuple[int, ...]:
    result = engine.query(text, "anime", 100)
    ids = [hit["id"] for hit in result["hits"]]
    if (
        result["strategy"] != "similar"
        or result["references"] != [seed]
        or result["unresolved"]
        or result["include"]
        or result["exclude"]
        or ids != expected
        or len(ids) != 100
        or len({engine.family[i] for i in [seed, *ids]}) != 101
    ):
        raise ValueError(
            "Expected unchanged hybrid retrieval on one unfiltered reference"
        )
    return tuple(ids)


def expand(
    engine: Ranker, audience: CoLikes, seed: int, ids: tuple[int, ...]
) -> tuple[int, ...]:
    seen = {engine.family[i] for i in (seed, *ids)}
    neighbors = sorted(
        (-value, i)
        for i, w in engine.works.items()
        if w["kind"] == "anime"
        and w["metadata"].get("status") in {"ONGOING", "FINISHED"}
        and engine.family[i] not in seen
        and (value := audience.score(seed, i)) > 0
    )
    extra = []
    for _, i in neighbors:
        group = engine.family[i]
        if group not in seen:
            seen.add(group)
            extra.append(i)
            if len(extra) == 20:
                break
    return (*ids[: 100 - len(extra)], *extra)


def freeze(engine: Ranker, audience: CoLikes, source: Path):
    pools = []
    for line in source.read_text().splitlines():
        item = json.loads(line)
        seed = item["seed"]
        if parse(item["query"], engine.aliases) != Intent("similar", (seed,)):
            raise ValueError("Filtered or ambiguous dev request")
        ids = replay(engine, item["query"], seed, item["ids"])
        new = expand(engine, audience, seed, ids)
        if (
            new[:80] != ids[:80]
            or len(new) != 100
            or len({engine.family[i] for i in (seed, *new)}) != 101
        ):
            raise ValueError("Broken expansion invariant")
        pools.append((seed, ids, new))
    if len(pools) != 119 or len({engine.family[s] for s, _, _ in pools}) != 119:
        raise ValueError("Expected 119 distinct development seed families")
    return tuple(pools)


def evaluate(pools, votes, family):
    counts = [len(set(new) - set(ids)) for _, ids, new in pools]
    data = {}
    for method, index in (("hybrid", 1), ("expanded", 2)):
        data[method] = [metrics(row[index], votes[row[0]], family) for row in pools]
    scores = {}
    for key in ("recall@100", "recall@10", "ndcg@10"):
        before = [r[key] for r in data["hybrid"]]
        after = [r[key] for r in data["expanded"]]
        if key != "recall@100" and before != after:
            raise ValueError("Changed top-ten metric")
        scores[key] = {
            "hybrid": fmean(before),
            "expanded": fmean(after),
            "delta": paired(after, before),
        }
    return {
        "queries": len(pools),
        "changed_queries": sum(n > 0 for n in counts),
        "full_budget_queries": counts.count(20),
        "new_slots": sum(counts),
        "pool_sha256": sha256(json.dumps(pools).encode()).hexdigest(),
        "metrics": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".tsugimi"))
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    db = args.root / "research.sqlite"
    source = args.root / "deep-scale-v1/inputs.jsonl"
    cache = args.root / "colikes.npz"
    vectors = args.root / "vectors.npz"
    for path, expected in [
        (db, CATALOG),
        (source, SOURCE),
        (cache, AUDIENCE),
        (vectors, VECTORS),
    ]:
        if digest(path) != expected:
            raise ValueError(f"Unrecognized input {path.name}")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        engine = Settings("hybrid", vectors, args.cache / "minilm").ranker(conn, db)
        pools = freeze(engine, load(cache, db), source)
        votes = edges(args.cache / "ratings/anime_anime.csv", engine)
        report = evaluate(pools, votes, engine.family)
        report["coverage"] = {}
        for name, index in (("hybrid", 1), ("expanded", 2)):
            slots = [i for row in pools for i in row[index]]
            report["coverage"][name] = {
                "distinct_families": len({engine.family[i] for i in slots}),
                "upcoming_slots": sum(i in engine.upcoming for i in slots),
                "missing_synopses": sum(
                    not engine.works[i]["description"].strip() for i in slots
                ),
            }
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
