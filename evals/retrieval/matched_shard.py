"""Export a contiguous training slice from verified hybrid pools.

Offsets count queries in train.jsonl order. Each query contributes four
consecutive lines in each private view. Only views go to independent judges.
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.ingest import normalize
from tsugimi.intent import canonical as term
from tsugimi.minilm import REVISION
from tsugimi.recommend import Ranker

from .learn import digest
from .matched import TIER, canonical, render, sources
from .matched_cards import card
from .matched_pilot import PROTOCOL, dump, quartets

SELECTOR = "hybrid-no-synopsis-v2"
_POOL_CODE = Path(__file__).with_name("matched_pool.py")


def _aligned(engine, cases, train, pools):
    blocked = {engine.family[c["seed"]] for c in cases}
    seen = {c["qid"] for c in cases}
    texts = {normalize(c["query"]) for c in cases}
    for request, result in zip(train, pools, strict=True):
        row = json.loads(request)
        pool = json.loads(result)
        qid = row["qid"]
        ids = pool["ids"]
        refs = row["references"]
        text = normalize(row["query"])
        if (
            row["split"] != "train"
            or not isinstance(qid, str)
            or not qid
            or qid in seen
            or not text
            or text in texts
            or pool["qid"] != qid
            or set(pool) != {"qid", "ids"}
        ):
            raise ValueError("Unmatched, duplicate or non-training query")
        seen.add(qid)
        texts.add(text)
        if (
            not isinstance(ids, list)
            or len(ids) != 100
            or not isinstance(refs, list)
            or len(refs)
            != {
                "single": 1,
                "multiple": 2,
                "genre": 0,
                "thematic": 0,
                "constraints": 0,
            }.get(row["category"])
            or any(
                type(i) is not int
                or i not in engine.family
                or engine.works[i]["kind"] != "anime"
                for i in [*refs, *ids]
            )
            or any(engine.family[i] in blocked for i in refs)
            or len({engine.family[i] for i in [*refs, *ids]}) != 100 + len(refs)
        ):
            raise ValueError("Invalid pool or reference family leakage")
        yield row, ids


def eligibility(engine, row, ids):
    if row["references"]:
        return "rank"
    included = set(map(term, row["include"]))
    excluded = set(map(term, row["exclude"]))
    if not included or any(excluded & engine.features[i] for i in ids):
        raise ValueError("Missing criteria or excluded term in candidate pool")
    if any(included <= engine.features[i] for i in ids):
        return "rank"
    if any(
        included <= features and not excluded & features
        for features in engine.features.values()
    ):
        return "retrieval_miss"
    return "no_catalog_match"


def sampled(engine, row, ids):
    """Preserve bands and all rotations. Guarantee at least one exact facet match."""
    orders = list(quartets(row["qid"]))
    if row["references"]:
        return orders
    included = set(map(term, row["include"]))
    exact = [i for i, w in enumerate(ids) if included <= engine.features[w]]
    if not exact:
        raise ValueError("No exact matches")
    if any(p in exact for a, _, _ in orders for p in a):
        return orders
    target = exact[0]

    def band(p):
        return sum(p >= cut for cut in (10, 30, 60))

    old = next(i for i in orders[0][0] if band(i) == band(target))
    orders[0] = tuple([target if p == old else p for p in view] for view in orders[0])
    return orders


def build(root, data, pools, out, offset, count):
    if type(offset) is not int or type(count) is not int or offset < 0 or count < 1:
        raise ValueError("Invalid query slice")
    if out.exists():
        raise FileExistsError(out)
    checks, cases, _ = sources(root)
    train = data / "train.jsonl"
    path = pools / "pools.jsonl"
    report = json.loads((data / "report.json").read_text())
    manifest = pools / "manifest.json"
    meta = json.loads(manifest.read_text())
    if (
        meta["catalog"] != checks["catalog"]
        or report["catalog"] != checks["catalog"]
        or report["private.jsonl"] != checks["private.jsonl"]
        or meta["train"] != digest(train)
        or meta["train"] != report["train.jsonl"]
        or meta["pools"] != digest(path)
        or meta["encoder"] != REVISION
        or meta["code"] != digest(_POOL_CODE)
        or meta["categories"] != report["actual"]["train"]
    ):
        raise ValueError("Stale train or pool snapshot")
    db = root / "research.sqlite"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        engine = Ranker(con)
    families = defaultdict(list)
    for i, w in engine.works.items():
        families[engine.family[i]].append(w["title"])

    @cache
    def lookup(i):
        return card(
            {**engine.works[i], "observed_at": "2026-12-14"}, families[engine.family[i]]
        )

    selected = {}
    categories: Counter[str] = Counter()
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        with train.open() as rows, path.open() as results, ExitStack() as stack:
            files = {
                v: stack.enter_context((folder / f"{v}.jsonl").open("x")) for v in "abc"
            }
            for n, (row, ids) in enumerate(_aligned(engine, cases, rows, results)):
                categories[row["category"]] += 1
                if not offset <= n < offset + count:
                    continue
                status = eligibility(engine, row, ids)
                if status != "rank":
                    raise ValueError(
                        f"Offset {n} is ineligible for ranking supervision ({status})"
                    )
                qid = row["qid"]
                selected[qid] = ids
                refs = [lookup(i) for i in row["references"]]
                for orders in sampled(engine, row, ids):
                    if len({canonical(lookup(ids[i])) for i in orders[0]}) != 4:
                        raise ValueError("Indistinguishable candidates")
                    for f, order in zip(files.values(), orders, strict=True):
                        f.write(
                            render(row["query"], refs, [lookup(ids[i]) for i in order])
                            + "\n"
                        )
        if len(selected) != count or dict(categories) != meta["categories"]:
            raise ValueError("Incomplete train release or slice")
        result = {
            "tier": TIER,
            "split": "train",
            "selector": SELECTOR,
            "protocol": PROTOCOL,
            "offset": offset,
            "count": count,
            "queries": selected,
            "catalog": checks["catalog"],
            "train": meta["train"],
            "pools": meta["pools"],
            "pool_manifest": digest(manifest),
            "views": {v: digest(folder / f"{v}.jsonl") for v in files},
        }
        dump(folder / "manifest.json", result)
        folder.rename(out)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "pools", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, required=True)
    args = p.parse_args()
    build(Path(".tsugimi"), args.data, args.pools, args.out, args.offset, args.count)
    print(digest(args.out / "manifest.json"))
