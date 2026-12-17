"""Rebuild title proxy labels, family exclusions and all scoped Hybrid lists."""

import csv
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean

from tsugimi.ingest import normalize
from tsugimi.intent import Intent, parse
from tsugimi.research import Settings

ROOT = Path(".tsugimi")
OUT = ROOT / "anime-titles-v1"


def read(path):
    with path.open() as source:
        return list(map(json.loads, source))


def scope(work):
    if work["kind"] != "anime" or set(work["tags"]) & {
        "promotional",
        "recap",
        "commercial",
        "commercials",
        "compilation",
    }:
        return False
    media = work["format"]
    duration = work["metadata"].get("duration") or {}
    seconds = duration.get("value", 0) if duration.get("unit") == "SECONDS" else 0
    return (
        media == "TV"
        or (media == "ONA" and seconds >= 900)
        or (media == "MOVIE" and seconds >= 3600)
    )


def exclusions(works, fam, held):
    owned = set()
    referenced = set()
    links = {}
    for i, w in works.items():
        urls = set(w["metadata"]["sources"]) | {w["source_url"]}
        related = set(w["metadata"].get("relatedAnime", []))
        links[i] = (urls, related)
        if fam[i] in held:
            owned.update(urls)
            referenced.update(related)
    return held | {fam[i] for i, (u, r) in links.items() if u & referenced or r & owned}


def run():
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    path = ROOT / "research.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = Settings("hybrid").ranker(db, path)
    family = engine.family
    reserved = {family[r["seed"]] for r in read(ROOT / "deep-scale-v1/inputs.jsonl")}
    for part in ("validation", "test"):
        reserved.update(
            family[i]
            for r in read(ROOT / f"matched-intents-v1/{part}.jsonl")
            for i in r["references"]
        )
    assert len(reserved) == 1719
    cases = read(OUT / "eval.jsonl")
    train = read(OUT / "train.jsonl")
    held = {r["family"] for r in cases}
    assert len(held) == len(cases) == 1000 and not held & reserved
    blocked = exclusions(engine.works, family, held | reserved)
    assert sorted(blocked) == json.loads((OUT / "blocked.json").read_text())
    assert len({r["family"] for r in train}) == len(train) == 699
    assert len({normalize(r["query"]) for r in cases + train}) == len(cases + train)
    engine.works = {
        i: w for i, w in engine.works.items() if scope(w) and family[i] not in reserved
    }
    mapping = {w["mal_id"]: i for i, w in engine.works.items() if w.get("mal_id")}
    truth: dict[int, set[int]] = defaultdict(set)
    source = Path(".cache/recommendations-2025.csv")
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "771991d60f3c4c72fb097d1da0d1a067c2a9bacc9c113b779d30a52c053357a1"
    )
    with source.open() as rows:
        for pair in csv.DictReader(rows):
            a = mapping.get(int(pair["mal_id"]))
            b = mapping.get(int(pair["recommendation_mal_id"]))
            if a and b and family[a] != family[b]:
                truth[a].add(family[b])
    for part, name, banned in [(cases, "eval", reserved), (train, "train", blocked)]:
        assert len({r["category"] for r in part}) == 12
        for r in part:
            i = r["seed"]
            assert (
                r["split"] == name
                and family[i] == r["family"]
                and family[i] not in banned
            )
            assert r["category"] in {g.lower() for g in engine.works[i]["genres"]}
            assert r["labels"] and sorted(truth[i] - banned) == r["labels"]
            assert parse(r["query"], engine.aliases) == Intent("similar", (i,))
        print(name, len(part), sum(len(r["labels"]) for r in part), flush=True)
    reports = read(OUT / "hybrid.jsonl")
    assert reports[:5] == read(OUT / "pilot.jsonl")
    values = []
    for r, report in zip(cases, reports, strict=True):
        assert r.items() <= report.items()
        hits = engine._rank(Intent("similar", (r["seed"],)), "anime", 100, "")
        assert [h["id"] for h in hits] == report["ids"] and len(hits) == 100
        groups = [family[h["id"]] for h in hits]
        assert len({*groups, r["family"]}) == 101
        ranks = [j for j, g in enumerate(groups, 1) if g in r["labels"]]
        n = len(r["labels"])
        ideal = sum(1 / math.log2(j + 1) for j in range(1, min(n, 10) + 1))
        observed = sum(1 / math.log2(j + 1) for j in ranks if j <= 10)
        metrics = [observed / ideal, sum(j <= 10 for j in ranks) / n, len(ranks) / n]
        assert report["metrics"] == metrics
        values.append(metrics)
    print(
        "means",
        [fmean(c) for c in zip(*values, strict=True)],
        "misses",
        sum(m[2] == 0 for m in values),
    )
    engine.works = {i: w for i, w in engine.works.items() if family[i] not in blocked}
    supported = plotted = positives = 0
    for r, context in zip(train, read(OUT / "contexts.jsonl"), strict=True):
        assert r.items() <= context.items()
        seed = r["seed"]
        ids = context["ids"]
        hits = engine._rank(Intent("similar", (seed,)), "anime", 100, "")
        assert ids == [h["id"] for h in hits] and len(ids) == 100
        context_groups = {family[i] for i in [seed, *ids]}
        assert len(context_groups) == 101 and context_groups.isdisjoint(blocked)
        relevant = [i for i in ids if family[i] in truth[seed]]
        assert context["gains"] == [int(i in relevant) for i in ids]
        positives += len(relevant)
        supported += bool(relevant)
        plotted += any(engine.works[i]["description"].strip() for i in relevant)
    print("positive slots", positives, "supported", supported, "plotted", plotted)


if __name__ == "__main__":
    run()
