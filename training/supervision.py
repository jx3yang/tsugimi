"""Rebuild private Hybrid pools after removing reserved families from attention."""

import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from evals.retrieval.feedback import DIGEST, edges
from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines
from tsugimi.intent import Intent
from tsugimi.research import Settings

from .assets import digest
from .plot_features import CATALOG, TRAIN

OUT = ROOT / "supervision-v1"
INTENTS = ROOT / "matched-intents-v1"
DB = ROOT / "research.sqlite"
SOURCES = {
    DB: CATALOG,
    INPUT: SOURCE,
    INTENTS / "train.jsonl": TRAIN,
    INTENTS
    / "validation.jsonl": "38362da307743f3880da68b6b9ad176a6cd54e07257245f41ea2ff4d66a057fd",
    INTENTS
    / "test.jsonl": "48c9b94f0255fdf6a9d2eeb0039578f3fb6e5cbdd7c282dac00a5a6b21110615",
    ROOT
    / "vectors.npz": "48169c8b0273e03ee2f030c61a9cbb72971c330dec04708247dcf0bfb503db1a",
    Path(".cache/ratings/anime_anime.csv"): DIGEST,
}
SNAPSHOT = {str(path): value for path, value in SOURCES.items()}

EXPECTED = {
    "train.jsonl": "0f30de8ab049ee46d67ce88280f0b0239c14386c02358fa7e6e4c691220ef173",
    "fit-0.jsonl": "6ece88a4d7d680ec5c9ca2a5f0640c73152f47a9bdda05d67a016e20482f7a7b",
    "fit-1.jsonl": "51e9d905729befd75bea3f88ac28709a1bb1413740c6c1418830dc06d3149287",
    "fit-2.jsonl": "4e4f99f11325259dc6ed4d40f864dfc4ac3fd5bbef3ad082555f57c443f48f43",
    "fit-3.jsonl": "8f8c2dbe0f298b34a9994718247e21356c606d5bd13daa155f37eb7baf8f36a9",
    "fit-4.jsonl": "822801889c141035c130b7e9405f33f42e4949482b4105099e64f5b83495a8f8",
}


def fold_of(family_id):
    return int(sha256(f"42:{family_id}".encode()).hexdigest(), 16) % 5


def reserved(family):
    refs = {r["seed"] for r in lines(INPUT)}
    for split in ("validation", "test"):
        for row in lines(INTENTS / f"{split}.jsonl"):
            if row["split"] != split:
                raise ValueError("Unexpected split")
            refs.update(row["references"])
    return {family[i] for i in refs}


def supported(family, counts, banned):
    result = {}
    for i, n in counts.items():
        group = family[i]
        if n >= 3 and group not in banned:
            result[group] = max(result.get(group, 0), math.log2(1 + n))
    return result


def build(engine, rows, votes, banned):
    family = engine.family
    blocked = tuple(sorted(banned))
    counts = Counter()
    result = []
    for r in rows:
        seed = r["seed"]
        if family[seed] in banned:
            raise ValueError("Reserved seed")
        if not engine.works[seed]["description"].strip():
            counts["missing_query"] += 1
            continue
        labels = supported(family, votes.get(seed, {}), banned)
        if not labels:
            counts["no_eligible_edge"] += 1
            continue
        plan = Intent("similar", (seed,), excluded_references=blocked)
        ids = [h["id"] for h in engine._rank(plan, "anime", 100, "")]
        groups = {family[i] for i in [seed, *ids]}
        if len(groups) != len(ids) + 1 or groups & banned:
            raise ValueError("Family collision")
        if len(ids) != 100:
            counts["underfilled"] += 1
            continue
        gains = [labels.get(family[i], 0.0) for i in ids]
        if not any(gains):
            counts["no_pool_hit"] += 1
            continue
        if not any(
            g and engine.works[i]["description"].strip()
            for g, i in zip(gains, ids, strict=True)
        ):
            counts["missing_support"] += 1
            continue
        result.append(
            {
                "qid": r["qid"],
                "seed": seed,
                "ids": ids,
                "gains": gains,
                "fold": fold_of(family[seed]),
            }
        )
        counts["kept"] += 1
    return result, dict(counts)


def filename(fold):
    if fold is None:
        return "train.jsonl"
    if type(fold) is not int or fold not in range(5):
        raise ValueError("Invalid fold")
    return f"fit-{fold}.jsonl"


def load(fold=None):
    name = filename(fold)
    meta = json.loads((OUT / "report.json").read_text())
    if (
        meta["sources"] != SNAPSHOT
        or meta["files"][name]["sha256"] != EXPECTED[name]
        or digest(OUT / name) != EXPECTED[name]
    ):
        raise ValueError("Unexpected supervision manifest")
    return lines(OUT / name)


def save(rows, counts, report, fold=None):
    name = filename(fold)
    with (OUT / name).open("x") as output:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=output)
    stats = {
        "counts": counts,
        "positive_slots": sum(g > 0 for r in rows for g in r["gains"]),
        "sha256": digest(OUT / name),
    }
    if stats["sha256"] != EXPECTED[name]:
        raise ValueError("Generated rows differ from the audited snapshot")
    report["files"][name] = stats
    temp = OUT / "report.tmp"
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(OUT / "report.json")
    print(name, stats, flush=True)


def main():
    for path, expected in SOURCES.items():
        if digest(path) != expected:
            raise ValueError(f"Unexpected {path}")
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = Settings("hybrid").ranker(db, DB)
    family = engine.family
    blocked = reserved(family)
    intents = lines(INTENTS / "train.jsonl")
    rows = [
        {"qid": r["qid"], "seed": r["references"][0]}
        for r in intents
        if r["category"] == "single"
    ]
    if (
        len(rows) != 6400
        or len({family[r["seed"]] for r in rows}) != 6400
        or not all(family[i] == i for i in blocked)
    ):
        raise ValueError("Unexpected family partition")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    OUT.mkdir(mode=0o700, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    report = {"sources": SNAPSHOT, "reserved_families": len(blocked), "files": {}}
    print(len(blocked), "reserved families", flush=True)
    base, counts = build(engine, rows, votes, blocked)
    save(base, counts, report)
    for k in range(5):
        held = {family[r["seed"]] for r in base if r["fold"] == k}
        fit, counts = build(
            engine, [r for r in base if r["fold"] != k], votes, blocked | held
        )
        save(fit, counts, report, k)


if __name__ == "__main__":
    main()
