"""Private anime-only development split and scoped binary Hybrid benchmark.

Invalidate prior fitted checkpoints for this split. For new fitting, also exclude
every eval family from training candidate lists, including negative examples.
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from copy import copy
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from evals.retrieval.suggestions import suggestions
from tsugimi.intent import Intent, parse
from tsugimi.research import Settings

from . import cf_graph
from . import supervision as s
from .binary_dev import measure
from .experiment import checked_parse

OUT = s.ROOT / "anime-titles-v1"
SPLITS = {
    "eval": "4aefb5d25d183da45278a89f92c9885c186146a2eb5bc72237fca2fb7cd7f472",
    "train": "a99ca00500445eaa4c28a5758764c2b83287cda56c1d62e431f5fa8a2b757bed",
}
CATEGORIES = frozenset(
    [
        "action",
        "adventure",
        "comedy",
        "drama",
        "fantasy",
        "horror",
        "mystery",
        "romance",
        "sci-fi",
        "slice of life",
        "sports",
        "supernatural",
    ]
)
EXCLUDED = {"promotional", "recap", "commercial", "commercials", "compilation"}


def eligible(work):
    if work["kind"] != "anime" or EXCLUDED.intersection(work["tags"]):
        return False
    if work["format"] == "TV":
        return True
    duration = work["metadata"].get("duration") or {}
    minimum = {"MOVIE": 3600, "ONA": 900}.get(work["format"])
    return (
        minimum is not None
        and duration.get("unit") == "SECONDS"
        and duration.get("value", 0) >= minimum
    )


def audience(count):
    if not count:
        return "missing"
    if count < 100:
        return "low"
    return "mid" if count < 1000 else "high"


def split(rows, size=1000):
    """Allocate proportional quotas by largest remainder before seeing retrieval."""
    strata = defaultdict(list)
    if not 0 < size < len(rows) or len({r["family"] for r in rows}) != len(rows):
        raise ValueError("Insufficient independent families")
    for row in rows:
        strata[row["category"], row["audience"]].append(row)
    quotas = {k: divmod(size * len(v), len(rows)) for k, v in strata.items()}
    extra = set(
        sorted(strata, key=lambda k: (-quotas[k][1], k))[
            : size - sum(q for q, _ in quotas.values())
        ]
    )
    held = set()
    for key, group in strata.items():
        ordered = sorted(
            group, key=lambda r: sha256(f"anime-v1:{r['family']}".encode()).digest()
        )
        held.update(r["family"] for r in ordered[: quotas[key][0] + int(key in extra)])
    result = {"eval": [], "train": []}
    for row in sorted(rows, key=lambda r: r["family"]):
        if row["family"] in row["labels"] or not row["labels"]:
            raise ValueError("Invalid targets")
        name = "eval" if row["family"] in held else "train"
        labels = set(row["labels"])
        if name == "train":
            labels -= held
        if labels:
            result[name].append(dict(row, split=name, labels=sorted(labels)))
    return result


def training_ban(engine, held):
    """One hop in either direction, including every work in each held family."""
    owners = defaultdict(set)
    for i, w in engine.works.items():
        for url in w["metadata"].get("sources", []):
            owners[url].add(engine.family[i])
        if w.get("source_url"):
            owners[w["source_url"]].add(engine.family[i])
    blocked = set(held)
    for i, w in engine.works.items():
        group = engine.family[i]
        for url in w["metadata"].get("relatedAnime", []):
            linked = owners.get(url, set())
            if group in held:
                blocked.update(linked)
            if linked & held:
                blocked.add(group)
    return blocked


def prune(rows, blocked):
    clean = []
    for row in rows:
        labels = set(row["labels"]) - blocked
        if row["family"] not in blocked and labels:
            clean.append(dict(row, labels=sorted(labels)))
    return clean


def prepare(engine):
    full = copy(engine)
    family = engine.family
    reserved = s.reserved(family)
    previous = [row for k in (None, *range(5)) for row in s.load(k)]
    references = {family[r["seed"]] for r in previous}
    context = {family[i] for r in previous for i in r["ids"]}
    edges = suggestions(Path(".cache/recommendations-2025.csv"), engine)
    counts, index = cf_graph.load()
    # Scope candidate eligibility before franchise collapse. Preserve all
    # original feature statistics, aliases, dense vectors and family mappings.
    engine.works = {
        i: w
        for i, w in engine.works.items()
        if family[i] not in reserved and eligible(w)
    }
    candidates = {}
    failures = 0
    for i, w in sorted(engine.works.items()):
        cats = sorted(CATEGORIES.intersection(g.lower() for g in w["genres"]))
        labels = sorted({family[j] for j in edges.get(i, ()) if j in engine.works})
        if not labels or not cats or not w["description"].strip():
            continue
        query = "Anime like " + w["title"]
        if parse(query, engine.aliases) != Intent("similar", (i,)):
            failures += 1
            continue
        group = family[i]
        fans = int(counts[index[i], index[i]]) if i in index else None
        candidates.setdefault(
            group,
            {
                "query": query,
                "seed": i,
                "family": group,
                "labels": labels,
                "categories": cats,
                "format": w["format"],
                "audience": audience(fans),
                "prior_reference": group in references,
                "prior_context": group in context,
            },
        )
    print(
        "scope",
        len(engine.works),
        "unresolved works",
        failures,
        "families",
        len(candidates),
    )
    freq = Counter(c for r in candidates.values() for c in r["categories"])
    for row in candidates.values():
        row["category"] = min(row["categories"], key=freq.__getitem__)
    parts = split(list(candidates.values()))
    blocked = training_ban(full, reserved | {r["family"] for r in parts["eval"]})
    parts["train"] = prune(parts["train"], blocked)
    for name, rows in parts.items():
        ambiguous = 0
        for row in rows:
            try:
                plan = checked_parse(full, row["query"])
            except ValueError as exc:
                if "is ambiguous" not in str(exc):
                    raise
                ambiguous += 1
            else:
                if plan != Intent("similar", (row["seed"],)):
                    raise ValueError("Unexpected reference")
        print(name, "CLI ambiguities", ambiguous)
    if any({r["category"] for r in rows} != CATEGORIES for rows in parts.values()):
        raise ValueError("Incomplete taxonomy")
    original = {
        family[i] for r in s.lines(s.INTENTS / "train.jsonl") for i in r["references"]
    }
    print(
        "legacy intent reference overlap",
        sum(row["family"] in original for row in parts["eval"]),
    )
    return parts, sorted(blocked)


def run(engine, rows):
    for r in rows:
        plan = parse(r["query"], engine.aliases)
        if plan != Intent("similar", (r["seed"],)):
            raise ValueError("Wrong seed")
        ids = [h["id"] for h in engine._rank(plan, "anime", 100, r["query"])]
        if (
            len(ids) != 100
            or len({engine.family[i] for i in [r["seed"], *ids]}) != 101
            or not set(ids) <= engine.works.keys()
        ):
            raise ValueError("Invalid retrieval")
        metrics = measure(ids, set(r["labels"]), engine.family)
        yield dict(r, ids=ids, metrics=metrics)


def save(name, rows):
    path = OUT / f"{name}.jsonl"
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    actual = s.digest(path)
    if name in SPLITS and actual != SPLITS[name]:
        raise ValueError("Unexpected split digest")
    print(name, len(rows), actual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("pilot", "hybrid", "contexts"))
    mode = p.parse_args().step
    for path, h in s.SOURCES.items():
        if s.digest(path) != h:
            raise ValueError(f"Changed source {path}")
    with closing(sqlite3.connect(s.DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = Settings("hybrid").ranker(db, s.DB)
    parts, blocked = prepare(engine)
    ban = OUT / "blocked.json"
    cases = parts["eval"]
    if mode == "pilot":
        OUT.mkdir(mode=0o700)
        ban.write_text(json.dumps(blocked))
        for name, rows in parts.items():
            save(name, rows)
            for key in (
                "category",
                "format",
                "audience",
                "prior_reference",
                "prior_context",
            ):
                print(key, Counter(r[key] for r in rows))
        cases = cases[:5]
    else:
        if json.loads(ban.read_text()) != blocked:
            raise ValueError("Training exclusion drift")
        for name, rows in parts.items():
            path = OUT / f"{name}.jsonl"
            if s.digest(path) != SPLITS[name] or rows != s.lines(path):
                raise ValueError("Split drift")
    if mode == "contexts":
        banned = set(blocked)
        engine.works = {
            i: w for i, w in engine.works.items() if engine.family[i] not in banned
        }
        cases = parts["train"]
    values = list(run(engine, cases))
    if mode == "contexts":
        for row in values:
            if not {row["seed"], *row["ids"]} <= engine.works.keys():
                raise ValueError("Held family in training context")
            row["gains"] = [int(engine.family[i] in row["labels"]) for i in row["ids"]]
            del row["metrics"]
        save(mode, values)
        print("supported lists", sum(any(r["gains"]) for r in values))
        print(
            "with plotted support",
            sum(
                any(
                    g and engine.works[i]["description"].strip()
                    for i, g in zip(r["ids"], r["gains"], strict=True)
                )
                for r in values
            ),
        )
        return
    if mode == "hybrid" and json.loads(json.dumps(values[:5])) != s.lines(
        OUT / "pilot.jsonl"
    ):
        raise ValueError("Pilot drift")
    save(mode, values)
    print(
        "nDCG@10, Recall@10, Recall@100",
        list(map(fmean, zip(*(r["metrics"] for r in values), strict=True))),
    )
    print("misses", sum(r["metrics"][2] == 0 for r in values))


if __name__ == "__main__":
    main()
