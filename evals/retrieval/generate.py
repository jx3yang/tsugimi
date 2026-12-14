"""Build a local, unlabeled synthetic query suite from a research catalog."""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from tsugimi.ingest import normalize

TAGS = (
    "sports",
    "mystery",
    "slice of life",
    "sci-fi",
    "supernatural",
    "school",
    "adventure",
    "drama",
    "action",
    "comedy",
    "romance",
    "fantasy",
    "shounen",
    "horror",
    "mecha",
    "psychological",
    "historical",
    "music",
    "magic",
    "isekai",
    "military",
    "seinen",
    "shoujo",
    "suspense",
    "thriller",
)
SIMILAR = (
    "anime like {}",
    "anime similar to {}",
    "i want some animes like {}",
    "recommend anime like {}",
    "what should I watch if I like {}?",
    "shows like {}",
    "something similar to {}",
    "more anime like {}",
)


def _catalog(database: Path):
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        works = [
            json.loads(row)
            for (row,) in db.execute("SELECT body FROM works ORDER BY id")
        ]
    claims = Counter(a for work in works for a in set(work["aliases"]))
    names: dict[int, str] = {}
    tags: dict[str, set[int]] = {tag: set() for tag in TAGS}
    roots: dict[int, set[str]] = {}
    for work in works:
        if work["kind"] != "anime":
            continue
        wid = work["id"]
        for tag in {normalize(x) for x in work["tags"] + work["genres"]} & tags.keys():
            tags[tag].add(wid)
        if (
            work.get("format") not in {"TV", "MOVIE", "ONA"}
            or len(work["description"]) < 60
        ):
            continue
        aliases = work["aliases"]
        choices = [
            name
            for name in (work["title"], *aliases)
            if claims[normalize(name)] == 1
            and len(name) <= 60
            and re.search("[a-zA-Z]{3}", name)
            and name.isascii()
            and name.isprintable()
        ]
        if choices:
            names[wid] = choices[0]
            roots[wid] = {" ".join(re.findall(r"\w+", name)[:2]) for name in aliases}
            roots[wid].discard("")
        if wid == 32996 and "attack on titan" in aliases:
            names[wid] = "attack on titan"
            roots[wid] = {"attack on", "shingeki no"}
    return names, roots, tags


def _requests(database: Path, count: int, seed: int):
    rng = Random(seed)
    names, roots, tags = _catalog(database)
    unit = count // 40
    if len(names) < 16 * unit:
        raise ValueError("Insufficient unique reference titles")
    ids = list(names)
    rng.shuffle(ids)
    if 32996 in ids and names[32996] == "attack on titan":
        ids.remove(32996)
        ids.insert(0, 32996)
    for wid in ids[10 * unit : 16 * unit]:
        yield names[wid], "lookup", [wid], [], []
    for i, wid in enumerate(ids[: 10 * unit]):
        template = SIMILAR[2] if i == 0 else rng.choice(SIMILAR)
        yield template.format(names[wid]), "similar", [wid], [], []

    groups = [sorted(group & names.keys()) for group in tags.values()]
    groups = [g for g in groups if len(g) >= 3]
    seen: set[tuple[int, ...]] = set()
    for n, target in ((2, 6 * unit), (3, 4 * unit)):
        remaining = target
        for _ in range(target * 30):
            if not groups:
                break
            refs = rng.sample(rng.choice(groups), n)
            identity = tuple(sorted(refs))
            if identity in seen or any(
                roots[x] & roots[y] for x, y in combinations(refs, 2)
            ):
                continue
            seen.add(identity)
            phrase = ", ".join(names[x] for x in refs[:-1]) + " and " + names[refs[-1]]
            yield rng.choice(SIMILAR).format(phrase), "similar", refs, [], []
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError("Insufficient distinct reference combinations")

    spelling = {"shounen": "shonen", "shoujo": "shojo"}
    pairs = []
    triples = []
    exclusions = []
    for a, b in combinations(sorted(TAGS), 2):
        common = tags[a] & tags[b]
        if len(common) < 10:
            continue
        pairs.append((a, b))
        for c in TAGS:
            overlap = len(common & tags[c])
            if 0 < overlap <= len(common) - 10:
                exclusions.append((a, b, c))
            if c > b > a and overlap >= 10:
                triples.append((a, b, c))
    # Sample each constraint combination once.
    positive = pairs + triples
    if len(positive) < 7 * unit or len(exclusions) < 7 * unit:
        raise ValueError("Insufficient distinct tag combinations")
    rng.shuffle(positive)
    if ("adventure", "shounen") in positive:
        positive.remove(("adventure", "shounen"))
        positive.insert(0, ("shounen", "adventure"))
    for i, combo in enumerate(positive[: 7 * unit]):
        words = [spelling.get(t, t) for t in combo]
        if i == 0:
            query = "anime that is " + ", ".join(words)
        else:
            phrase = ", ".join(words[:-1]) + " and " + words[-1]
            query = rng.choice(
                ("{} anime", "anime with {}", "recommend {} anime", "anime that is {}")
            ).format(phrase)
        yield query, "discover", [], list(combo), []
    for x, y, z in rng.sample(exclusions, 7 * unit):
        a, b, c = (spelling.get(t, t) for t in (x, y, z))
        query = rng.choice(
            (f"anime with {a} and {b} but no {c}", f"{a} and {b} anime without {c}")
        )
        yield query, "discover", [], [x, y], [z]


def generate(
    database: Path, output: Path, *, count: int = 10000, seed: int = 42
) -> None:
    if count <= 0 or count % 40:
        raise ValueError("Count must be a positive multiple of 40")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=output.parent) as f:
        for query, task, refs, include, exclude in _requests(database, count, seed):
            key = normalize(query)
            if key in seen:
                raise ValueError("Duplicate normalized query")
            seen.add(key)
            row = {
                "qid": "syn-" + sha256(key.encode()).hexdigest()[:24],
                "query": query,
                "task": task,
                "kind": "anime",
                "split": "smoke",
                "references": refs,
                "include": include,
                "exclude": exclude,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.link(f.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.database, args.output, count=args.count, seed=args.seed)
    for path in (args.database, args.output):
        with path.open("rb") as f:
            print(file_digest(f, "sha256").hexdigest(), path)
