"""Offline intent dispatch experiment. Never pass expected labels to the router."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from tsugimi.ingest import normalize
from tsugimi.intent import parse
from tsugimi.recommend import Ranker

PILOT = Path(__file__).with_name("anime-discovery.jsonl")


def route(
    query: str, aliases: dict[str, set[int]], family: dict[int, int], *, recover: bool
) -> tuple[str, frozenset[int]]:
    """Return expert and resolved franchises. Abstain on uncertainty."""
    plan = parse(query, aliases)
    groups = {family[i] for i in plan.references}
    if recover:
        # Detect aspect requests missed by the parser. Only accept complete
        # multi-word names with a cue and a boundary. Never split alias interiors.
        words = normalize(query).split()
        start = 0
        for i, cue in enumerate(words):
            if i < start or cue not in {"in", "of", "like", "from"}:
                continue
            for end in range(len(words), i + 2, -1):
                if end < len(words) and words[end] not in {
                    "and",
                    "or",
                    "but",
                    "plus",
                    "for",
                    "with",
                    "without",
                }:
                    continue
                name = " ".join(words[i + 1 : end]).rstrip(",.?!")
                ids = aliases.get(name)
                if ids:
                    matches = {family[v] for v in ids}
                    if len(matches) != 1:
                        return "clarify", frozenset()
                    groups.update(matches)
                    start = end
                    break
    if plan.unresolved:
        # Unresolved text could be a second title. Do not silently drop it.
        return "clarify", frozenset()
    if groups:
        return ("multi" if len(groups) > 1 else "title"), frozenset(groups)
    return "discovery", frozenset()


def cases(folder: Path, engine: Ranker):
    from .discovery_suite import implicit_rows, rows

    for line in (folder / "eval.jsonl").read_text().splitlines():
        row = json.loads(line)
        yield "title", row["query"], {row["family"]}
    for row in rows():
        if row["split"] == "eval":
            yield "discovery", row["query"], set()
    for row in implicit_rows():
        if row["split"] == "eval":
            yield "implicit", row["query"], set()
    for line in PILOT.read_text().splitlines():
        group = json.loads(line)
        for key in ("query", "paraphrase", "contrast"):
            names: list[str] = []
            if group["id"] == "mystery":
                names = ["death note"]
            elif group["id"] == "blend":
                names = ["spy x family"]
                if key != "contrast":
                    names.append("yuru camp")
            expected = set()
            for name in names:
                (single,) = {engine.family[i] for i in engine.aliases[name]}
                expected.add(single)
            yield "pilot", group[key], expected


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("titles", type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Ranker(db)
        totals: Counter[tuple[str, str, str]] = Counter()
        for track, text, expected in cases(args.titles, engine):
            for method in ("parser", "recover"):
                expert, found = route(
                    text, engine.aliases, engine.family, recover=method == "recover"
                )
                outcome = (
                    "abstain"
                    if expert == "clarify"
                    else "correct"
                    if found == expected
                    else "wrong"
                )
                totals[track, method, outcome] += 1
        for key, count in sorted(totals.items()):
            print(*key, count)


if __name__ == "__main__":
    main()
