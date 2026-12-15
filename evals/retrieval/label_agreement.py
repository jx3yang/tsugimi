"""Measure teacher agreement with prior labels only where both cover a pair."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .distill import TEACHER
from .learn import digest
from .lm_student import lines, read


def measure(source: Path, export: Path) -> dict:
    meta = read(export / "data.json")
    if meta["teacher_queue"]["source"] != digest(source / "data.json"):
        raise ValueError("Different parent pool")
    for path in (source, export):
        if read(path / "data.json")["requests.jsonl"] != digest(
            path / "requests.jsonl"
        ):
            raise ValueError("Changed requests")
    return agreement(lines(source / "requests.jsonl"), lines(export / "requests.jsonl"))


def agreement(original: list[dict], regraded: list[dict]) -> dict:
    index = {r["qid"]: r for r in original}
    rows: dict[str, Counter] = defaultdict(Counter)
    seen = set()
    for teacher in regraded:
        qid = teacher["qid"]
        if qid in seen or qid not in index:
            raise ValueError("Unexpected teacher query")
        seen.add(qid)
        prior = index[qid]
        kind = prior["source"]
        if kind == TEACHER:
            if prior != teacher:
                raise ValueError("Changed prior grades")
            continue
        if {**prior, "source": TEACHER, "pairs": teacher["pairs"]} != teacher:
            raise ValueError("Different candidate list")
        counts = rows[kind]
        counts["queries"] += 1
        labels = {tuple(p) for p in teacher["pairs"]}
        if any((b, a) in labels for a, b in labels):
            raise ValueError("Contradictory preferences")
        violated = False
        for a, b in prior["pairs"]:
            if (a, b) in labels:
                counts["agree"] += 1
            elif (b, a) in labels:
                counts["disagree"] += 1
                violated = True
            else:
                counts["uncovered"] += 1
        counts["queries_with_conflict"] += int(violated)
    return {kind: dict(counts) for kind, counts in rows.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("export", type=Path)
    args = p.parse_args()
    print(json.dumps(measure(args.source, args.export)))
