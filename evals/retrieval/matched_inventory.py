"""Dry-run split coverage from archived requests, without using past judgments."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from tsugimi.ingest import normalize
from tsugimi.recommend import Ranker

from .learn import digest
from .lm_student import lines, read
from .matched import canonical, fingerprint, sources
from .matched_splits import Intent, allocate, audit
from .training_pool import identity


def intent(row, family):
    key = identity(row, family)
    refs = tuple(map(str, key[0]))
    if len(set(refs)) != len(refs) or not (refs or key[1]):
        raise ValueError("Invalid reference families or missing genre criteria")
    category = "multiple" if len(refs) > 1 else "single"
    if not refs:
        category = "constraints" if key[2] else "genre"
    return Intent(
        row["qid"], category, fingerprint(canonical(key)), refs, normalize(row["query"])
    )


def inventory(root):
    checks, cases, _ = sources(root)
    directory = root / "teacher-export-v6"
    meta = read(directory / "data.json")
    requests = directory / "requests.jsonl"
    if (
        meta["catalog"] != checks["catalog"]
        or digest(requests) != meta["requests.jsonl"]
    ):
        raise ValueError("Changed catalog or requests")
    with closing(
        sqlite3.connect(
            (root / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        family = Ranker(con).family
    rows = [intent(r, family) for r in lines(requests)]
    counts = Counter(r.category for r in rows)
    diagnostic = {s["qid"] for s in cases}
    rows.extend(
        intent(
            {"qid": s["qid"], "query": s["query"], "references": [s["seed"]]}, family
        )
        for s in cases
    )
    result = allocate(rows, diagnostic_qids=diagnostic)
    if (
        audit(reversed(rows), result["assignments"], diagnostic_qids=diagnostic)
        != result
    ):
        raise ValueError("Allocation failed replay")
    return {
        "requests": counts,
        "excluded": Counter(result["excluded"].values()),
        "actual": result["actual"],
        "deficit": result["deficit"],
    }


if __name__ == "__main__":
    print(json.dumps(inventory(Path(".tsugimi")), indent=2))
