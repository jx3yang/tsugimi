"""Score synthetic structural checks without manufacturing relevance labels."""

import argparse
import json
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from tsugimi.ingest import normalize
from tsugimi.recommend import Ranker


def evaluate(engine: Ranker, cases: list[dict]) -> dict:
    counts: Counter[str] = Counter()
    failures: dict[str, list[str]] = {}
    seen: set[str] = set()
    ids: set[str] = set()
    start = perf_counter()
    for case in cases:
        task = case["task"]
        qid = case["qid"]
        key = normalize(case["query"])
        if (
            task not in ("lookup", "similar", "discover")
            or key in seen
            or qid in ids
            or case["split"] != "smoke"
        ):
            raise ValueError("Invalid or duplicate synthetic case")
        ids.add(qid)
        seen.add(key)
        refs = case["references"]
        if not set(refs) <= engine.works.keys():
            raise ValueError("Reference absent from catalog")
        result = engine.query(case["query"], case["kind"], 10)
        hits = [h["id"] for h in result["hits"]]
        counts[task] += 1
        counts["returned"] += len(hits)

        def check(name: str, bad: bool, qid: str = qid) -> None:
            if bad:
                counts[name] += 1
                if len(failures.setdefault(name, [])) < 10:
                    failures[name].append(qid)

        check("empty", not hits)
        if task == "lookup":
            check("lookup_miss", hits[:1] != refs)
            continue
        include = set(case["include"])
        exclude = set(case["exclude"])
        check(
            "parse_error",
            result["strategy"] != task
            or set(result.get("references", [])) != set(refs)
            or bool(result.get("unresolved"))
            or set(result.get("include", [])) != include
            or set(result.get("exclude", [])) != exclude,
        )
        groups = {engine.family[i] for i in hits}
        check("duplicate_family", len(groups) != len(hits))
        check("self_match", bool(set(refs) & set(hits)))
        check("franchise_leak", any(engine.family[i] in groups for i in refs))
        check(
            "filter_violation",
            any(
                not include <= engine.features[i] or bool(exclude & engine.features[i])
                for i in hits
            ),
        )
        positions = [j for j, i in enumerate(hits) if i in engine.upcoming]
        counts["with_upcoming"] += bool(positions)
        counts["upcoming_" + task] += bool(positions)
        check(
            "preview_cap",
            len(positions) > 1
            or bool(positions and positions[0] < min(5, len(hits) - 1)),
        )
        check(
            "preview_label",
            any(
                h["id"] in engine.upcoming and not h.get("upcoming")
                for h in result["hits"]
            ),
        )
    return {
        "cases": len(cases),
        "counts": dict(counts),
        "failure_examples": failures,
        "seconds": round(perf_counter() - start, 3),
    }


def _run(database: Path, cases: list[dict]) -> dict:
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        return evaluate(Ranker(db), cases)


def benchmark(database: Path, cases: list[dict], workers: int = 1) -> dict:
    if (
        not cases
        or len({r["qid"] for r in cases}) != len(cases)
        or len({normalize(r["query"]) for r in cases}) != len(cases)
    ):
        raise ValueError("Expected unique, nonempty synthetic suite")
    if workers == 1:
        return _run(database, cases)
    start = perf_counter()
    counts: Counter[str] = Counter()
    errors: dict[str, list[str]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_run, database, cases[i::workers]) for i in range(workers)
        ]
        for future in futures:
            result = future.result()
            counts.update(result["counts"])
            for name, qids in result["failure_examples"].items():
                errors[name] = (errors.get(name, []) + qids)[:10]
    return {
        "cases": len(cases),
        "counts": dict(counts),
        "failure_examples": errors,
        "workers": workers,
        "elapsed_with_startup": round(perf_counter() - start, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    report = benchmark(
        args.database,
        [json.loads(line) for line in args.queries.read_text().splitlines()],
        args.workers,
    )
    for key, path in (
        ("catalog_sha256", args.database),
        ("queries_sha256", args.queries),
    ):
        with path.open("rb") as f:
            report[key] = file_digest(f, "sha256").hexdigest()
    print(json.dumps(report, indent=2))
