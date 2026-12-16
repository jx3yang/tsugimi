"""Evaluate synthetic query interpretation before ranking. No relevance labels."""

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path

from tsugimi.ingest import normalize
from tsugimi.intent import Intent, parse
from tsugimi.recommend import Ranker

from .generate import SIMILAR


def stress_query(query: str, aliases: dict[str, set[int]]) -> str | None:
    """Delete the middle character of the first longest title word, once."""
    for template in SIMILAR:
        before, after = template.split("{}")
        if query.startswith(before) and query.endswith(after):
            title = query[len(before) : len(query) - len(after)]
            word = max(
                re.finditer(r"[a-zA-Z]{5,}", title),
                key=lambda m: len(m[0]),
                default=None,
            )
            if not word:
                return None
            index = word.start() + len(word[0]) // 2
            typo = title[:index] + title[index + 1 :]
            if normalize(typo) in aliases:
                return None
            return template.format(typo)
    raise ValueError("Unsupported single-title template")


def _slice(case: dict, family: dict[int, int]) -> str:
    refs = case["references"]
    if (
        case["kind"] != "anime"
        or case["split"] != "smoke"
        or not isinstance(case["qid"], str)
        or not case["qid"]
        or not isinstance(refs, list)
        or any(type(i) is not int for i in refs)
        or any(
            not isinstance(case[k], list)
            or any(not isinstance(t, str) or not t for t in case[k])
            or len(set(case[k])) != len(case[k])
            for k in ("include", "exclude")
        )
        or not normalize(case["query"])
        or set(case["include"]) & set(case["exclude"])
        or len(refs) != len(set(refs))
        or not set(refs) <= family.keys()
    ):
        raise ValueError("Invalid smoke fixture")
    task = case["task"]
    if task == "lookup" and len(refs) == 1:
        return "lookup"
    if task == "similar" and refs:
        return f"similar_{len(refs)}"
    if task == "discover" and not refs:
        return "discover_negative" if case["exclude"] else "discover_positive"
    raise ValueError("Task and expected references disagree")


def evaluate(
    cases: list[dict],
    family: dict[int, int],
    resolve: Callable[[str], Intent | None],
    *,
    stress_aliases: dict[str, set[int]] | None = None,
) -> dict:
    """Only send query text to resolve. None explicitly means unsupported."""
    if (
        not cases
        or len({r["qid"] for r in cases}) != len(cases)
        or len({normalize(r["query"]) for r in cases}) != len(cases)
    ):
        raise ValueError("Expected nonempty unique suite")
    slices = [_slice(r, family) for r in cases]
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, dict[str, list[str]]] = defaultdict(dict)
    seen = set()
    for r, name in zip(cases, slices, strict=True):
        query = r["query"]
        if stress_aliases is not None:
            if name != "similar_1":
                continue
            name = "single_deletion"
            query = stress_query(query, stress_aliases)
            if query and normalize(query) in seen:
                query = None
            if query:
                seen.add(normalize(query))
        c = counts[name]
        c["total"] += 1
        refs = set(r["references"])
        plan = resolve(query) if query else None
        if plan is None:
            outcome = "skipped"
        else:
            if any(type(i) is not int or i not in family for i in plan.references):
                raise ValueError("Predicted reference outside catalog")
            if refs:
                c["seed_cases"] += 1
            if plan.unresolved or (
                refs and not plan.references and plan.mode == r["task"]
            ):
                outcome = "abstained"
            else:
                ids = set(plan.references)
                exact = ids == refs and len(plan.references) == len(refs)
                if refs:
                    c["seed"] += exact
                    c["family"] += sorted(family[i] for i in plan.references) == sorted(
                        family[i] for i in refs
                    )
                include = set(plan.include) == set(r["include"])
                exclude = set(plan.exclude) == set(r["exclude"])
                c["include"] += include
                c["exclude"] += exclude
                # The fixture uses conjunctions only. Comparing the rest of
                # the plan catches unintended extra constraints as it evolves.
                bare = replace(plan, references=(), include=(), exclude=())
                correct = exact and include and exclude and bare == Intent(r["task"])
                outcome = "correct" if correct else "wrong"
        c[outcome] += 1
        if outcome != "correct":
            sample = examples[name].setdefault(outcome, [])
            if len(sample) < 10:
                sample.append(r["qid"])

    report = {}
    for name, c in counts.items():
        n = c["total"] - c["skipped"]
        row = {k: c[k] for k in ("total", "correct", "wrong", "abstained", "skipped")}
        rates = {
            "accuracy": c["correct"] / n if n else None,
            "coverage": n / c["total"],
        }
        for field in ("seed", "family", "include", "exclude"):
            denom = c["seed_cases"] if field in ("seed", "family") else n
            rates[field + "_accuracy"] = c[field] / denom if denom else None
        report[name] = {**row, **rates, "examples": examples[name]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument(
        "--resolver", choices=("parser", "experiment"), default="parser"
    )
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.queries.read_text().splitlines()]
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Ranker(db)

        # The optional research runner has a separate CUDA environment.
        from importlib import import_module

        runner = (
            import_module("training.experiment")
            if args.resolver == "experiment"
            else None
        )

        def resolve(text: str) -> Intent:
            if runner is None:
                return parse(text, engine.aliases)

            try:
                return runner.resolve_reference(engine, text, search=False)[1]
            except ValueError as error:
                if "ambiguous" not in str(error).lower():
                    raise
                return Intent("similar", unresolved=(text,))

        report = {
            "resolver": args.resolver,
            "slices": evaluate(cases, engine.family, resolve),
        }
        if args.stress:
            report["stress"] = evaluate(
                cases, engine.family, resolve, stress_aliases=engine.aliases
            )
    for key, path in (
        ("catalog_sha256", args.database),
        ("queries_sha256", args.queries),
    ):
        with path.open("rb") as f:
            report[key] = file_digest(f, "sha256").hexdigest()
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
