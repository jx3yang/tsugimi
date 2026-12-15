"""Replay frozen candidate lists against observed family-level vote gains."""

import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import file_digest
from math import log2
from pathlib import Path
from statistics import fmean

from tsugimi.franchise import families

from .colikes import load


def _dcg(values):
    return sum(v / log2(2 + i) for i, v in enumerate(values[:10]))


def recall(
    ids: list[int],
    votes: dict[int, int],
    family: dict[int, int],
    cutoffs: tuple[int, ...] = (1, 3, 5, 8, 10),
) -> dict[str, float]:
    """Fraction of all supported families recovered, irrespective of vote strength."""
    relevant = {family[i] for i, count in votes.items() if count >= 3}
    if not relevant or not cutoffs or min(cutoffs) < 1:
        raise ValueError("Need observed gains and positive cutoffs")
    groups = [family[i] for i in ids[: max(cutoffs)]]
    if len(set(groups)) != len(groups):
        raise ValueError("Need distinct candidate families")
    return {
        f"recall@{k}": len(set(groups[:k]) & relevant) / len(relevant) for k in cutoffs
    }


def metrics(
    ids: list[int], votes: dict[int, int], family: dict[int, int]
) -> dict[str, float]:
    gains: dict[int, float] = {}
    for item, count in votes.items():
        if count >= 3:
            group = family[item]
            gains[group] = max(gains.get(group, 0.0), log2(1 + count))
    groups = [family[i] for i in ids[:100]]
    recalls = recall(ids, votes, family, (1, 3, 5, 8, 10, 20, 50, 100))
    ideal = _dcg(sorted(gains.values(), reverse=True))
    candidate_gains = [gains.get(group, 0.0) for group in groups]
    return {
        **recalls,
        "ndcg@10": _dcg(candidate_gains) / ideal,
        "oracle@10": _dcg(sorted(candidate_gains, reverse=True)) / ideal,
    }


def summarize(
    rows: list[dict], truth: dict, family: dict[int, int], supported: set[int]
) -> dict:
    if (
        not truth
        or len(rows) != len(truth)
        or {row["qid"] for row in rows} != truth.keys()
    ):
        raise ValueError("Unmatched or duplicate requests")
    methods = rows[0]["rankings"].keys()
    results: dict[str, list[dict]] = {"all": [], "supported": [], "unsupported": []}
    for row in rows:
        seed, votes = truth[row["qid"]]
        ranks = row["rankings"]
        if (
            ranks.keys() != methods
            or "hybrid" not in ranks
            or any(
                set(ids[:100]) != set(ranks["hybrid"][:100]) for ids in ranks.values()
            )
        ):
            raise ValueError("Candidate sets differ")
        if any(family[i] == family[seed] for i in ranks["hybrid"]):
            raise ValueError("Reference leakage")
        scores = {name: metrics(ids, votes, family) for name, ids in ranks.items()}
        results["all"].append(scores)
        results["supported" if seed in supported else "unsupported"].append(scores)
    report: dict[str, dict] = {}
    for name, subset in results.items():
        report[name] = {"queries": len(subset)}
        if subset:
            for method in methods:
                report[name][method] = {
                    k: fmean(r[method][k] for r in subset) for k in subset[0][method]
                }
    return report


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("community", type=Path)
    parser.add_argument("audience", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.folder / "model.json").read_text())
    for key, path in (("catalog", args.database), ("audience", args.audience)):
        if digest(path) != manifest["inputs"][key]:
            raise ValueError("Snapshot mismatch")
    audience = load(args.audience, args.database)
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        family = families(
            [
                json.loads(body)
                for (body,) in db.execute("SELECT body FROM works ORDER BY id")
            ]
        )
    truth = {}
    for row in map(json.loads, args.community.read_text().splitlines()):
        if (
            row["source"] != "svanoo-v2"
            or row["qid"] in truth
            or row["human_judged"] is not False
        ):
            raise ValueError("Unexpected suggestion source")
        truth[row["qid"]] = (
            row["reference"],
            {int(i): v for i, v in row["votes"].items()},
        )
    supported = {
        seed
        for seed, _ in truth.values()
        if any(audience.support(seed, i) > 0 for i in family)
    }
    path = args.folder / "rankings.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    report = summarize(rows, truth, family, supported)
    if len(rows) != manifest["evaluated"] or any(
        abs(report["all"][name]["ndcg@10"] - v) > 1e-10
        for name, v in manifest["observed_vote_ndcg@10"].items()
    ):
        raise ValueError("Frozen recovery did not reproduce")
    report.update(rankings_sha256=digest(path), community_sha256=digest(args.community))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
